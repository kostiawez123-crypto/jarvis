"""Таймеры и напоминания Джарвиса: переживают перезапуск, их можно посмотреть и отменить.

Все таймеры хранятся в одном файле (config.TIMERS_FILE_PATH). Один фоновый поток ждёт
ближайший срок. Когда срок наступает, объявляется событие events.TIMER с action="fired".
Голос его озвучивает, окно может показать уведомление. Системное окно Windows и звуковой
сигнал остаются запасным вариантом (config.TIMER_SYSTEM_POPUP, config.TIMER_BEEP).

Если Джарвис был выключен, когда срок прошёл, при запуске таймер сработает сразу с
пометкой missed=True («пока я был выключен…»).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import config
import events
from logger import get_logger

logger = get_logger(__name__)

MAX_TIMER_SECONDS = 86_400
MAX_REMINDER_DAYS = 366
MAX_TIMERS = 50
MAX_LABEL_LEN = 120

KIND_TIMER = "timer"
KIND_REMINDER = "reminder"

_TOMORROW_WORDS = {"завтра", "tomorrow"}
_TODAY_WORDS = {"", "сегодня", "today"}
_DAY_AFTER_WORDS = {"послезавтра", "day after tomorrow"}


@dataclass
class Timer:
    id: int
    label: str
    due_at: float  # время срабатывания, секунды эпохи (time.time())
    kind: str = KIND_TIMER
    created_at: float = 0.0

    def due_datetime(self) -> dt.datetime:
        return dt.datetime.fromtimestamp(self.due_at)


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} ч.")
    if minutes:
        parts.append(f"{minutes} мин.")
    if secs or not parts:
        parts.append(f"{secs} сек.")
    return " ".join(parts)


def describe_due(timer: Timer, now: float | None = None) -> str:
    """«в 18:00 (через 2 ч. 5 мин.)» или «завтра в 09:30» — для ответа и списка."""
    now = time.time() if now is None else now
    due = timer.due_datetime()
    today = dt.datetime.fromtimestamp(now).date()
    clock = due.strftime("%H:%M")
    if due.date() == today:
        day = ""
    elif due.date() == today + dt.timedelta(days=1):
        day = "завтра "
    else:
        day = due.strftime("%d.%m.%Y ")
    return f"{day}в {clock} (через {format_duration(timer.due_at - now)})"


def parse_reminder_time(time_text: str, date_text: str = "", now: dt.datetime | None = None) -> dt.datetime:
    """Разбирает «18:00» / «9.30» и дату «завтра» / «2026-12-31» / «31.12.2026».

    Если дата не указана и это время сегодня уже прошло — напоминание ставится на завтра.
    Ошибка — ValueError с понятным текстом.
    """
    now = now or dt.datetime.now()
    raw_time = (time_text or "").strip().lower().replace(".", ":").replace("-", ":")
    if " " in raw_time and not date_text:
        # Модель могла прислать «2026-12-31 18:00» одной строкой
        date_part, _, raw_time = (time_text or "").strip().rpartition(" ")
        date_text = date_part
        raw_time = raw_time.replace(".", ":")
    try:
        hour_str, minute_str = (raw_time.split(":") + ["0"])[:2]
        hour, minute = int(hour_str), int(minute_str or 0)
    except ValueError:
        raise ValueError(f"не понял время «{time_text}», нужен формат ЧЧ:ММ") from None
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        raise ValueError(f"время «{time_text}» вне диапазона 00:00–23:59")

    day_text = (date_text or "").strip().lower()
    explicit_date = True
    if day_text in _TODAY_WORDS:
        day = now.date()
        explicit_date = day_text != ""
    elif day_text in _TOMORROW_WORDS:
        day = now.date() + dt.timedelta(days=1)
    elif day_text in _DAY_AFTER_WORDS:
        day = now.date() + dt.timedelta(days=2)
    else:
        day = None
        for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d.%m"):
            try:
                parsed = dt.datetime.strptime(day_text, fmt)
            except ValueError:
                continue
            day = parsed.date() if fmt != "%d.%m" else parsed.date().replace(year=now.year)
            break
        if day is None:
            raise ValueError(f"не понял дату «{date_text}», нужен формат ГГГГ-ММ-ДД или «завтра»")

    when = dt.datetime.combine(day, dt.time(hour, minute))
    if when <= now:
        if explicit_date:
            raise ValueError(f"время {when:%d.%m.%Y %H:%M} уже прошло")
        when += dt.timedelta(days=1)
    if when - now > dt.timedelta(days=MAX_REMINDER_DAYS):
        raise ValueError("напоминание можно поставить не больше чем на год вперёд")
    return when


def _default_alert(timer: Timer, missed: bool) -> None:
    """Запасное уведомление без интерфейса: звуковой сигнал и системное окно Windows."""
    try:
        if config.TIMER_BEEP:
            import winsound

            for _ in range(3):
                winsound.Beep(1000, 350)
        if config.TIMER_SYSTEM_POPUP:
            import ctypes

            title = "Джарвис — Напоминание" if timer.kind == KIND_REMINDER else "Джарвис — Таймер"
            prefix = "Пока Джарвис был выключен, сработало:" if missed else "Время вышло!"
            ctypes.windll.user32.MessageBoxW(
                0, f"{prefix}\n\n{timer.label}", title, 0x00000040 | 0x00001000
            )
    except Exception:
        logger.exception("Не удалось показать уведомление таймера '%s'", timer.label)


class TimerManager:
    def __init__(
        self,
        path: Path | None,
        *,
        clock: Callable[[], float] = time.time,
        alert: Callable[[Timer, bool], None] | None = _default_alert,
    ) -> None:
        self._path = path
        self._clock = clock
        self._alert = alert
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._timers: dict[int, Timer] = {}
        self._next_id = 1
        self._thread: threading.Thread | None = None
        self._stopping = False

    # ------------------------------------------------------------------ файл

    def _load(self) -> list[Timer]:
        if self._path is None or not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Не удалось прочитать файл таймеров '%s': %s", self._path, exc)
            return []
        loaded: list[Timer] = []
        for item in raw.get("timers", []) if isinstance(raw, dict) else []:
            try:
                loaded.append(
                    Timer(
                        id=int(item["id"]),
                        label=str(item["label"])[:MAX_LABEL_LEN],
                        due_at=float(item["due_at"]),
                        kind=str(item.get("kind", KIND_TIMER)),
                        created_at=float(item.get("created_at", 0.0)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return loaded

    def _save(self) -> None:
        if self._path is None:
            return
        data = {"timers": [asdict(t) for t in sorted(self._timers.values(), key=lambda t: t.due_at)]}
        tmp = self._path.with_suffix(".json.tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("Не удалось сохранить таймеры в '%s': %s", self._path, exc)

    # ------------------------------------------------------------------ запуск

    def start(self) -> None:
        """Загружает таймеры из файла и запускает фоновый поток. Повторный вызов ничего не делает."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stopping = False
            for timer in self._load():
                self._timers[timer.id] = timer
                self._next_id = max(self._next_id, timer.id + 1)
            if self._timers:
                logger.info("Восстановлено таймеров и напоминаний: %d.", len(self._timers))
            self._thread = threading.Thread(target=self._run, name="jarvis-timers", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Останавливает поток, но таймеры остаются в файле и сработают после перезапуска."""
        with self._lock:
            self._stopping = True
            self._wake.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        with self._lock:
            self._thread = None

    def _run(self) -> None:
        first_pass = True
        while True:
            with self._lock:
                if self._stopping:
                    return
                due = self._pop_due(self._clock())
                missed = first_pass
                first_pass = False
                if not due:
                    upcoming = min((t.due_at for t in self._timers.values()), default=None)
                    timeout = 60.0 if upcoming is None else max(0.05, min(60.0, upcoming - self._clock()))
                    self._wake.wait(timeout)
                    continue
            for timer in due:
                self._fire(timer, missed=missed)

    def _pop_due(self, now: float) -> list[Timer]:
        due = sorted((t for t in self._timers.values() if t.due_at <= now), key=lambda t: t.due_at)
        for timer in due:
            del self._timers[timer.id]
        if due:
            self._save()
        return due

    def fire_due(self, now: float | None = None, missed: bool = False) -> list[Timer]:
        """Срабатывает всё, чей срок наступил (для тестов и ручной проверки)."""
        with self._lock:
            due = self._pop_due(self._clock() if now is None else now)
        for timer in due:
            self._fire(timer, missed=missed)
        return due

    def _fire(self, timer: Timer, missed: bool) -> None:
        logger.info("[ТАЙМЕР ДЖАРВИСА] Сработал%s: %s", " (пропущенный)" if missed else "", timer.label)
        events.bus.emit(
            events.TIMER,
            action="fired",
            id=timer.id,
            label=timer.label,
            kind=timer.kind,
            missed=missed,
            seconds=None,
        )
        if self._alert is not None:
            threading.Thread(
                target=self._alert, args=(timer, missed), name="jarvis-timer-alert", daemon=True
            ).start()

    # ------------------------------------------------------------------ команды

    def _add(self, label: str, due_at: float, kind: str) -> Timer:
        clean_label = " ".join((label or "").split())[:MAX_LABEL_LEN] or (
            "Напоминание Джарвиса" if kind == KIND_REMINDER else "Таймер Джарвиса"
        )
        with self._lock:
            if len(self._timers) >= MAX_TIMERS:
                raise ValueError(f"слишком много таймеров (не больше {MAX_TIMERS})")
            timer = Timer(id=self._next_id, label=clean_label, due_at=due_at, kind=kind, created_at=self._clock())
            self._next_id += 1
            self._timers[timer.id] = timer
            self._save()
            self._wake.notify_all()
        events.bus.emit(
            events.TIMER,
            action="set",
            id=timer.id,
            label=timer.label,
            kind=kind,
            seconds=max(0, round(due_at - self._clock())),
            due_at=due_at,
        )
        return timer

    def add_timer(self, seconds: int, label: str = "") -> Timer:
        total = int(seconds)
        if total <= 0:
            raise ValueError("длительность таймера должна быть положительным числом секунд")
        if total > MAX_TIMER_SECONDS:
            raise ValueError(f"максимальная длительность таймера — 24 часа ({MAX_TIMER_SECONDS} сек.)")
        return self._add(label, self._clock() + total, KIND_TIMER)

    def add_reminder(self, when: dt.datetime, label: str = "") -> Timer:
        return self._add(label, when.timestamp(), KIND_REMINDER)

    def active(self) -> list[Timer]:
        with self._lock:
            return sorted(self._timers.values(), key=lambda t: t.due_at)

    def cancel(self, target: str) -> list[Timer]:
        """Отменяет таймер по номеру («2») или по части подписи («чайник»)."""
        query = (target or "").strip().lower().lstrip("№#").strip()
        with self._lock:
            if query.isdigit() and int(query) in self._timers:
                matched = [self._timers[int(query)]]
            else:
                matched = [t for t in self._timers.values() if query and query in t.label.lower()]
            for timer in matched:
                del self._timers[timer.id]
            if matched:
                self._save()
                self._wake.notify_all()
        for timer in matched:
            events.bus.emit(events.TIMER, action="cancelled", id=timer.id, label=timer.label, kind=timer.kind, seconds=None)
        return matched

    def cancel_all(self) -> int:
        with self._lock:
            cancelled = list(self._timers.values())
            self._timers.clear()
            if cancelled:
                self._save()
                self._wake.notify_all()
        if cancelled:
            events.bus.emit(
                events.TIMER, action="cancelled", id=None, label=None, kind=None, seconds=None, count=len(cancelled)
            )
        return len(cancelled)


manager = TimerManager(config.TIMERS_FILE_PATH)
