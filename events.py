"""Шина событий Джарвиса: ядро сообщает, что происходит, а интерфейсы подписываются.

Ядро (core.py), мозг (brain.py), голос (voice.py), инструменты и шлюз безопасности
не знают, кто на них смотрит: они только объявляют события через ``bus.emit(...)``.
Журнал, консоль и будущее окно подписываются через ``bus.subscribe(...)``.

Обработчики вызываются синхронно в потоке того, кто объявил событие (часто это фоновый
поток). Окно должно само переносить обновления в свой UI-поток и не делать долгой работы
в обработчике. Исключение в обработчике пишется в журнал и не ломает остальных подписчиков.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from logger import get_logger

logger = get_logger("jarvis.events")

# Имена событий. Поля data у каждого события перечислены рядом.
STATE = "state"                      # state: одно из STATE_* ниже, prev: прежнее состояние
USER_TEXT = "user_text"              # text, source ("voice" | "cli" | "gui"), note (необязательно)
TOKEN = "token"                      # text: очередной кусок ответа ИИ по мере генерации
REPLY = "reply"                      # text: готовый ответ Джарвиса, source
TOOL_CALL = "tool_call"              # name, args: ИИ вызывает инструмент
TOOL_RESULT = "tool_result"          # name, result, executed (False — отказ шлюза или ошибка)
CONFIRM_REQUEST = "confirm_request"  # action, channel: нужно подтверждение опасного действия
CONFIRM_RESULT = "confirm_result"    # action, approved
TIMER = "timer"                      # action ("set" | "fired" | "cancelled"), id, label, kind, seconds, missed
ERROR = "error"                      # where, kind (имя исключения), message (без секретов)
HEALTH = "health"                    # component ("ai" | "network" | "mic" | "speech" | "stt"), ok, detail

ALL_EVENTS: tuple[str, ...] = (
    STATE,
    USER_TEXT,
    TOKEN,
    REPLY,
    TOOL_CALL,
    TOOL_RESULT,
    CONFIRM_REQUEST,
    CONFIRM_RESULT,
    TIMER,
    ERROR,
    HEALTH,
)

# Подписка на все события сразу
ANY = "*"

# Состояния Джарвиса для индикатора в интерфейсе
STATE_IDLE = "idle"              # микрофон выключен, ничего не происходит
STATE_LISTENING = "listening"    # микрофон слушает
STATE_THINKING = "thinking"      # обрабатывает команду / ждёт ответ ИИ
STATE_SPEAKING = "speaking"      # говорит
STATE_CONFIRMING = "confirming"  # ждёт «да» / «нет» на опасное действие


@dataclass(frozen=True)
class Event:
    name: str
    data: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)


Handler = Callable[[Event], None]


class EventBus:
    """Потокобезопасная синхронная шина: emit() вызывает обработчики по очереди."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._handlers: dict[str, list[Handler]] = {}

    def subscribe(self, name: str, handler: Handler) -> Callable[[], None]:
        """Подписывает handler на событие name (или на все — ANY). Возвращает функцию отписки."""
        with self._lock:
            self._handlers.setdefault(name, []).append(handler)

        def unsubscribe() -> None:
            self.unsubscribe(name, handler)

        return unsubscribe

    def unsubscribe(self, name: str, handler: Handler) -> None:
        with self._lock:
            handlers = self._handlers.get(name)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def emit(self, name: str, /, **data: Any) -> Event:
        # name — только позиционно: у событий бывает своё поле name (имя инструмента в TOOL_CALL)
        event = Event(name, data)
        with self._lock:
            handlers = list(self._handlers.get(name, ())) + list(self._handlers.get(ANY, ()))
        for handler in handlers:
            try:
                handler(event)
            except Exception:
                logger.exception("Сбой подписчика %r на событие '%s'", handler, name)
        return event


class ActivityTracker:
    """Сводит флаги разных частей Джарвиса в одно состояние и объявляет его смену (STATE).

    Флаги: mic (микрофон слушает), thinking (идёт обработка команды), speaking (говорит),
    confirming (ждёт подтверждения). Счётчики, а не bool: две части могут держать один флаг.
    Приоритет: confirming > speaking > thinking > listening > idle.
    """

    def __init__(self, event_bus: EventBus) -> None:
        self._bus = event_bus
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._state = STATE_IDLE

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def _derive(self) -> str:
        if self._counts.get("confirming"):
            return STATE_CONFIRMING
        if self._counts.get("speaking"):
            return STATE_SPEAKING
        if self._counts.get("thinking"):
            return STATE_THINKING
        if self._counts.get("mic"):
            return STATE_LISTENING
        return STATE_IDLE

    def set(self, flag: str, on: bool) -> None:
        """Включает или выключает флаг; без пары включений флаг не уходит в минус."""
        self._update(flag, on, exclusive=False)

    def set_exclusive(self, flag: str, on: bool) -> None:
        """Флаг-переключатель (mic, speaking): повторное включение не накапливается."""
        self._update(flag, on, exclusive=True)

    def _update(self, flag: str, on: bool, *, exclusive: bool) -> None:
        with self._lock:
            count = self._counts.get(flag, 0)
            if on:
                count = 1 if exclusive else count + 1
            else:
                count = 0 if exclusive else max(0, count - 1)
            self._counts[flag] = count
            prev, self._state = self._state, self._derive()
            changed = prev != self._state
            new_state = self._state
        if changed:
            self._bus.emit(STATE, state=new_state, prev=prev)

    def busy(self, flag: str) -> "_FlagScope":
        """with activity.busy("thinking"): ... — флаг включён на время блока."""
        return _FlagScope(self, flag)


class _FlagScope:
    def __init__(self, tracker: ActivityTracker, flag: str) -> None:
        self._tracker = tracker
        self._flag = flag

    def __enter__(self) -> None:
        self._tracker.set(self._flag, True)

    def __exit__(self, *exc: object) -> None:
        self._tracker.set(self._flag, False)


bus = EventBus()
activity = ActivityTracker(bus)


def emit_error(where: str, exc: BaseException) -> Event:
    """Объявляет техническую ошибку (секреты в тексте вырезаются)."""
    from logger import redact_secrets

    return bus.emit(ERROR, where=where, kind=type(exc).__name__, message=redact_secrets(str(exc)))


def _log_dialog(event: Event) -> None:
    """Журнал диалога: то, что раньше писалось прямо из кода как «Вы > …» и «Джарвис > …»."""
    if event.name == USER_TEXT:
        note = event.get("note")
        prefix = f"Вы ({note})" if note else "Вы"
        logger.info("%s > %s", prefix, event.get("text", ""))
    elif event.name == REPLY:
        logger.info("Джарвис > %s", event.get("text", ""))


bus.subscribe(USER_TEXT, _log_dialog)
bus.subscribe(REPLY, _log_dialog)
