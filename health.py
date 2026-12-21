"""Статус Джарвиса для индикатора в интерфейсе: ИИ, сеть, микрофон, голос и распознавание речи.

Части сообщают об успехах и сбоях (health.report / health.report_exception): мозг — после
каждого запроса к модели, голос — после распознавания речи, запуска микрофона и синтеза.
Пока Groq недоступен, фоновая проверка (start_background) раз в
config.HEALTH_CHECK_FAILED_EVERY_SEC секунд спрашивает у него список моделей — это бесплатно.
Когда всё в порядке, проверка идёт редко (config.HEALTH_CHECK_OK_EVERY_SEC).

Каждая смена статуса — событие events.HEALTH (component, ok, detail).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import httpx
import openai

import config
import events
from logger import get_logger, redact_secrets

logger = get_logger(__name__)

AI = "ai"            # модель Groq отвечает (ключ принят, лимиты не исчерпаны)
NETWORK = "network"  # есть связь с серверами Groq
MIC = "mic"          # микрофон подключён и даёт сигнал
SPEECH = "speech"    # синтез речи работает
STT = "stt"          # распознавание речи работает; detail — где: Groq или на компьютере
COMPONENTS: tuple[str, ...] = (AI, NETWORK, MIC, SPEECH, STT)


@dataclass(frozen=True)
class Status:
    ok: bool | None  # None — ещё неизвестно
    detail: str = ""
    since: float = 0.0


def describe_exception(exc: BaseException) -> tuple[str, bool | None, str]:
    """Сбой запроса к Groq -> (компонент, ok, подробность). Сеть и ИИ различаются по типу ошибки."""
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return NETWORK, False, "Groq не ответил вовремя (проверьте интернет)"
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError, ConnectionError)):
        return NETWORK, False, "нет связи с Groq (проверьте интернет)"
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return AI, False, "ключ Groq не принят — перезапишите его: python setup_secrets.py"
    if isinstance(exc, openai.RateLimitError):
        return AI, False, "исчерпан лимит запросов Groq, подождите"
    if isinstance(exc, openai.APIStatusError):
        return AI, False, f"Groq вернул ошибку {exc.status_code}"
    if isinstance(exc, TimeoutError):
        return AI, False, "модель отвечает слишком долго"
    if isinstance(exc, RuntimeError) and "ключ" in str(exc).lower():
        return AI, False, "не настроен ключ Groq: python setup_secrets.py"
    return AI, False, f"{type(exc).__name__}: {redact_secrets(str(exc))[:160]}"


class HealthMonitor:
    def __init__(self, event_bus: events.EventBus) -> None:
        self._bus = event_bus
        self._lock = threading.Lock()
        self._status: dict[str, Status] = {name: Status(None) for name in COMPONENTS}
        self._last_ai_contact = 0.0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ состояние

    def report(self, component: str, ok: bool, detail: str = "") -> None:
        """Сообщает статус части. Событие HEALTH — только если статус или подробность изменились."""
        with self._lock:
            prev = self._status.get(component, Status(None))
            if prev.ok == ok and prev.detail == detail:
                return
            self._status[component] = Status(ok, detail, time.time())
        if ok is False:
            logger.warning("Статус: %s — сбой: %s", component, detail)
            if component in (AI, NETWORK):
                self._wake.set()  # пусть фоновая проверка начнёт следить чаще
        elif prev.ok is False:
            logger.info("Статус: %s — снова в порядке.", component)
        self._bus.emit(events.HEALTH, component=component, ok=ok, detail=detail)

    def report_ai_ok(self) -> None:
        """Модель ответила: и сеть, и ИИ в порядке."""
        self._last_ai_contact = time.monotonic()
        self.report(NETWORK, True)
        self.report(AI, True)

    def report_exception(self, exc: BaseException) -> None:
        component, ok, detail = describe_exception(exc)
        if isinstance(exc, openai.APIStatusError):
            self.report(NETWORK, True)  # сервер ответил ошибкой — значит, связь есть
        self.report(component, bool(ok), detail)

    def snapshot(self) -> dict[str, Status]:
        with self._lock:
            return dict(self._status)

    def all_ok(self) -> bool:
        return all(s.ok is not False for s in self.snapshot().values())

    # ------------------------------------------------------------------ фоновая проверка

    def probe(self, timeout: float = 6.0) -> None:
        """Спрашивает у Groq список моделей: проверяет и сеть, и ключ."""
        from brain import load_api_key  # поздний импорт: brain сам импортирует health

        headers: dict[str, Any] = {}
        key_error: Exception | None = None
        try:
            headers["Authorization"] = f"Bearer {load_api_key()}"
        except Exception as exc:
            key_error = exc
        try:
            response = httpx.get(f"{config.GROQ_BASE_URL}/models", headers=headers, timeout=timeout)
        except Exception as exc:
            self.report_exception(exc)
            return
        self.report(NETWORK, True)
        if key_error is not None:
            self.report_exception(key_error)
        elif response.status_code in (401, 403):
            self.report(AI, False, "ключ Groq не принят — перезапишите его: python setup_secrets.py")
        elif response.status_code == 429:
            self.report(AI, False, "исчерпан лимит запросов Groq, подождите")
        elif response.status_code >= 400:
            self.report(AI, False, f"Groq вернул ошибку {response.status_code}")
        else:
            self.report_ai_ok()

    def _next_interval(self) -> float:
        status = self.snapshot()
        failing = status[AI].ok is False or status[NETWORK].ok is False
        return config.HEALTH_CHECK_FAILED_EVERY_SEC if failing else config.HEALTH_CHECK_OK_EVERY_SEC

    def _run(self) -> None:
        while not self._stop.is_set():
            # Недавний настоящий запрос уже показал, что всё работает — лишняя проверка не нужна
            recent = time.monotonic() - self._last_ai_contact < config.HEALTH_CHECK_FAILED_EVERY_SEC
            if not recent:
                try:
                    self.probe()
                except Exception:
                    logger.exception("Сбой фоновой проверки связи")
            self._wake.clear()
            self._wake.wait(self._next_interval())

    def start_background(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="jarvis-health", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()


health = HealthMonitor(events.bus)
