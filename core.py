"""Ядро Джарвиса: что он умеет, без знания о том, кто на него смотрит.

Консоль (main.py), голос (voice.py) и будущее окно — клиенты ядра. Они отправляют команды
(handle_command / run_text_command / submit), останавливают ответ (cancel), включают и
выключают микрофон (set_mic_enabled), а всё, что происходит, узнают из шины событий
(events.bus).
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable

import config
import events
from health import MIC, health
from brain import (
    CONFIRM_WORDS,
    EXIT_COMMANDS,
    MODEL_ID,
    ask_jarvis,
    clear_chat_history,
    get_ai_client,
    normalize_stt_text,
    request_cancel,
    CANCELLED_REPLY,
)
from logger import get_logger, redact_secrets
from security import hitl_channel_context
from speech_phrases import ERROR_REPLY_PREFIXES as ERROR_PREFIXES
from speech_phrases import TTS_TECH_ERROR_PHRASE
from speech_phrases import filter_reply_for_tts as _filter_reply_for_tts
from tools import (
    MAX_FACTS,
    MAX_FACT_LEN,
    MEMORY_LOCK,
    start_timers,
    stop_timers,
    get_system_status,
    load_memory_safe,
    manage_application,
    save_memory_safe,
)

logger = get_logger(__name__)

COMPRESS_THRESHOLD_CHARS = 12_000
KEEP_RECENT = 6
CLEAR_CONFIRM_TTL_SEC = 30.0
SUBMIT_QUEUE_SIZE = 8

MEMORY_COMMANDS = ("память", "факты", "покажи память")
CLEAR_COMMANDS = ("забудь всё", "забудь все", "очисти память")
STATUS_COMMANDS = ("статус",)
REMEMBER_PREFIXES = ("запомни, что ", "запомни что ", "запомни: ", "запомни ")


def normalize(text: str) -> str:
    return (text or "").lower().strip(" .,!?\"'")


class JarvisCore:
    def __init__(self) -> None:
        self.filepath = config.get_memory_file_path()
        self.data = self.load_memory()
        self.save_memory()

        self.should_exit = False
        self._pending_clear_at: float | None = None
        self._voice_loop = None
        self._exit_event = threading.Event()
        self._submit_q: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=SUBMIT_QUEUE_SIZE)
        self._submit_thread: threading.Thread | None = None

        try:
            get_ai_client()
            self.ai_ready = True
            logger.info("Сэр, все системы калиброваны. Джарвис к вашим услугам.")
        except Exception as exc:
            self.ai_ready = False
            events.emit_error("Ошибка инициализации ИИ", exc)
            health.report_exception(exc)
            logger.warning("ИИ не инициализирован при старте: %s", redact_secrets(str(exc)))

    # ------------------------------------------------------------------ жизненный цикл

    @property
    def exit_event(self) -> threading.Event:
        """Срабатывает, когда Джарвис должен завершиться (команда «выход» или сбой голоса)."""
        return self._exit_event

    @property
    def voice_loop(self):
        return self._voice_loop

    def start_voice(self) -> bool:
        """Запускает голосовой режим. False — микрофон или синтез недоступны (детали в журнале)."""
        if self._voice_loop is not None:
            return True
        try:
            from voice import VoiceLoop

            voice_loop = VoiceLoop(self)
            self._voice_loop = voice_loop
            voice_loop.start()
            return True
        except Exception as exc:
            self._voice_loop = None
            logger.exception("Голосовой режим недоступен (%s: %s).", type(exc).__name__, exc)
            health.report(MIC, False, f"голосовой режим не запустился: {type(exc).__name__}: {exc}"[:200])
            return False

    def start_services(self) -> None:
        """Фоновые службы ядра: отсчёт сохранённых таймеров и проверка связи."""
        start_timers()
        health.start_background()

    def stop(self) -> None:
        """Останавливает голос и фоновые службы. Таймеры остаются в файле до следующего запуска."""
        voice_loop, self._voice_loop = self._voice_loop, None
        if voice_loop is not None:
            voice_loop.stop()
        stop_timers()
        health.stop()

    def health_snapshot(self) -> dict:
        """Статус ИИ, сети, микрофона и голоса для индикатора: {компонент: Status(ok, detail, since)}."""
        return health.snapshot()

    def shutdown(self) -> str:
        self.should_exit = True
        return self._say("До связи.")

    def cancel(self) -> None:
        """Кнопка «Стоп»: обрывает генерацию ответа ИИ и речь Джарвиса."""
        request_cancel()
        if self._voice_loop is not None:
            self._voice_loop.interrupt()

    def set_mic_enabled(self, enabled: bool) -> bool:
        """Включает или выключает микрофон. False — голосовой режим не запущен."""
        if self._voice_loop is None:
            return False
        self._voice_loop.set_mic_enabled(enabled)
        return True

    # ------------------------------------------------------------------ память

    def load_memory(self) -> dict:
        return load_memory_safe(self.filepath)

    def save_memory(self) -> bool:
        return save_memory_safe(self.data, self.filepath)

    def compress_memory(self) -> None:
        with MEMORY_LOCK:
            self.data = self.load_memory()
            history = self.data.get("history", [])
            total_chars = sum(len(str(m.get("content", ""))) for m in history)
            if total_chars < COMPRESS_THRESHOLD_CHARS or len(history) <= KEEP_RECENT:
                return
            old = list(history[:-KEEP_RECENT])
            current_summary = self.data.get("summary", "")

        dialog = "\n".join(
            f"{'Пользователь' if m.get('role') == 'user' else 'Джарвис'}: {m.get('content', '')}"
            for m in old
        )
        try:
            client = get_ai_client()
            resp = client.with_options(timeout=15.0).chat.completions.create(
                model=MODEL_ID,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Ты сжимаешь память диалога. Обнови резюме, добавив новые реплики. "
                            "Сохраняй только важное: факты о пользователе, предпочтения, решения, "
                            "незавершённые задачи, ключевые темы. Без воды. До 1500 символов. "
                            "Верни только текст резюме."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Текущее резюме:\n{current_summary}\n\n"
                            f"Новые реплики:\n{dialog}\n\nОбнови резюме."
                        ),
                    },
                ],
                temperature=0.2,
            )
            new_summary = (resp.choices[0].message.content or "").strip()
        except Exception as exc:
            logger.warning("Сжатие памяти отложено: %s", type(exc).__name__)
            return

        if not new_summary:
            return

        with MEMORY_LOCK:
            self.data = self.load_memory()
            current_history = self.data.get("history", [])
            if current_history[: len(old)] != old:
                return
            self.data["summary"] = new_summary[:3000]
            self.data["history"] = current_history[len(old):]
            self.save_memory()

    def remember_fact(self, fact: str) -> str:
        clean_fact = " ".join((fact or "").split())[:MAX_FACT_LEN]
        if not clean_fact:
            return self._say("Уточните, сэр, какую именно мысль мне следует занести в архивы?")
        with MEMORY_LOCK:
            self.data = self.load_memory()
            if clean_fact in self.data["facts"]:
                return self._say(f"Осмелюсь напомнить, сэр, это уже есть в моей базе данных: {clean_fact}")
            self.data["facts"].append(clean_fact)
            if len(self.data["facts"]) > MAX_FACTS:
                self.data["facts"].pop(0)
            self.save_memory()
        return self._say(f"Занесено в долговременные архивы, сэр: {clean_fact}")

    def show_memory(self) -> str:
        with MEMORY_LOCK:
            self.data = self.load_memory()
            facts = list(self.data["facts"])
            history_len = len(self.data["history"])
            summary = self.data["summary"]
        lines = [f"В архивах фактов: {len(facts)}, реплик в оперативной памяти: {history_len}."]
        lines.extend(f"  - {f}" for f in facts)
        if summary:
            lines.append(f"Краткая сводка: {summary}")
        return self._say("\n".join(lines))

    def request_clear_memory(self) -> str:
        self._pending_clear_at = time.monotonic()
        return self._say(
            "Сэр, вы собираетесь полностью стереть мои архивы памяти. "
            "Скажите «да», если действительно хотите очистить архивы."
        )

    def clear_memory(self) -> str:
        with MEMORY_LOCK:
            self.data = self.load_memory()
            self.data["history"] = []
            self.data["summary"] = ""
            self.data["facts"] = []
            self.save_memory()
        clear_chat_history()
        return self._say("Протокол полной очистки завершен, сэр. Архивы памяти обнулены.")

    def show_status(self) -> str:
        self.data = self.load_memory()
        return self._say(
            f"Докладываю, сэр. Профиль: {self.data['name']}. {get_system_status()}"
        )

    def apps_open(self, command: str) -> str:
        parts = command.split(maxsplit=1)
        if len(parts) < 2:
            return self._say("Сэр, укажите действие и название программы.")
        action, app_name = parts[0], parts[1]
        return self._say(manage_application(action=action, app_name=app_name))

    # ------------------------------------------------------------------ команды

    def ask_ai(self, prompt: str, on_token: Callable[[str], None] | None = None) -> str:
        reply = ask_jarvis(prompt, on_token=on_token)
        self._say(reply)

        if reply and not reply.startswith(ERROR_PREFIXES) and not reply.startswith(CANCELLED_REPLY):
            with MEMORY_LOCK:
                self.data = self.load_memory()
                self.data["history"].append({"role": "user", "content": prompt})
                self.data["history"].append({"role": "assistant", "content": reply})
                self.save_memory()
            self.compress_memory()

        return reply

    def handle_command(self, command: str, on_token: Callable[[str], None] | None = None) -> str:
        """Выполняет команду и возвращает ответ. Ответ также объявляется событием REPLY."""
        with events.activity.busy("thinking"):
            return self._handle_command(command, on_token=on_token)

    def _handle_command(self, command: str, on_token: Callable[[str], None] | None = None) -> str:
        command = normalize_stt_text((command or "").strip())
        if not command:
            return ""

        command_clean = normalize(command)

        if self._pending_clear_at is not None:
            pending_age = time.monotonic() - self._pending_clear_at
            self._pending_clear_at = None
            if pending_age <= CLEAR_CONFIRM_TTL_SEC and command_clean in CONFIRM_WORDS:
                return self.clear_memory()
            self._say("Очистка памяти отменена.")
            if command_clean in ("нет", "отмена", "отмени", "не надо", "no", "cancel"):
                return "Очистка памяти отменена."

        if command_clean in EXIT_COMMANDS:
            return self.shutdown()
        if command_clean in MEMORY_COMMANDS:
            return self.show_memory()
        if command_clean in CLEAR_COMMANDS:
            return self.request_clear_memory()
        if command_clean in STATUS_COMMANDS:
            return self.show_status()

        lowered = command.lower()
        for prefix in REMEMBER_PREFIXES:
            if lowered.startswith(prefix):
                return self.remember_fact(command[len(prefix):])

        if not self.ai_ready:
            return self._say(
                "❌ Сэр, ИИ недоступен: не настроен ключ API. Подробности в консоли."
            )
        return self.ask_ai(command, on_token=on_token)

    def run_text_command(self, text: str, source: str = "cli") -> str:
        """Текстовая команда (консоль или окно): выполняет и, если голос включён, озвучивает ответ.

        Ошибки не выбрасываются: они объявляются событием ERROR, а Джарвис произносит короткую фразу.
        """
        command = (text or "").strip()
        if not command:
            return ""
        events.bus.emit(events.USER_TEXT, text=command, source=source)
        voice_loop = self._voice_loop
        try:
            with hitl_channel_context(source):
                if voice_loop is None:
                    return self.handle_command(command)

                voice_loop.interrupt()
                stream_buf = voice_loop.create_stream_buffer()
                reply = self.handle_command(command, on_token=stream_buf.push)
                stream_buf.flush()
                if reply and reply.lstrip().startswith(ERROR_PREFIXES):
                    voice_loop.interrupt()
                    voice_loop.speak(_filter_reply_for_tts(reply))
                elif reply and not stream_buf.emitted_any:
                    voice_loop.speak(_filter_reply_for_tts(reply))
                if self.should_exit:
                    voice_loop.wait_until_spoken(timeout=6.0)
                return reply
        except Exception as exc:
            events.emit_error("Техническая ошибка текстового цикла", exc)
            logger.exception("Внутренняя ошибка при обработке текстовой команды")
            if voice_loop is not None:
                voice_loop.interrupt()
                voice_loop.speak(TTS_TECH_ERROR_PHRASE)
            return ""
        finally:
            if self.should_exit:
                self._exit_event.set()

    def submit(self, text: str, source: str = "gui") -> bool:
        """Ставит текстовую команду в очередь и сразу возвращается (для окна).

        Ответ придёт событиями TOKEN / REPLY. False — очередь переполнена или Джарвис завершается.
        """
        if self.should_exit or not (text or "").strip():
            return False
        self._ensure_submit_worker()
        try:
            self._submit_q.put_nowait((text, source))
            return True
        except queue.Full:
            return False

    def _ensure_submit_worker(self) -> None:
        if self._submit_thread is not None and self._submit_thread.is_alive():
            return
        self._submit_thread = threading.Thread(target=self._submit_loop, name="jarvis-submit", daemon=True)
        self._submit_thread.start()

    def _submit_loop(self) -> None:
        while not self.should_exit:
            try:
                text, source = self._submit_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.run_text_command(text, source=source)
            finally:
                self._submit_q.task_done()

    @staticmethod
    def _say(text: str) -> str:
        """Ответ пользователю: объявляет REPLY (журнал, консоль и окно узнают о нём из шины)."""
        events.bus.emit(events.REPLY, text=text)
        return text


# Старое имя класса: voice.py и внешние скрипты могут обращаться к нему так
JarvisAssistant = JarvisCore
