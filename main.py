from __future__ import annotations
import os
import sys
import traceback
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
CRASH_LOG_PATH = _SCRIPT_DIR / "crash.log"
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(CRASH_LOG_PATH, "a", encoding="utf-8", buffering=1)

import ctypes
import logging
import threading
import time
from typing import Callable

import config
from logger import get_logger, install_global_exception_hooks, redact_secrets, setup_logging
from security import hitl_channel_context, prompt_cli_confirmation, register_cli_hitl_handler

setup_logging()
install_global_exception_hooks()
logger = get_logger(__name__)

from brain import (
    CONFIRM_WORDS,
    EXIT_COMMANDS,
    MODEL_ID,
    ask_jarvis,
    clear_chat_history,
    get_ai_client,
    normalize_stt_text,
)
from tools import (
    MAX_FACTS,
    MAX_FACT_LEN,
    MEMORY_LOCK,
    cancel_all_timers,
    get_system_status,
    load_memory_safe,
    manage_application,
    save_memory_safe,
)

COMPRESS_THRESHOLD_CHARS = 12_000
KEEP_RECENT = 6
CLEAR_CONFIRM_TTL_SEC = 30.0
ERROR_PREFIXES = ("❌", "⚠️")
TTS_TECH_ERROR_PHRASE = "Сэр, возникла техническая ошибка. Детали выведены в терминал."

MEMORY_COMMANDS = ("память", "факты", "покажи память")
CLEAR_COMMANDS = ("забудь всё", "забудь все", "очисти память")
STATUS_COMMANDS = ("статус",)
REMEMBER_PREFIXES = ("запомни, что ", "запомни что ", "запомни: ", "запомни ")


def normalize(text: str) -> str:
    return (text or "").lower().strip(" .,!?\"'")


def _filter_reply_for_tts(reply: str) -> str:
    """Жёсткий фильтр: если ответ начинается с ❌ или ⚠️, озвучивает только короткую русскую фразу."""
    if (reply or "").lstrip().startswith(ERROR_PREFIXES):
        return TTS_TECH_ERROR_PHRASE
    return reply or ""


def _has_interactive_stdin() -> bool:
    try:
        return sys.stdin is not None and bool(sys.stdin.isatty())
    except Exception:
        return False


class JarvisAssistant:
    def __init__(self) -> None:
        self.filepath = config.get_memory_file_path()
        self.data = self.load_memory()
        self.save_memory()

        self.should_exit = False
        self._pending_clear_at: float | None = None
        self._voice_loop = None

        try:
            get_ai_client()
            self.ai_ready = True
            logger.info("%s, все системы калиброваны. Джарвис к вашим услугам, сэр.", self.data["name"])
        except Exception as exc:
            self.ai_ready = False
            safe_err = redact_secrets(str(exc))
            print(f"[Ошибка инициализации ИИ | {type(exc).__name__}] {safe_err}", flush=True)
            logger.warning("ИИ не инициализирован при старте: %s", safe_err)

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

    def shutdown(self) -> str:
        cancel_all_timers()
        self.should_exit = True
        return self._say("До связи.")

    def ask_ai(self, prompt: str, on_token: Callable[[str], None] | None = None) -> str:
        reply = ask_jarvis(prompt, on_token=on_token)
        logger.info("Джарвис > %s", reply)

        if reply and not reply.startswith(ERROR_PREFIXES):
            with MEMORY_LOCK:
                self.data = self.load_memory()
                self.data["history"].append({"role": "user", "content": prompt})
                self.data["history"].append({"role": "assistant", "content": reply})
                self.save_memory()
            self.compress_memory()

        return reply

    def handle_command(self, command: str, on_token: Callable[[str], None] | None = None) -> str:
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

    def _text_loop(self) -> None:
        register_cli_hitl_handler(prompt_cli_confirmation)
        try:
            with hitl_channel_context("cli"):
                while not self.should_exit:
                    command = input(f"{self.data['name']} > ").strip()
                    if not command:
                        continue
                    try:
                        if self._voice_loop is not None:
                            self._voice_loop.interrupt()
                            stream_buf = self._voice_loop.create_stream_buffer()
                            reply = self.handle_command(command, on_token=stream_buf.push)
                            stream_buf.flush()
                            if reply and reply.lstrip().startswith(ERROR_PREFIXES):
                                self._voice_loop.interrupt()
                                self._voice_loop.speak(_filter_reply_for_tts(reply))
                            elif reply and not stream_buf.emitted_any:
                                self._voice_loop.speak(_filter_reply_for_tts(reply))
                            if self.should_exit:
                                self._voice_loop.wait_until_spoken(timeout=6.0)
                        else:
                            self.handle_command(command)
                    except Exception as exc:
                        safe_err = redact_secrets(str(exc))
                        print(f"[Техническая ошибка текстового цикла | {type(exc).__name__}] {safe_err}", flush=True)
                        logger.exception("Внутренняя ошибка при обработке текстовой команды")
                        if self._voice_loop is not None:
                            self._voice_loop.interrupt()
                            self._voice_loop.speak(TTS_TECH_ERROR_PHRASE)
        except (EOFError, KeyboardInterrupt, RuntimeError, OSError):
            pass
        finally:
            if self._voice_loop is None or self.should_exit:
                self._exit_event.set()

    def run(self, voice: bool = True) -> None:
        self._exit_event = threading.Event()
        voice_loop = None

        if voice:
            try:
                from voice import VoiceLoop

                voice_loop = VoiceLoop(self)
                self._voice_loop = voice_loop
                voice_loop.start()
            except Exception as exc:
                voice_loop = None
                self._voice_loop = None
                logger.exception(
                    "Голосовой режим недоступен (%s: %s).",
                    type(exc).__name__,
                    exc,
                )

        has_stdin = _has_interactive_stdin()
        if voice_loop is None and not has_stdin:
            logger.critical(
                "Нет доступных каналов ввода: голосовой режим недоступен и отсутствует интерактивная консоль."
            )
            raise RuntimeError(
                "Нет доступных каналов ввода: голосовой режим недоступен и отсутствует интерактивная консоль."
            )

        if has_stdin:
            register_cli_hitl_handler(prompt_cli_confirmation)
            threading.Thread(target=self._text_loop, name="jarvis-text", daemon=True).start()
        else:
            register_cli_hitl_handler(None)
            logger.info("Интерактивный ввод (TTY) отсутствует — работаю в безконсольном фоновом режиме.")

        try:
            while not self._exit_event.wait(0.5) and not self.should_exit:
                pass
        except KeyboardInterrupt:
            logger.info("Джарвис остановлен пользователем.")
        finally:
            register_cli_hitl_handler(None)
            if voice_loop is not None:
                voice_loop.stop()
            cancel_all_timers()

    @staticmethod
    def _say(text: str) -> str:
        logger.info("Джарвис > %s", text)
        return text


_SINGLE_INSTANCE_MUTEX_NAME = "Local\\JarvisAssistant_SingleInstance"
_ERROR_ALREADY_EXISTS = 183
_single_instance_handle = None


def _acquire_single_instance() -> bool:
    """Гарантирует один экземпляр Джарвиса на сеанс (иначе два процесса делят микрофон и отвечают дважды)."""
    global _single_instance_handle
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CreateMutexW.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
        handle = kernel32.CreateMutexW(None, False, _SINGLE_INSTANCE_MUTEX_NAME)
        last_error = ctypes.get_last_error()
    except Exception:
        logger.exception("Не удалось создать mutex единственного экземпляра — продолжаю без защиты.")
        return True
    if not handle:
        logger.warning("CreateMutexW вернул NULL (код %d) — продолжаю без защиты.", last_error)
        return True
    _single_instance_handle = handle  # держим ссылку до конца жизни процесса
    return last_error != _ERROR_ALREADY_EXISTS


def main() -> int:
    setup_logging()
    install_global_exception_hooks()

    if not _acquire_single_instance():
        logger.warning(
            "Джарвис уже запущен в этом сеансе (pid=%d завершается, чтобы не дублировать экземпляр).",
            os.getpid(),
        )
        logging.shutdown()
        return 0

    logger.info(
        "Запуск Джарвиса | pid=%d | python=%s | demo_mode=%s | base_dir=%s | memory=%s",
        os.getpid(),
        sys.executable,
        config.DEMO_MODE,
        config.BASE_DIR,
        config.get_memory_file_path(),
    )

    try:
        JarvisAssistant().run(voice="--text" not in sys.argv)
        logger.info("Штатное завершение работы Джарвиса.")
        return 0
    except KeyboardInterrupt:
        logger.info("Завершение работы по сигналу прерывания.")
        return 0
    except Exception:
        try:
            with open(CRASH_LOG_PATH, "a", encoding="utf-8") as f:
                f.write("\n=== Критическая ошибка в main() ===\n")
                f.write(redact_secrets(traceback.format_exc()))
        except Exception:
            pass
        logger.critical(
            "Критическая необработанная ошибка в главном цикле Джарвиса",
            exc_info=True,
        )
        return 1
    finally:
        logging.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
