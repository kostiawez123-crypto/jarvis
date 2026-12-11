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

import config
from logger import get_logger, install_global_exception_hooks, redact_secrets, setup_logging
from security import prompt_cli_confirmation, register_cli_hitl_handler

setup_logging()
install_global_exception_hooks()
logger = get_logger(__name__)

import events
from core import JarvisCore

# Старое имя: внешние скрипты могли импортировать JarvisAssistant из main
JarvisAssistant = JarvisCore


def _has_interactive_stdin() -> bool:
    try:
        return sys.stdin is not None and bool(sys.stdin.isatty())
    except Exception:
        return False


def _print_error(event: events.Event) -> None:
    """Консоль: технические ошибки печатаются так же, как раньше печатались через print()."""
    print(f"[{event.get('where')} | {event.get('kind')}] {event.get('message')}", flush=True)


class ConsoleClient:
    """Консольный клиент ядра: читает команды из терминала и подтверждает опасные действия."""

    def __init__(self, core: JarvisCore) -> None:
        self.core = core

    def _loop(self) -> None:
        core = self.core
        register_cli_hitl_handler(prompt_cli_confirmation)
        try:
            while not core.should_exit:
                command = input(f"{core.data['name']} > ").strip()
                if command:
                    core.run_text_command(command, source="cli")
        except (EOFError, KeyboardInterrupt, RuntimeError, OSError):
            pass
        finally:
            if core.voice_loop is None or core.should_exit:
                core.exit_event.set()

    def start(self) -> None:
        register_cli_hitl_handler(prompt_cli_confirmation)
        threading.Thread(target=self._loop, name="jarvis-text", daemon=True).start()


def run(core: JarvisCore, voice: bool = True) -> None:
    """Запускает голос и консоль поверх ядра и ждёт команды на выход."""
    voice_ok = core.start_voice() if voice else False
    core.start_services()

    has_stdin = _has_interactive_stdin()
    if not voice_ok and not has_stdin:
        logger.critical(
            "Нет доступных каналов ввода: голосовой режим недоступен и отсутствует интерактивная консоль."
        )
        raise RuntimeError(
            "Нет доступных каналов ввода: голосовой режим недоступен и отсутствует интерактивная консоль."
        )

    if has_stdin:
        ConsoleClient(core).start()
    else:
        register_cli_hitl_handler(None)
        logger.info("Интерактивный ввод (TTY) отсутствует — работаю в безконсольном фоновом режиме.")

    try:
        while not core.exit_event.wait(0.5) and not core.should_exit:
            pass
    except KeyboardInterrupt:
        logger.info("Джарвис остановлен пользователем.")
    finally:
        register_cli_hitl_handler(None)
        core.stop()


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
        # Подписка до создания ядра: ошибка инициализации ИИ объявляется уже в конструкторе
        events.bus.subscribe(events.ERROR, _print_error)
        run(JarvisCore(), voice="--text" not in sys.argv)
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
