from __future__ import annotations

import logging
import re
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from typing import Any

import config

SECRET_KEY_RE = re.compile(r"(gsk_|sk-|Bearer\s+)[A-Za-z0-9_\-]{6,}")

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(threadName)s | %(name)s | %(message)s"
_LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"
_NOISY_LOGGERS: tuple[str, ...] = ("httpx", "httpcore", "openai", "urllib3")

_CONFIG_LOCK = threading.Lock()
_CONFIGURED = False


def redact_secrets(text: str) -> str:
    """Маскирует API-ключи и Bearer-токены перед записью в лог или возвратом ошибки."""
    return SECRET_KEY_RE.sub(r"\1***REDACTED***", text or "")


class RedactingFormatter(logging.Formatter):
    """Форматтер логов, автоматически редактирующий секреты в сообщениях и traceback."""

    def format(self, record: logging.LogRecord) -> str:
        formatted = super().format(record)
        return redact_secrets(formatted)


def _is_tty(stream: Any) -> bool:
    try:
        return stream is not None and bool(stream.isatty())
    except Exception:
        return False


def _parse_level(level: str | int | None) -> int:
    if level is None:
        level = config.LOG_LEVEL
    if isinstance(level, int):
        return level
    if isinstance(level, str):
        resolved = getattr(logging, level.strip().upper(), None)
        if isinstance(resolved, int):
            return resolved
    return logging.INFO


def setup_logging(
    level: str | int | None = None,
    *,
    enable_console: bool | None = None,
) -> logging.Logger:
    """Идемпотентно настраивает файловую ротацию логов и безопасный вывод без консоли."""
    global _CONFIGURED

    with _CONFIG_LOCK:
        root_logger = logging.getLogger()
        if _CONFIGURED:
            return root_logger

        resolved_level = _parse_level(level)
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

        root_logger.setLevel(resolved_level)
        for existing in list(root_logger.handlers):
            root_logger.removeHandler(existing)
            try:
                existing.close()
            except Exception:
                pass

        formatter = RedactingFormatter(_LOG_FORMAT, datefmt=_LOG_DATEFMT)

        file_handler = RotatingFileHandler(
            filename=config.LOG_FILE_PATH,
            maxBytes=config.LOG_MAX_BYTES,
            backupCount=config.LOG_BACKUP_COUNT,
            encoding=config.LOG_ENCODING,
        )
        file_handler.setLevel(resolved_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

        stderr = sys.stderr
        has_writable_stderr = stderr is not None and hasattr(stderr, "write")
        should_attach_console = has_writable_stderr and (
            enable_console is True or (enable_console is None and _is_tty(stderr))
        )
        if should_attach_console:
            try:
                if hasattr(stderr, "reconfigure"):
                    stderr.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
            console_handler = logging.StreamHandler(stderr)
            console_handler.setLevel(resolved_level)
            console_handler.setFormatter(formatter)
            root_logger.addHandler(console_handler)

        for noisy_name in _NOISY_LOGGERS:
            logging.getLogger(noisy_name).setLevel(logging.WARNING)

        logging.captureWarnings(True)
        _CONFIGURED = True
        return root_logger


def get_logger(name: str) -> logging.Logger:
    """Возвращает логгер модуля, гарантируя предварительную инициализацию логирования."""
    if not _CONFIGURED:
        setup_logging()
    return logging.getLogger(name)


def _flush_handlers() -> None:
    for handler in list(logging.getLogger().handlers):
        try:
            handler.flush()
        except Exception:
            pass


def _write_crash_log(header: str, exc_info: tuple[Any, Any, Any]) -> None:
    try:
        tb_text = "".join(traceback.format_exception(*exc_info))
        safe_tb = redact_secrets(tb_text)
        crash_path = getattr(config, "CRASH_LOG_PATH", config.BASE_DIR / "crash.log")
        with open(crash_path, "a", encoding="utf-8") as f:
            f.write(f"\n=== {header} ===\n{safe_tb}\n")
    except Exception:
        pass


def install_global_exception_hooks() -> None:
    """Устанавливает перехватчики необработанных исключений для главного и фоновых потоков."""
    setup_logging()
    crash_logger = get_logger("jarvis.crash")

    def _sys_excepthook(exc_type: type[BaseException], exc_value: BaseException, exc_traceback: Any) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            if sys.__excepthook__ is not None:
                sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        _write_crash_log("Необработанное исключение (MainThread)", (exc_type, exc_value, exc_traceback))
        crash_logger.critical(
            "Необработанное исключение в главном потоке",
            exc_info=(exc_type, exc_value, exc_traceback),
        )
        _flush_handlers()

    def _threading_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and issubclass(args.exc_type, KeyboardInterrupt):
            return
        thread_name = args.thread.name if args.thread is not None else "unknown"
        _write_crash_log(
            f"Необработанное исключение (поток {thread_name})",
            (args.exc_type, args.exc_value, args.exc_traceback),
        )
        crash_logger.critical(
            "Необработанное исключение в фоновом потоке '%s'",
            thread_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        _flush_handlers()

    sys.excepthook = _sys_excepthook
    threading.excepthook = _threading_excepthook
