from __future__ import annotations

from contextlib import contextmanager
import contextvars
from enum import IntEnum
from pathlib import Path
import threading
from typing import Any, Callable, Iterator

import config
import events
from logger import get_logger

logger = get_logger(__name__)


class SecurityLevel(IntEnum):
    """Уровни доступа шлюза безопасности."""

    FORBIDDEN = 0
    SAFE = 1
    CRITICAL = 2


HITLHandler = Callable[[str, float], bool]
CLI_HITLHandler = Callable[[str], bool]

_HITL_LOCK = threading.RLock()
_hitl_handler: HITLHandler | None = None
_cli_hitl_handler: CLI_HITLHandler | None = None
_HITL_CHANNEL: contextvars.ContextVar[str | None] = contextvars.ContextVar("hitl_channel", default=None)

_CLI_CONFIRM_WORDS: frozenset[str] = frozenset({
    "да",
    "д",
    "yes",
    "y",
    "подтверждаю",
    "выполняй",
    "разрешаю",
    "подтверди",
    "confirm",
})

SAFE_TOOLS: frozenset[str] = frozenset({
    "get_system_status",
    "search_or_open_web",
    "get_weather",
    "set_timer",
    "control_system_volume",
    "look_at_screen_or_camera",
    "set_reminder",
    "manage_timers",
    "manage_clipboard",
    "control_screen_brightness",
    "find_files",
})

WHITELISTED_TOOLS: frozenset[str] = SAFE_TOOLS | frozenset({
    "manage_application",
    "install_steam_game",
    "manage_jarvis_memory",
    "manage_system_power",
    "manage_notes",
    "open_file",
})

_APP_SAFE_ACTIONS: frozenset[str] = frozenset({
    "open",
    "start",
    "run",
    "открой",
    "запусти",
    "открыть",
})
_APP_CRITICAL_ACTIONS: frozenset[str] = frozenset({
    "close",
    "kill",
    "stop",
    "закрой",
    "выключи",
    "закрыть",
})
_CRITICAL_OPEN_BLOCKED_PROCESSES: frozenset[str] = (
    config.BLOCKED_SYSTEM_PROCESSES - {"explorer.exe", "python.exe", "pythonw.exe"}
)


_DISALLOWED_APP_EXTENSIONS: frozenset[str] = frozenset({
    ".bat",
    ".cmd",
    ".ps1",
    ".vbs",
    ".vbe",
    ".js",
    ".jse",
    ".wsf",
    ".msi",
    ".reg",
})


def _is_blocked_system_process(app_name: str, *, blocked: frozenset[str] | None = None) -> bool:
    pool = config.BLOCKED_SYSTEM_PROCESSES if blocked is None else blocked
    norm = (app_name or "").strip().lower()
    if not norm:
        return False
    leaf = Path(norm).name if ("\\" in norm or "/" in norm) else norm
    stem = leaf[:-4] if leaf.endswith(".exe") else leaf
    return leaf in pool or f"{stem}.exe" in pool or stem in pool


def is_blocked_system_process(app_name: str) -> bool:
    """Проверяет, входит ли процесс в полный чёрный список BLOCKED_SYSTEM_PROCESSES."""
    return _is_blocked_system_process(app_name)


def validate_app_launch_target(app_name: str, target_path: str | None = None) -> tuple[bool, str]:
    """Проверяет имя запроса и целевой путь/ярлык перед запуском приложения."""
    norm = (app_name or "").strip()
    if not norm:
        return False, "не указано имя приложения"

    if _is_blocked_system_process(norm, blocked=_CRITICAL_OPEN_BLOCKED_PROCESSES):
        return False, f"запуск системного процесса '{norm}' запрещён"

    if target_path is not None:
        target_str = str(target_path).strip()
        if not target_str:
            return False, "пустой путь к приложению"
        suffix = Path(target_str).suffix.lower()
        if suffix in _DISALLOWED_APP_EXTENSIONS:
            return False, f"запуск файла с расширением '{suffix}' запрещён"
        if _is_blocked_system_process(target_str, blocked=_CRITICAL_OPEN_BLOCKED_PROCESSES):
            return False, f"запуск системного процесса '{Path(target_str).name}' запрещён"

    return True, ""

_MEMORY_SAFE_ACTIONS: frozenset[str] = frozenset({
    "list",
    "read",
    "show",
    "список",
    "показать",
    "remember",
    "add",
    "save",
    "запомнить",
    "сохранить",
})
_MEMORY_CRITICAL_ACTIONS: frozenset[str] = frozenset({
    "forget",
    "delete",
    "remove",
    "clear",
    "забыть",
    "удалить",
})

_NOTES_SAFE_ACTIONS: frozenset[str] = frozenset({
    "add", "добавить", "запиши", "list", "show", "список", "показать",
    "done", "complete", "сделано", "выполнено", "clear_done", "очистить сделанное",
})
_NOTES_CRITICAL_ACTIONS: frozenset[str] = frozenset({"delete", "remove", "удалить", "clear", "очистить"})

_POWER_SAFE_ACTIONS: frozenset[str] = frozenset({
    "cancel",
    "abort",
    "отмена",
    "отменить",
})
_POWER_CRITICAL_LABELS: dict[str, str] = {
    "lock": "блокировка экрана",
    "заблокировать": "блокировка экрана",
    "блокировка": "блокировка экрана",
    "sleep": "перевод компьютера в спящий режим",
    "спящий режим": "перевод компьютера в спящий режим",
    "сон": "перевод компьютера в спящий режим",
    "shutdown": "выключение компьютера",
    "poweroff": "выключение компьютера",
    "выключить": "выключение компьютера",
    "выключение": "выключение компьютера",
    "restart": "перезагрузка компьютера",
    "reboot": "перезагрузка компьютера",
    "перезагрузить": "перезагрузка компьютера",
    "перезагрузка": "перезагрузка компьютера",
}

_DEMO_BLOCKED_POWER_ACTIONS: frozenset[str] = frozenset({
    "sleep",
    "спящий режим",
    "сон",
    "shutdown",
    "poweroff",
    "выключить",
    "выключение",
    "restart",
    "reboot",
    "перезагрузить",
    "перезагрузка",
})

PATH_ARG_NAMES: frozenset[str] = frozenset({
    "path",
    "filepath",
    "file_path",
    "target_path",
    "src",
    "dest",
    "directory",
    "dir",
    "folder",
})


def register_hitl_handler(handler: HITLHandler | None) -> None:
    """Регистрирует или сбрасывает голосовой обработчик подтверждений Уровня 2."""
    global _hitl_handler
    with _HITL_LOCK:
        _hitl_handler = handler


def get_hitl_handler() -> HITLHandler | None:
    """Возвращает текущий обработчик голосовых подтверждений (или None)."""
    with _HITL_LOCK:
        return _hitl_handler


def register_cli_hitl_handler(handler: CLI_HITLHandler | None) -> None:
    """Регистрирует или сбрасывает консольный (CLI) обработчик подтверждений Уровня 2."""
    global _cli_hitl_handler
    with _HITL_LOCK:
        _cli_hitl_handler = handler


def get_cli_hitl_handler() -> CLI_HITLHandler | None:
    """Возвращает текущий консольный (CLI) обработчик подтверждений (или None)."""
    with _HITL_LOCK:
        return _cli_hitl_handler


def get_hitl_channel() -> str | None:
    """Возвращает текущий источник команды ('cli', 'voice' или None)."""
    return _HITL_CHANNEL.get()


@contextmanager
def hitl_channel_context(channel: str | None) -> Iterator[None]:
    """Устанавливает источник команды ('cli' или 'voice') для текущего контекста выполнения."""
    token = _HITL_CHANNEL.set(channel)
    try:
        yield
    finally:
        _HITL_CHANNEL.reset(token)


def prompt_cli_confirmation(action_desc: str) -> bool:
    """Синхронно запрашивает подтверждение действия Уровня 2 в консоли."""
    try:
        answer = input(f"⚠️ Подтвердите действие: {action_desc} [да/нет]: ").strip().lower()
    except (EOFError, KeyboardInterrupt, OSError):
        return False
    return answer in _CLI_CONFIRM_WORDS


def _is_path_allowed(raw_path: Any) -> bool:
    if raw_path is None:
        return True
    text = str(raw_path).strip()
    if not text:
        return True

    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = config.BASE_DIR / candidate

    try:
        resolved = candidate.resolve()
    except OSError:
        return False

    for allowed_dir in config.ALLOWED_DIRECTORIES:
        try:
            if resolved.is_relative_to(allowed_dir.resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def _ask_confirmation(channel: str, action_desc: str, ask: Callable[[], bool]) -> bool:
    """Спрашивает подтверждение и объявляет об этом в шину (окно покажет, что Джарвис ждёт ответа)."""
    approved = False
    events.bus.emit(events.CONFIRM_REQUEST, action=action_desc, channel=channel)
    events.activity.set("confirming", True)
    try:
        approved = bool(ask())
        return approved
    finally:
        events.activity.set("confirming", False)
        events.bus.emit(events.CONFIRM_RESULT, action=action_desc, approved=approved)


def classify_tool_call(func_name: str, accepted_args: dict[str, Any]) -> tuple[SecurityLevel, str]:
    """Классифицирует вызов инструмента LLM по уровням безопасности 0, 1 и 2."""
    if func_name not in WHITELISTED_TOOLS:
        return SecurityLevel.FORBIDDEN, f"инструмент '{func_name}' отсутствует в белом списке"

    for key, val in accepted_args.items():
        if key in PATH_ARG_NAMES and not _is_path_allowed(val):
            return (
                SecurityLevel.FORBIDDEN,
                f"доступ к пути '{val}' за пределами разрешенных директорий запрещён",
            )

    if func_name in SAFE_TOOLS:
        return SecurityLevel.SAFE, func_name

    action = str(accepted_args.get("action", "")).strip().lower()

    if func_name == "manage_application":
        app_name = str(accepted_args.get("app_name", "")).strip() or "программы"
        if action in _APP_SAFE_ACTIONS:
            if "\\" in app_name or "/" in app_name or Path(app_name).suffix.lower() in _DISALLOWED_APP_EXTENSIONS:
                return SecurityLevel.FORBIDDEN, f"прямой запуск по пути или сценарию '{app_name}' запрещён"
            allowed, reason = validate_app_launch_target(app_name)
            if not allowed:
                return SecurityLevel.FORBIDDEN, reason
            return SecurityLevel.SAFE, f"запуск приложения {app_name}"
        if action in _APP_CRITICAL_ACTIONS:
            if _is_blocked_system_process(app_name):
                return SecurityLevel.FORBIDDEN, f"закрытие системного процесса '{app_name}' запрещено"
            if config.CONFIRM_APP_CLOSE:
                return SecurityLevel.CRITICAL, f"закрытие приложения {app_name}"
            return SecurityLevel.SAFE, f"закрытие приложения {app_name}"
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_application"

    if func_name == "install_steam_game":
        game_name = str(accepted_args.get("game_name", "")).strip()
        if not game_name:
            return SecurityLevel.FORBIDDEN, "не указано название игры (game_name)"
        return SecurityLevel.CRITICAL, f"установка игры '{game_name}' через Steam"

    if func_name == "manage_jarvis_memory":
        if action in _MEMORY_SAFE_ACTIONS:
            return SecurityLevel.SAFE, f"работа с памятью ({action})"
        if action in _MEMORY_CRITICAL_ACTIONS:
            fact = str(accepted_args.get("fact", "")).strip()
            if fact.lower() in ("all", "все", "всё"):
                return SecurityLevel.CRITICAL, "полная очистка фактов в памяти"
            return SecurityLevel.CRITICAL, "удаление данных из памяти"
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_jarvis_memory"

    if func_name == "manage_notes":
        if action in _NOTES_SAFE_ACTIONS:
            return SecurityLevel.SAFE, f"заметки ({action})"
        if action in _NOTES_CRITICAL_ACTIONS:
            if action in ("clear", "очистить"):
                return SecurityLevel.CRITICAL, "удаление всех заметок" if not accepted_args.get("kind") else (
                    f"удаление всех записей типа «{accepted_args.get('kind')}»"
                )
            return SecurityLevel.CRITICAL, f"удаление заметки «{accepted_args.get('text', '')}»"
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_notes"

    if func_name == "open_file":
        from desktop_tools import EXECUTABLE_EXTENSIONS

        target = str(accepted_args.get("path", "")).strip().strip('"')
        if Path(target).suffix.lower() in EXECUTABLE_EXTENSIONS:
            return SecurityLevel.FORBIDDEN, f"запуск программ и сценариев через open_file запрещён ({Path(target).name})"
        return SecurityLevel.SAFE, f"открытие файла {Path(target).name}"

    if func_name == "manage_system_power":
        if action in _POWER_SAFE_ACTIONS:
            return SecurityLevel.SAFE, "отмена запланированного выключения"
        if action in _POWER_CRITICAL_LABELS:
            return SecurityLevel.CRITICAL, _POWER_CRITICAL_LABELS[action]
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_system_power"

    return SecurityLevel.FORBIDDEN, f"инструмент '{func_name}' не прошёл проверку белого списка"


def execute_through_security_gate(
    func_name: str,
    func: Callable[..., str] | None,
    accepted_args: dict[str, Any],
    dropped_args: list[str] | None = None,
    *,
    max_result_chars: int = 2_000,
    confirm_fn: CLI_HITLHandler | None = None,
) -> tuple[str, bool]:
    """Единый диспетчер безопасности: Whitelist + проверка путей + универсальный HITL (голос / CLI)."""
    level, action_desc = classify_tool_call(func_name, accepted_args)

    if level == SecurityLevel.FORBIDDEN or func is None:
        logger.warning("[Security Gate | Уровень 0] Заблокировано: %s(%s) — %s", func_name, accepted_args, action_desc)
        return f"Отказано шлюзом безопасности (Уровень 0): {action_desc}.", False

    if config.DEMO_MODE and func_name == "manage_system_power":
        action = str(accepted_args.get("action", "")).strip().lower()
        if action in _DEMO_BLOCKED_POWER_ACTIONS:
            logger.warning("[Security Gate | DEMO_MODE] Заблокировано: %s(%s)", func_name, accepted_args)
            return (
                "Отказано шлюзом безопасности: в демонстрационном режиме (DEMO_MODE) "
                "команды выключения, перезагрузки и спящего режима ПК заблокированы.",
                False,
            )

    if level == SecurityLevel.CRITICAL:
        channel = get_hitl_channel()
        voice_handler = get_hitl_handler()
        cli_handler = confirm_fn if confirm_fn is not None else get_cli_hitl_handler()

        use_cli = channel == "cli" or (channel is None and voice_handler is None and cli_handler is not None)
        use_voice = channel == "voice" or (channel is None and voice_handler is not None)

        if use_cli:
            if cli_handler is None:
                logger.warning(
                    "[Security Gate | Уровень 2 | CLI HITL] Отказано (CLI-канал не зарегистрирован): %s(%s)",
                    func_name,
                    accepted_args,
                )
                return (
                    f"Отказано шлюзом безопасности: действие «{action_desc}» требует подтверждения в консоли, "
                    "но консольный канал подтверждения недоступен.",
                    False,
                )
            logger.warning(
                "[Security Gate | Уровень 2 | CLI HITL] Запрос консольного подтверждения: %s",
                action_desc,
            )
            try:
                approved = _ask_confirmation("cli", action_desc, lambda: cli_handler(action_desc))
            except Exception:
                logger.exception("[Security Gate | CLI HITL] Сбой консольного обработчика подтверждения")
                approved = False

            if not approved:
                logger.info("[Security Gate | Уровень 2 | CLI HITL] Пользователь отклонил действие: %s", action_desc)
                return f"Пользователь отклонил действие: {action_desc}.", False
        elif use_voice:
            if voice_handler is None:
                logger.warning(
                    "[Security Gate | Уровень 2 | HITL] Отказано (голосовой канал недоступен): %s(%s)",
                    func_name,
                    accepted_args,
                )
                return (
                    f"Отказано шлюзом безопасности: действие «{action_desc}» требует голосового подтверждения, "
                    "но голосовой канал подтверждения недоступен.",
                    False,
                )
            logger.warning(
                "[Security Gate | Уровень 2 | HITL] Запрос голосового подтверждения (%s сек.): %s",
                int(config.HITL_TIMEOUT_SEC),
                action_desc,
            )
            try:
                approved = _ask_confirmation(
                    "voice", action_desc, lambda: voice_handler(action_desc, config.HITL_TIMEOUT_SEC)
                )
            except Exception:
                logger.exception("[Security Gate | HITL] Сбой голосового обработчика подтверждения")
                approved = False

            if not approved:
                logger.info("[Security Gate | Уровень 2 | HITL] Отмена операции: %s", action_desc)
                return (
                    f"Пользователь отклонил действие или истёк таймаут ({int(config.HITL_TIMEOUT_SEC)} сек.): "
                    f"{action_desc}.",
                    False,
                )
        else:
            logger.warning(
                "[Security Gate | Уровень 2] Отказано (нет доступного HITL-канала): %s(%s)",
                func_name,
                accepted_args,
            )
            return (
                f"Отказано шлюзом безопасности: действие «{action_desc}» требует подтверждения, "
                "но голосовой и консольный каналы подтверждения недоступны.",
                False,
            )

        logger.info("[Security Gate | Уровень 2 | HITL] Подтверждено: %s", action_desc)
    else:
        logger.info("[Security Gate | Уровень 1] Разрешено: %s(%s)", func_name, accepted_args)

    try:
        result = str(func(**accepted_args))
    except Exception as exc:
        logger.exception("Ошибка выполнения инструмента '%s'", func_name)
        result = f"Ошибка выполнения '{func_name}': {type(exc).__name__}: {exc}"

    if dropped_args:
        result += f" (проигнорированы лишние аргументы: {dropped_args})"

    return result[:max_result_chars], True
