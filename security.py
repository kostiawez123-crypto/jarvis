from __future__ import annotations

from enum import IntEnum
from pathlib import Path
import threading
from typing import Any, Callable

import config
from logger import get_logger

logger = get_logger(__name__)


class SecurityLevel(IntEnum):
    """Уровни доступа шлюза безопасности."""

    FORBIDDEN = 0
    SAFE = 1
    CRITICAL = 2


HITLHandler = Callable[[str, float], bool]

_HITL_LOCK = threading.RLock()
_hitl_handler: HITLHandler | None = None

SAFE_TOOLS: frozenset[str] = frozenset({
    "get_system_status",
    "search_or_open_web",
    "get_weather",
    "set_timer",
    "control_system_volume",
})

WHITELISTED_TOOLS: frozenset[str] = SAFE_TOOLS | frozenset({
    "manage_application",
    "manage_jarvis_memory",
    "manage_system_power",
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
            return SecurityLevel.CRITICAL, f"закрытие приложения {app_name}"
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_application"

    if func_name == "manage_jarvis_memory":
        if action in _MEMORY_SAFE_ACTIONS:
            return SecurityLevel.SAFE, f"работа с памятью ({action})"
        if action in _MEMORY_CRITICAL_ACTIONS:
            fact = str(accepted_args.get("fact", "")).strip()
            if fact.lower() in ("all", "все", "всё"):
                return SecurityLevel.CRITICAL, "полная очистка фактов в памяти"
            return SecurityLevel.CRITICAL, "удаление данных из памяти"
        return SecurityLevel.FORBIDDEN, f"недопустимое действие '{action}' для manage_jarvis_memory"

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
) -> tuple[str, bool]:
    """Единый диспетчер безопасности: Whitelist + проверка путей + голосовой HITL (Уровень 2)."""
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
        handler = get_hitl_handler()
        if handler is None:
            logger.warning(
                "[Security Gate | Уровень 2] Отказано (нет голосового HITL-канала): %s(%s)",
                func_name,
                accepted_args,
            )
            return (
                f"Отказано шлюзом безопасности: действие «{action_desc}» требует голосового "
                "подтверждения, но голосовой интерфейс недоступен.",
                False,
            )

        logger.warning(
            "[Security Gate | Уровень 2 | HITL] Запрос голосового подтверждения (%s сек.): %s",
            int(config.HITL_TIMEOUT_SEC),
            action_desc,
        )
        try:
            approved = bool(handler(action_desc, config.HITL_TIMEOUT_SEC))
        except Exception:
            logger.exception("[Security Gate | HITL] Сбой обработчика подтверждения")
            approved = False

        if not approved:
            logger.info("[Security Gate | Уровень 2 | HITL] Отмена операции: %s", action_desc)
            return (
                f"Операция отменена пользователем или по таймауту ({int(config.HITL_TIMEOUT_SEC)} сек.): "
                f"{action_desc}.",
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
