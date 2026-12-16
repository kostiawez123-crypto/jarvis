"""Тесты шлюза безопасности: уровни инструментов, пути, DEMO_MODE и подтверждения."""

import pytest

import config
import security
from security import SecurityLevel


@pytest.mark.parametrize(
    "tool, args, level",
    [
        ("format_disk", {}, SecurityLevel.FORBIDDEN),
        ("get_weather", {"city": "Кишинёв"}, SecurityLevel.SAFE),
        ("get_system_status", {}, SecurityLevel.SAFE),
        ("manage_application", {"action": "open", "app_name": "notepad"}, SecurityLevel.SAFE),
        ("manage_application", {"action": "запусти", "app_name": "Discord"}, SecurityLevel.SAFE),
        ("manage_application", {"action": "open", "app_name": r"C:\tools\run.bat"}, SecurityLevel.FORBIDDEN),
        ("manage_application", {"action": "open", "app_name": "script.ps1"}, SecurityLevel.FORBIDDEN),
        ("manage_application", {"action": "open", "app_name": "lsass.exe"}, SecurityLevel.FORBIDDEN),
        ("manage_application", {"action": "close", "app_name": "explorer"}, SecurityLevel.FORBIDDEN),
        ("manage_application", {"action": "close", "app_name": "python.exe"}, SecurityLevel.FORBIDDEN),
        ("manage_application", {"action": "close", "app_name": "chrome"}, SecurityLevel.SAFE),
        ("manage_application", {"action": "delete", "app_name": "chrome"}, SecurityLevel.FORBIDDEN),
        ("install_steam_game", {"game_name": "Dota 2"}, SecurityLevel.CRITICAL),
        ("install_steam_game", {"game_name": "  "}, SecurityLevel.FORBIDDEN),
        ("manage_jarvis_memory", {"action": "list"}, SecurityLevel.SAFE),
        ("manage_jarvis_memory", {"action": "remember", "fact": "люблю чай"}, SecurityLevel.SAFE),
        ("manage_jarvis_memory", {"action": "forget", "fact": "чай"}, SecurityLevel.CRITICAL),
        ("manage_jarvis_memory", {"action": "drop_table"}, SecurityLevel.FORBIDDEN),
        ("manage_system_power", {"action": "cancel"}, SecurityLevel.SAFE),
        ("manage_system_power", {"action": "lock"}, SecurityLevel.CRITICAL),
        ("manage_system_power", {"action": "shutdown"}, SecurityLevel.CRITICAL),
        ("manage_system_power", {"action": "format"}, SecurityLevel.FORBIDDEN),
    ],
)
def test_tool_levels(tool, args, level):
    assert security.classify_tool_call(tool, args)[0] == level


def test_close_needs_confirmation_when_configured(monkeypatch):
    monkeypatch.setattr(config, "CONFIRM_APP_CLOSE", True)
    level, desc = security.classify_tool_call("manage_application", {"action": "close", "app_name": "chrome"})
    assert level == SecurityLevel.CRITICAL and "chrome" in desc


def test_forget_all_is_described_as_full_wipe():
    _, desc = security.classify_tool_call("manage_jarvis_memory", {"action": "forget", "fact": "всё"})
    assert desc == "полная очистка фактов в памяти"


def test_path_outside_allowed_directories_is_forbidden():
    level, desc = security.classify_tool_call("get_weather", {"path": r"C:\Windows\System32\config"})
    assert level == SecurityLevel.FORBIDDEN and "за пределами" in desc


def test_path_inside_project_is_allowed():
    level, _ = security.classify_tool_call("get_weather", {"path": str(config.BASE_DIR / "notes.txt")})
    assert level == SecurityLevel.SAFE


def test_path_escape_with_dots_is_forbidden():
    # Относительный путь считается от папки проекта: столько «..», чтобы выйти к корню диска
    sneaky = "..\\" * len(config.BASE_DIR.parts) + "Windows\\win.ini"
    assert security.classify_tool_call("get_weather", {"path": sneaky})[0] == SecurityLevel.FORBIDDEN


def test_user_folders_are_allowed():
    downloads = config.Path.home() / "Downloads" / "отчёт.pdf"
    assert security.classify_tool_call("get_weather", {"path": str(downloads)})[0] == SecurityLevel.SAFE


def test_forbidden_call_is_not_executed():
    called = []
    result, executed = security.execute_through_security_gate("format_disk", lambda: called.append(1), {})
    assert executed is False and called == [] and "Уровень 0" in result


def test_demo_mode_blocks_shutdown_even_if_confirmed(monkeypatch):
    monkeypatch.setattr(config, "DEMO_MODE", True)
    called = []
    with security.hitl_channel_context("cli"):
        result, executed = security.execute_through_security_gate(
            "manage_system_power",
            lambda action: called.append(action),
            {"action": "shutdown"},
            confirm_fn=lambda _d: True,
        )
    assert executed is False and called == [] and "DEMO_MODE" in result


def test_critical_without_any_channel_is_denied():
    security.register_hitl_handler(None)
    security.register_cli_hitl_handler(None)
    called = []
    result, executed = security.execute_through_security_gate(
        "manage_system_power", lambda action: called.append(action), {"action": "lock"}
    )
    assert executed is False and called == [] and "недоступны" in result


def test_unknown_channel_is_denied_even_with_cli_handler():
    called = []
    with security.hitl_channel_context("gui"):
        _, executed = security.execute_through_security_gate(
            "manage_system_power",
            lambda action: called.append(action),
            {"action": "lock"},
            confirm_fn=lambda _d: True,
        )
    assert executed is False and called == []


def test_tool_error_is_reported_and_result_is_truncated():
    def broken():
        raise ValueError("сломалось")

    result, executed = security.execute_through_security_gate("get_system_status", broken, {})
    assert executed is True and "ValueError: сломалось" in result

    long_result, _ = security.execute_through_security_gate(
        "get_system_status", lambda: "x" * 5000, {}, max_result_chars=100
    )
    assert len(long_result) == 100


def test_dropped_args_are_mentioned():
    result, _ = security.execute_through_security_gate("get_system_status", lambda: "ok", {}, ["extra"])
    assert "проигнорированы лишние аргументы: ['extra']" in result
