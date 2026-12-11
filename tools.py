from __future__ import annotations

import ctypes
import datetime
import difflib
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import winreg
from pathlib import Path
from typing import Any, Callable

import httpx
import psutil

try:
    import comtypes
    from ctypes import POINTER, cast
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    PYCAW_AVAILABLE = True
except ImportError:
    PYCAW_AVAILABLE = False

import config
import timers
from logger import get_logger
from security import is_blocked_system_process, validate_app_launch_target
from vision import look
from desktop_tools import control_screen_brightness, find_files, manage_clipboard, open_file
from notes import manage_notes

logger = get_logger(__name__)

MEMORY_FILE_PATH: Path = config.MEMORY_FILE_PATH
MEMORY_LOCK = threading.RLock()
_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_DEMO_BLOCKED_POWER_ACTIONS: set[str] = {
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
}

MAX_FACTS: int = 50
MAX_FACT_LEN: int = 200
MAX_TIMER_SECONDS: int = timers.MAX_TIMER_SECONDS
SUBPROCESS_TIMEOUT_SEC: int = 5

_WIN_DIR: str = os.environ.get("SystemRoot", r"C:\Windows")
_SYS32_DIR: str = os.path.join(_WIN_DIR, "System32")
_LOCAL_APPDATA: str = os.environ.get("LOCALAPPDATA", os.path.expanduser(r"~\AppData\Local"))
_ROAMING_APPDATA: str = os.environ.get("APPDATA", os.path.expanduser(r"~\AppData\Roaming"))
_PROG_FILES: str = os.environ.get("ProgramFiles", r"C:\Program Files")
_PROG_FILES_X86: str = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")

URI_TARGETS: set[str] = {"ms-settings:"}


def _find_latest_glob(patterns: tuple[str, ...]) -> str | None:
    found: list[str] = []
    for pat in patterns:
        found.extend(p for p in glob.glob(pat) if os.path.isfile(p))
    if not found:
        return None
    found.sort(key=os.path.getmtime, reverse=True)
    return found[0]


def _find_in_app_paths_registry(exe_names: tuple[str, ...]) -> str | None:
    subkey_path = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for exe_name in exe_names:
            cand = exe_name if exe_name.lower().endswith(".exe") else f"{exe_name}.exe"
            try:
                with winreg.OpenKey(hive, f"{subkey_path}\\{cand}") as k:
                    val, _ = winreg.QueryValueEx(k, "")
                    exe_path = os.path.expandvars(str(val).strip().strip('"'))
                    if exe_path and os.path.isfile(exe_path):
                        return exe_path
            except OSError:
                continue
    return None


def _find_steam_from_registry() -> str | None:
    for hive, subkey, value_name in (
        (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamExe"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
    ):
        try:
            with winreg.OpenKey(hive, subkey) as k:
                val, _ = winreg.QueryValueEx(k, value_name)
                raw = os.path.normpath(os.path.expandvars(str(val).strip().strip('"')))
                cand = raw if raw.lower().endswith(".exe") else os.path.join(raw, "steam.exe")
                if os.path.isfile(cand):
                    return cand
        except OSError:
            continue
    return None


def _smart_find_executable(
    *,
    candidates: tuple[str, ...] = (),
    globs: tuple[str, ...] = (),
    which_names: tuple[str, ...] = (),
    registry_exes: tuple[str, ...] = (),
    fallback: str = "",
) -> str:
    """Умный поиск исполняемого файла по Program Files, Program Files (x86), LocalAppData, реестру и PATH."""
    for path in candidates:
        if path and os.path.isfile(path):
            return path

    glob_hit = _find_latest_glob(globs)
    if glob_hit:
        return glob_hit

    for name in which_names:
        hit = shutil.which(name)
        if hit and os.path.isfile(hit):
            return hit

    reg_hit = _find_in_app_paths_registry(registry_exes or which_names)
    if reg_hit:
        return reg_hit

    return fallback or (candidates[0] if candidates else "")


def _find_roblox_exe() -> str:
    return _smart_find_executable(
        globs=(
            os.path.join(_LOCAL_APPDATA, "Roblox", "Versions", "version-*", "RobloxPlayerBeta.exe"),
            os.path.join(_PROG_FILES_X86, "Roblox", "Versions", "version-*", "RobloxPlayerBeta.exe"),
            os.path.join(_PROG_FILES, "Roblox", "Versions", "version-*", "RobloxPlayerBeta.exe"),
        ),
        which_names=("RobloxPlayerBeta", "RobloxPlayerBeta.exe"),
        fallback=os.path.join(_LOCAL_APPDATA, "Roblox", "Versions", "RobloxPlayerBeta.exe"),
    )


def _find_discord_exe() -> str:
    return _smart_find_executable(
        globs=(
            os.path.join(_LOCALAPPDATA_DISCORD := os.path.join(_LOCAL_APPDATA, "Discord"), "app-*", "Discord.exe"),
            os.path.join(_PROG_FILES, "Discord", "app-*", "Discord.exe"),
        ),
        candidates=(
            os.path.join(_LOCALAPPDATA_DISCORD, "Discord.exe"),
            os.path.join(_PROG_FILES, "Discord", "Discord.exe"),
            os.path.join(_PROG_FILES_X86, "Discord", "Discord.exe"),
        ),
        which_names=("Discord", "Discord.exe", "discord"),
        fallback=os.path.join(_LOCALAPPDATA_DISCORD, "Update.exe"),
    )


def _find_steam_exe() -> str:
    reg_steam = _find_steam_from_registry()
    if reg_steam:
        return reg_steam
    return _smart_find_executable(
        candidates=(
            os.path.join(_PROG_FILES_X86, "Steam", "steam.exe"),
            os.path.join(_PROG_FILES, "Steam", "steam.exe"),
            r"D:\Steam\steam.exe",
            r"C:\Steam\steam.exe",
        ),
        which_names=("steam", "steam.exe"),
        registry_exes=("steam.exe",),
        fallback=os.path.join(_PROG_FILES_X86, "Steam", "steam.exe"),
    )


def _build_app_resolvers() -> dict[str, Callable[[], str]]:
    return {
        "notepad": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_SYS32_DIR, "notepad.exe"),
                os.path.join(_WIN_DIR, "notepad.exe"),
                os.path.join(_LOCAL_APPDATA, "Microsoft", "WindowsApps", "notepad.exe"),
            ),
            which_names=("notepad", "notepad.exe"),
        ),
        "calculator": lambda: _smart_find_executable(
            candidates=(os.path.join(_SYS32_DIR, "calc.exe"),),
            which_names=("calc", "calc.exe"),
        ),
        "explorer": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_WIN_DIR, "explorer.exe"),
                os.path.join(_SYS32_DIR, "explorer.exe"),
            ),
            which_names=("explorer", "explorer.exe"),
        ),
        "paint": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_SYS32_DIR, "mspaint.exe"),
                os.path.join(_LOCAL_APPDATA, "Microsoft", "WindowsApps", "mspaint.exe"),
            ),
            which_names=("mspaint", "mspaint.exe"),
        ),
        "taskmgr": lambda: _smart_find_executable(
            candidates=(os.path.join(_SYS32_DIR, "taskmgr.exe"),),
            which_names=("taskmgr", "taskmgr.exe"),
        ),
        "control": lambda: _smart_find_executable(
            candidates=(os.path.join(_SYS32_DIR, "control.exe"),),
            which_names=("control", "control.exe"),
        ),
        "settings": lambda: "ms-settings:",
        "brave": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_PROG_FILES, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
                os.path.join(_PROG_FILES_X86, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
                os.path.join(_LOCAL_APPDATA, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            ),
            which_names=("brave", "brave.exe"),
            registry_exes=("brave.exe",),
        ),
        "chrome": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_PROG_FILES, "Google", "Chrome", "Application", "chrome.exe"),
                os.path.join(_PROG_FILES_X86, "Google", "Chrome", "Application", "chrome.exe"),
                os.path.join(_LOCAL_APPDATA, "Google", "Chrome", "Application", "chrome.exe"),
            ),
            which_names=("chrome", "chrome.exe"),
            registry_exes=("chrome.exe",),
        ),
        "telegram": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_ROAMING_APPDATA, "Telegram Desktop", "Telegram.exe"),
                os.path.join(_LOCAL_APPDATA, "Telegram Desktop", "Telegram.exe"),
                os.path.join(_PROG_FILES, "Telegram Desktop", "Telegram.exe"),
                os.path.join(_PROG_FILES_X86, "Telegram Desktop", "Telegram.exe"),
                os.path.join(_LOCAL_APPDATA, "Microsoft", "WindowsApps", "Telegram.exe"),
            ),
            which_names=("Telegram", "Telegram.exe", "telegram"),
            registry_exes=("Telegram.exe",),
        ),
        "discord": _find_discord_exe,
        "steam": _find_steam_exe,
        "vs code": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_LOCAL_APPDATA, "Programs", "Microsoft VS Code", "Code.exe"),
                os.path.join(_PROG_FILES, "Microsoft VS Code", "Code.exe"),
                os.path.join(_PROG_FILES_X86, "Microsoft VS Code", "Code.exe"),
            ),
            which_names=("code", "Code.exe"),
            registry_exes=("Code.exe",),
        ),
        "roblox": _find_roblox_exe,
        "claude": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_LOCAL_APPDATA, "AnthropicClaude", "claude.exe"),
                os.path.join(_LOCAL_APPDATA, "Programs", "claude-desktop", "Claude.exe"),
                os.path.join(_LOCAL_APPDATA, "Microsoft", "WindowsApps", "claude-desktop.exe"),
                os.path.join(_PROG_FILES, "Claude", "Claude.exe"),
            ),
            globs=(os.path.join(_LOCAL_APPDATA, "AnthropicClaude", "app-*", "claude.exe"),),
            which_names=("claude", "claude-desktop.exe", "Claude.exe"),
        ),
        "gemini": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_LOCAL_APPDATA, "Google", "Gemini", "Gemini.exe"),
                os.path.join(_PROG_FILES, "Google", "Gemini", "Gemini.exe"),
                os.path.join(_PROG_FILES_X86, "Google", "Gemini", "Gemini.exe"),
            ),
            which_names=("gemini", "Gemini.exe"),
        ),
        "liner": lambda: _smart_find_executable(
            candidates=(
                os.path.join(_LOCAL_APPDATA, "Programs", "liner", "liner.exe"),
                os.path.join(_PROG_FILES, "Liner", "liner.exe"),
            ),
            which_names=("liner", "liner.exe"),
        ),
    }


_CANONICAL_APP_RESOLVERS: dict[str, Callable[[], str]] = _build_app_resolvers()

# Канонические имена поддерживаемых приложений (используются в TOOLS_SCHEMA)
SUPPORTED_APPS: tuple[str, ...] = (
    "brave",
    "chrome",
    "telegram",
    "discord",
    "steam",
    "vs code",
    "roblox",
    "notepad",
    "calculator",
    "explorer",
    "paint",
    "taskmgr",
    "control",
    "settings",
    "claude",
    "gemini",
    "liner",
)

# Единая таблица синонимов -> (канонический ключ запуска, имя процесса для закрытия)
_APP_SPECS: dict[str, tuple[str, str]] = {
    "notepad": ("notepad", "notepad.exe"),
    "блокнот": ("notepad", "notepad.exe"),
    "calculator": ("calculator", "CalculatorApp.exe"),
    "calc": ("calculator", "CalculatorApp.exe"),
    "калькулятор": ("calculator", "CalculatorApp.exe"),
    "explorer": ("explorer", "explorer.exe"),
    "проводник": ("explorer", "explorer.exe"),
    "paint": ("paint", "mspaint.exe"),
    "пейнт": ("paint", "mspaint.exe"),
    "taskmgr": ("taskmgr", "taskmgr.exe"),
    "диспетчер задач": ("taskmgr", "taskmgr.exe"),
    "control": ("control", "control.exe"),
    "панель управления": ("control", "control.exe"),
    "settings": ("settings", "SystemSettings.exe"),
    "настройки": ("settings", "SystemSettings.exe"),
    "параметры": ("settings", "SystemSettings.exe"),
    "brave": ("brave", "brave.exe"),
    "брейв": ("brave", "brave.exe"),
    "браузер": ("brave", "brave.exe"),
    "chrome": ("chrome", "chrome.exe"),
    "google chrome": ("chrome", "chrome.exe"),
    "хром": ("chrome", "chrome.exe"),
    "telegram": ("telegram", "Telegram.exe"),
    "телеграм": ("telegram", "Telegram.exe"),
    "discord": ("discord", "Discord.exe"),
    "дискорд": ("discord", "Discord.exe"),
    "steam": ("steam", "steam.exe"),
    "стим": ("steam", "steam.exe"),
    "vs code": ("vs code", "Code.exe"),
    "vscode": ("vs code", "Code.exe"),
    "вс код": ("vs code", "Code.exe"),
    "roblox": ("roblox", "RobloxPlayerBeta.exe"),
    "роблокс": ("roblox", "RobloxPlayerBeta.exe"),
    "claude": ("claude", "claude.exe"),
    "клод": ("claude", "claude.exe"),
    "gemini": ("gemini", "Gemini.exe"),
    "джемини": ("gemini", "Gemini.exe"),
    "liner": ("liner", "liner.exe"),
    "лайнер": ("liner", "liner.exe"),
}

# APPS_OPEN_MAP и PROCESS_CLOSE_MAP строго синхронизированы по ключам
APPS_OPEN_MAP: dict[str, str] = {
    alias: _CANONICAL_APP_RESOLVERS[canon]() for alias, (canon, _) in _APP_SPECS.items()
}
PROCESS_CLOSE_MAP: dict[str, str] = {
    alias: proc_name for alias, (_, proc_name) in _APP_SPECS.items()
}

PROTECTED_PROCESSES: set[str] = set(config.BLOCKED_SYSTEM_PROCESSES)
_CRITICAL_OPEN_BLOCKED: set[str] = set(config.BLOCKED_SYSTEM_PROCESSES) - {
    "explorer.exe",
    "python.exe",
    "pythonw.exe",
}

QUICK_SITES_MAP: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "ютуб": "https://www.youtube.com",
    "google": "https://www.google.com",
    "гугл": "https://www.google.com",
    "github": "https://github.com",
    "гитхаб": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
    "wikipedia": "https://ru.wikipedia.org",
    "википедия": "https://ru.wikipedia.org",
    "gmail": "https://mail.google.com",
    "почта": "https://mail.google.com",
}

def cancel_all_timers() -> int:
    """Отменяет все таймеры и напоминания (они удаляются и из файла)."""
    return timers.manager.cancel_all()


def start_timers() -> None:
    """Загружает сохранённые таймеры и запускает их отсчёт (при запуске Джарвиса)."""
    timers.manager.start()


def stop_timers() -> None:
    """Останавливает отсчёт при выходе; таймеры остаются в файле и сработают после перезапуска."""
    timers.manager.stop()


def _get_volume_interface_raw():
    if not PYCAW_AVAILABLE:
        raise RuntimeError("Библиотека pycaw или comtypes не установлена.")

    speakers = AudioUtilities.GetSpeakers()
    if speakers is None:
        raise RuntimeError("Аудиоустройство вывода (динамики/наушники) не найдено.")

    if hasattr(speakers, "EndpointVolume") and speakers.EndpointVolume is not None:
        return speakers.EndpointVolume

    interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    return cast(interface, POINTER(IAudioEndpointVolume))


def _with_volume(fn: Callable[[Any], str]) -> str:
    if not PYCAW_AVAILABLE:
        raise RuntimeError("Библиотека pycaw или comtypes не установлена.")

    comtypes.CoInitialize()
    try:
        vol = _get_volume_interface_raw()
        try:
            return fn(vol)
        finally:
            del vol
    finally:
        comtypes.CoUninitialize()


def _is_blocked_for_open(target_path: str) -> bool:
    leaf = Path(target_path).name.lower()
    return leaf in _CRITICAL_OPEN_BLOCKED


def _launch_target(target_path: str, display_name: str, extra_args: tuple[str, ...] = ()) -> str:
    if target_path in URI_TARGETS:
        os.startfile(target_path)
        return f"Успешно: системное окно '{display_name}' открыто."

    if _is_blocked_for_open(target_path):
        return f"Отказано: запуск критического системного процесса '{Path(target_path).name}' запрещён."

    if target_path.lower().endswith((".lnk", ".url", ".appref-ms")):
        os.startfile(target_path)
        return f"Успешно: приложение '{display_name}' запущено."

    creation_flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        [target_path, *extra_args],
        shell=False,
        close_fds=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creation_flags,
    )
    return f"Успешно: приложение '{display_name}' запущено."


_SHORTCUT_BLACKLIST: tuple[str, ...] = (
    "удалить",
    "деинсталлировать",
    "uninstall",
    "setup",
    "delete",
)
_APP_INDEX_LOCK = threading.RLock()
_APP_INDEX: dict[str, str] | None = None


_STEAM_VDF_PATH_RE = re.compile(r'"path"\s+"([^"]+)"', re.IGNORECASE)
_STEAM_ACF_APPID_RE = re.compile(r'"appid"\s+"(\d+)"', re.IGNORECASE)
_STEAM_ACF_NAME_RE = re.compile(r'"name"\s+"([^"]+)"', re.IGNORECASE)


def _get_steam_root_dir() -> Path | None:
    """Находит корневую папку Steam через реестр Windows или стандартные пути."""
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for subkey in (r"Software\Valve\Steam", r"Software\WOW6432Node\Valve\Steam"):
            try:
                with winreg.OpenKey(hive, subkey) as key:
                    val, _ = winreg.QueryValueEx(key, "SteamPath")
                    if val:
                        candidate = Path(str(val))
                        if candidate.is_dir():
                            return candidate
            except OSError:
                continue

    for fallback in (Path(r"C:\Program Files (x86)\Steam"), Path(r"D:\Steam")):
        if fallback.is_dir():
            return fallback
    return None


def _index_steam_games(index: dict[str, str]) -> None:
    """Добавляет в индекс установленные игры Steam из libraryfolders.vdf и appmanifest_*.acf."""
    try:
        steam_root = _get_steam_root_dir()
        if steam_root is None:
            return

        library_roots: list[Path] = [steam_root]
        vdf_path = steam_root / "steamapps" / "libraryfolders.vdf"
        if vdf_path.is_file():
            try:
                vdf_text = vdf_path.read_text(encoding="utf-8", errors="ignore")
                for raw_path in _STEAM_VDF_PATH_RE.findall(vdf_text):
                    lib_path = Path(raw_path.replace("\\\\", "\\"))
                    if lib_path.is_dir() and lib_path not in library_roots:
                        library_roots.append(lib_path)
            except OSError:
                pass

        for lib_root in library_roots:
            steamapps_dir = lib_root / "steamapps"
            if not steamapps_dir.is_dir():
                continue
            try:
                for acf in steamapps_dir.glob("appmanifest_*.acf"):
                    if not acf.is_file():
                        continue
                    try:
                        text = acf.read_text(encoding="utf-8", errors="ignore")
                    except OSError:
                        continue
                    appid_match = _STEAM_ACF_APPID_RE.search(text)
                    name_match = _STEAM_ACF_NAME_RE.search(text)
                    if not appid_match or not name_match:
                        continue
                    appid = appid_match.group(1).strip()
                    game_name = name_match.group(1).strip().lower()
                    if game_name and appid:
                        index.setdefault(game_name, f"steam://rungameid/{appid}")
            except OSError:
                continue
    except Exception:
        pass


def build_app_index() -> dict[str, str]:
    """Сканирует меню «Пуск», Рабочий стол и библиотеки Steam, строя индекс {имя: путь/URI}."""
    folders: list[Path] = [
        Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs",
    ]
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        folders.append(
            Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        )

    home = Path.home()
    folders.extend([
        home / "Desktop",
        home / "OneDrive" / "Desktop",
    ])

    index: dict[str, str] = {}
    for folder in folders:
        if not folder.exists() or not folder.is_dir():
            continue
        try:
            for file in folder.rglob("*"):
                if not file.is_file():
                    continue
                suffix = file.suffix.lower()
                if suffix not in (".lnk", ".url"):
                    continue
                name = file.stem.strip().lower()
                if not name or any(bad in name for bad in _SHORTCUT_BLACKLIST):
                    continue
                existing = index.get(name)
                if existing is not None and existing.lower().endswith(".lnk") and suffix == ".url":
                    continue
                index[name] = str(file)
        except OSError:
            continue

    _index_steam_games(index)
    return index


def _get_app_index(*, force_refresh: bool = False) -> dict[str, str]:
    global _APP_INDEX
    with _APP_INDEX_LOCK:
        if _APP_INDEX is None or force_refresh:
            _APP_INDEX = build_app_index()
        return _APP_INDEX


def _search_app_index(query: str, index: dict[str, str]) -> tuple[str, str] | None:
    """Трёхступенчатый поиск: точное совпадение -> подстрока -> difflib fuzzy."""
    exact = index.get(query)
    if exact:
        return query, exact

    for key, path in index.items():
        if query in key:
            return key, path

    matches = difflib.get_close_matches(query, index.keys(), n=1, cutoff=0.6)
    if matches:
        matched_key = matches[0]
        return matched_key, index[matched_key]

    return None


def open_app(app_name: str) -> str:
    """Динамически ищет и запускает приложение по индексу меню «Пуск» с проверкой безопасности."""
    global _APP_INDEX
    display_name = (app_name or "").strip()
    query = display_name.lower()
    if not query:
        return "Ошибка: не указано имя приложения (app_name)."

    allowed, reason = validate_app_launch_target(query)
    if not allowed:
        return f"Отказано: {reason}."

    queries_to_try: list[str] = [query]
    if query in _APP_SPECS:
        canon, _ = _APP_SPECS[query]
        if canon not in queries_to_try:
            queries_to_try.append(canon)

    index = _get_app_index()
    found: tuple[str, str] | None = None
    for q in queries_to_try:
        found = _search_app_index(q, index)
        if found is not None:
            break

    # Fallback: пересобираем индекс один раз, если программа установлена после старта ассистента
    if found is None:
        index = _get_app_index(force_refresh=True)
        for q in queries_to_try:
            found = _search_app_index(q, index)
            if found is not None:
                break

    if found is not None:
        matched_name, found_path = found
        allowed, reason = validate_app_launch_target(query, found_path)
        if not allowed:
            return f"Отказано: {reason}."
        try:
            os.startfile(found_path)
            return f"Успешно: приложение '{matched_name}' запущено."
        except OSError as exc:
            return f"Ошибка при запуске приложения '{matched_name}': {exc}"

    # Резерв для системных утилит и URI без .lnk в меню «Пуск» (например, settings, notepad, calc)
    if query in _APP_SPECS:
        canon, _ = _APP_SPECS[query]
        target = _CANONICAL_APP_RESOLVERS[canon]()
        APPS_OPEN_MAP[query] = target
        if target in URI_TARGETS:
            return _launch_target(target, display_name)
        if target and os.path.isfile(target):
            if canon == "discord" and Path(target).name.lower() == "update.exe":
                return _launch_target(target, display_name, extra_args=("--processStart", "Discord.exe"))
            return _launch_target(target, display_name)

    return f"Программа '{display_name}' не найдена."


def _open_app(norm_app: str, display_name: str) -> str:
    return open_app(display_name or norm_app)


def _close_app(norm_app: str, display_name: str) -> str:
    if is_blocked_system_process(norm_app):
        return f"Отказано: системный процесс '{display_name}' защищён от закрытия."

    query = norm_app[:-4] if norm_app.endswith(".exe") else norm_app
    queries_to_try: list[str] = [query]
    if norm_app in PROCESS_CLOSE_MAP:
        mapped = PROCESS_CLOSE_MAP[norm_app].lower()
        mapped_stem = mapped[:-4] if mapped.endswith(".exe") else mapped
        if mapped_stem not in queries_to_try:
            queries_to_try.append(mapped_stem)

    current_pid = os.getpid()
    win_dir_norm = os.path.normcase(os.path.abspath(_WIN_DIR))
    stem_to_procs: dict[str, list[tuple[str, psutil.Process]]] = {}

    for proc in psutil.process_iter(["pid", "name", "exe"]):
        try:
            pid = proc.info.get("pid")
            raw_name = (proc.info.get("name") or "").strip()
            if not raw_name or pid == current_pid:
                continue
            exe_path = (proc.info.get("exe") or "").strip()
            if exe_path:
                exe_norm = os.path.normcase(os.path.abspath(exe_path))
                if exe_norm == win_dir_norm or exe_norm.startswith(win_dir_norm + os.sep):
                    continue
            proc_name = raw_name.lower()
            stem = proc_name[:-4] if proc_name.endswith(".exe") else proc_name
            if not stem:
                continue
            stem_to_procs.setdefault(stem, []).append((raw_name, proc))
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    matched_stem: str | None = None
    available_stems = list(stem_to_procs.keys())
    for q in queries_to_try:
        if q in stem_to_procs:
            matched_stem = q
            break
        sub = next((s for s in available_stems if q in s), None)
        if sub is not None:
            matched_stem = sub
            break
        fuzzy = difflib.get_close_matches(q, available_stems, n=1, cutoff=0.78)
        if fuzzy:
            matched_stem = fuzzy[0]
            break

    if matched_stem is None:
        return f"Информация: приложение '{display_name}' сейчас не запущено."

    matched_entries = stem_to_procs[matched_stem]
    for raw_name, _ in matched_entries:
        if is_blocked_system_process(raw_name):
            return f"Отказано: системный процесс '{raw_name}' защищён от закрытия."

    targets_to_close = [proc for _, proc in matched_entries]
    proc_display = matched_entries[0][0]

    for proc in targets_to_close:
        try:
            proc.terminate()
        except psutil.Error:
            pass

    _, still_alive = psutil.wait_procs(targets_to_close, timeout=3.0)

    for proc in still_alive:
        try:
            proc.kill()
        except psutil.Error:
            pass

    return f"Успешно: закрыто процессов '{proc_display}' ({len(targets_to_close)} шт.)."


def manage_application(action: str, app_name: str) -> str:
    try:
        norm_action = (action or "").strip().lower()
        norm_app = (app_name or "").strip().lower()

        if not norm_app:
            return "Ошибка: не указано имя приложения (app_name)."

        if norm_action in ("open", "start", "run", "открой", "запусти", "открыть"):
            return _open_app(norm_app, app_name.strip())

        if norm_action in ("close", "kill", "stop", "закрой", "выключи", "закрыть"):
            return _close_app(norm_app, app_name.strip())

        return (
            f"Ошибка: неизвестное действие '{action}'. "
            "Используйте 'open' для запуска или 'close' для закрытия."
        )
    except Exception as exc:
        return f"Ошибка при управлении приложением '{app_name}' (действие '{action}'): {exc}"


def control_system_volume(action: str, level: int = 50) -> str:
    try:
        norm_action = (action or "").strip().lower()

        def _volume_op(volume: Any) -> str:
            current_scalar = float(volume.GetMasterVolumeLevelScalar())
            current_percent = round(current_scalar * 100)
            is_muted = bool(volume.GetMute())

            if norm_action in ("status", "get", "check", "статус"):
                mute_str = "звук выключен (Mute)" if is_muted else "звук включен"
                return f"Текущая системная громкость: {current_percent}% ({mute_str})."

            if norm_action in ("mute", "выключить", "без звука"):
                volume.SetMute(1, None)
                return f"Успешно: системный звук выключен (Mute). Уровень громкости был {current_percent}%."

            if norm_action in ("unmute", "включить"):
                volume.SetMute(0, None)
                return f"Успешно: системный звук включен. Текущая громкость: {current_percent}%."

            if norm_action in ("set", "установить"):
                clamped = max(0, min(100, int(level)))
                volume.SetMasterVolumeLevelScalar(clamped / 100.0, None)
                if clamped > 0 and is_muted:
                    volume.SetMute(0, None)
                return f"Успешно: системная громкость установлена на {clamped}%."

            if norm_action in ("up", "increase", "громче", "прибавить"):
                step = int(level) if 0 < int(level) <= 100 and int(level) != 50 else 10
                new_percent = max(0, min(100, current_percent + step))
                volume.SetMasterVolumeLevelScalar(new_percent / 100.0, None)
                if is_muted and new_percent > 0:
                    volume.SetMute(0, None)
                return f"Успешно: громкость увеличена с {current_percent}% до {new_percent}%."

            if norm_action in ("down", "decrease", "тише", "убавить"):
                step = int(level) if 0 < int(level) <= 100 and int(level) != 50 else 10
                new_percent = max(0, min(100, current_percent - step))
                volume.SetMasterVolumeLevelScalar(new_percent / 100.0, None)
                return f"Успешно: громкость уменьшена с {current_percent}% до {new_percent}%."

            return (
                f"Ошибка: неизвестное действие '{action}'. "
                "Допустимые значения: 'set', 'up', 'down', 'mute', 'unmute', 'status'."
            )

        return _with_volume(_volume_op)
    except Exception as exc:
        return f"Ошибка управления системной громкостью: {exc}"


def manage_system_power(action: str, delay_seconds: int = 10) -> str:
    try:
        norm_action = (action or "").strip().lower()
        effective_delay = min(max(10, int(delay_seconds or 0)), 3600)

        if config.DEMO_MODE and norm_action in _DEMO_BLOCKED_POWER_ACTIONS:
            logger.warning("Блокировка команды питания в DEMO_MODE: action='%s'", action)
            return (
                "Отказано: в демонстрационном режиме (DEMO_MODE) "
                "команды выключения, перезагрузки и спящего режима ПК заблокированы."
            )

        if norm_action in ("lock", "заблокировать", "блокировка"):
            ctypes.windll.user32.LockWorkStation()
            return "Успешно: рабочая станция Windows заблокирована."

        if norm_action in ("sleep", "спящий режим", "сон"):
            rundll_exe = os.path.join(_SYS32_DIR, "rundll32.exe")
            subprocess.Popen(
                [rundll_exe, "powrprof.dll,SetSuspendState", "0,1,0"],
                shell=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW_FLAGS,
            )
            return "Успешно: компьютер переводится в спящий режим."

        shutdown_exe = os.path.join(_SYS32_DIR, "shutdown.exe")

        if norm_action in ("shutdown", "poweroff", "выключить", "выключение"):
            subprocess.run(
                [shutdown_exe, "/s", "/t", str(effective_delay)],
                check=False,
                timeout=SUBPROCESS_TIMEOUT_SEC,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW_FLAGS,
            )
            return (
                f"Успешно: выключение ПК запланировано через {effective_delay} сек. "
                "(Для отмены скажите 'отмени выключение')."
            )

        if norm_action in ("restart", "reboot", "перезагрузить", "перезагрузка"):
            subprocess.run(
                [shutdown_exe, "/r", "/t", str(effective_delay)],
                check=False,
                timeout=SUBPROCESS_TIMEOUT_SEC,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=_NO_WINDOW_FLAGS,
            )
            return (
                f"Успешно: перезагрузка ПК запланирована через {effective_delay} сек. "
                "(Для отмены скажите 'отмени выключение')."
            )

        if norm_action in ("cancel", "abort", "отмена", "отменить"):
            result = subprocess.run(
                [shutdown_exe, "/a"],
                capture_output=True,
                text=True,
                encoding="cp866",
                errors="replace",
                timeout=SUBPROCESS_TIMEOUT_SEC,
                check=False,
                creationflags=_NO_WINDOW_FLAGS,
            )
            if result.returncode == 0:
                return "Успешно: запланированное выключение или перезагрузка ПК отменены."
            return "Информация: активного таймера выключения или перезагрузки не обнаружено."

        return (
            f"Ошибка: неизвестное действие питания '{action}'. "
            "Допустимые значения: 'lock', 'sleep', 'shutdown', 'restart', 'cancel'."
        )
    except Exception as exc:
        return f"Ошибка управления питанием ПК: {exc}"


def _encode_url(url: str) -> str:
    """Нормализует URL: домен через IDNA, путь через quote, параметры запроса через quote_plus."""
    parts = urllib.parse.urlsplit(url.strip())
    netloc = parts.netloc
    if netloc and not netloc.isascii():
        host, sep, port = netloc.partition(":")
        netloc = host.encode("idna").decode("ascii") + (sep + port if sep else "")
    path = urllib.parse.quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        parsed_q = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if parsed_q:
            query = "&".join(
                f"{urllib.parse.quote_plus(k)}={urllib.parse.quote_plus(v)}" for k, v in parsed_q
            )
        else:
            query = urllib.parse.quote_plus(parts.query, safe="=&%+/:,;@!$'()*?-._~")
    else:
        query = ""
    fragment = urllib.parse.quote(parts.fragment, safe="%/:@!$&'()*+,;=-._~?")
    return urllib.parse.urlunsplit((parts.scheme, netloc, path, query, fragment))


def _browser_open_worker(safe_url: str) -> bool:
    co_initialized = False
    try:
        try:
            # COINIT_APARTMENTTHREADED = 0x2 для надёжной работы webbrowser.open() из фоновых потоков Windows
            co_initialized = ctypes.windll.ole32.CoInitializeEx(None, 0x2) in (0, 1)
        except Exception:
            co_initialized = False

        if webbrowser.open(safe_url, new=2):
            return True

        try:
            os.startfile(safe_url)
            return True
        except OSError:
            pass

        rundll_exe = os.path.join(_SYS32_DIR, "rundll32.exe")
        subprocess.Popen(
            [rundll_exe, "url.dll,FileProtocolHandler", safe_url],
            shell=False,
            close_fds=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_NO_WINDOW_FLAGS,
        )
        return True
    except Exception:
        logger.exception("Сбой открытия URL в браузере: %s", safe_url)
        return False
    finally:
        if co_initialized:
            try:
                ctypes.windll.ole32.CoUninitialize()
            except Exception:
                pass


def open_url_in_browser(url: str, wait_sec: float = 3.0) -> bool:
    """Гарантированно и неблокирующе открывает URL в браузере по умолчанию через webbrowser.open()."""
    safe_url = _encode_url(url)
    if not safe_url.lower().startswith(("http://", "https://")):
        logger.warning("Отклонён URL с недопустимым протоколом: %s", safe_url)
        return False

    result: list[bool] = []
    thread = threading.Thread(
        target=lambda: result.append(_browser_open_worker(safe_url)),
        name="jarvis-open-url",
        daemon=True,
    )
    thread.start()
    thread.join(timeout=max(0.1, wait_sec))
    if thread.is_alive():
        logger.info("Открытие URL продолжается в фоне: %s", safe_url)
        return True
    ok = bool(result and result[0])
    logger.info("Открытие URL в браузере (%s): %s", "OK" if ok else "FAIL", safe_url)
    return ok


def search_or_open_web(query_or_url: str, mode: str = "search") -> str:
    try:
        raw_input = (query_or_url or "").strip()
        if not raw_input:
            return "Ошибка: пустой поисковый запрос или URL."

        norm_mode = (mode or "search").strip().lower()
        lower_input = raw_input.lower()

        if lower_input in QUICK_SITES_MAP and norm_mode in ("url", "site", "search"):
            target_url = QUICK_SITES_MAP[lower_input]
            if not open_url_in_browser(target_url):
                return f"Ошибка: не удалось открыть сайт {target_url} в браузере."
            return f"Успешно: открыт сайт {target_url} в браузере."

        if norm_mode in ("youtube", "ютуб", "yt"):
            encoded_query = urllib.parse.quote_plus(raw_input)
            target_url = f"https://www.youtube.com/results?search_query={encoded_query}"
            if not open_url_in_browser(target_url):
                return f"Ошибка: не удалось открыть поиск YouTube по запросу '{raw_input}'."
            return f"Успешно: открыт поиск YouTube по запросу '{raw_input}'."

        is_direct_url = (
            norm_mode in ("url", "site", "link")
            or lower_input.startswith(("http://", "https://"))
            or (" " not in lower_input and "." in lower_input and len(lower_input) > 3)
        )

        if is_direct_url:
            if "://" in lower_input and not lower_input.startswith(("http://", "https://")):
                return "Отказано: разрешены только веб-ссылки с протоколами http:// или https://."

            target_url = (
                raw_input
                if lower_input.startswith(("http://", "https://"))
                else f"https://{raw_input}"
            )
            if not open_url_in_browser(target_url):
                return f"Ошибка: не удалось открыть ссылку {target_url} в браузере."
            return f"Успешно: открыта ссылка {target_url} в браузере."

        encoded_query = urllib.parse.quote_plus(raw_input)
        target_url = f"https://www.google.com/search?q={encoded_query}"
        if not open_url_in_browser(target_url):
            return f"Ошибка: не удалось открыть поиск Google по запросу '{raw_input}'."
        return f"Успешно: открыт поиск Google по запросу '{raw_input}'."
    except Exception as exc:
        return f"Ошибка при открытии браузера для '{query_or_url}': {exc}"


# ------------------------------- Погода (Open-Meteo, без API-ключа) -------------------------------

WMO_WEATHER_CODES_RU: dict[int, str] = {
    0: "ясно",
    1: "преимущественно ясно",
    2: "переменная облачность",
    3: "пасмурно",
    45: "туман",
    48: "туман с изморозью",
    51: "слабая морось",
    53: "умеренная морось",
    55: "сильная морось",
    56: "слабая ледяная морось",
    57: "сильная ледяная морось",
    61: "небольшой дождь",
    63: "умеренный дождь",
    65: "сильный дождь",
    66: "слабый ледяной дождь",
    67: "сильный ледяной дождь",
    71: "небольшой снег",
    73: "умеренный снег",
    75: "сильный снегопад",
    77: "снежная крупа",
    80: "небольшой ливень",
    81: "умеренный ливень",
    82: "сильный ливень",
    85: "небольшой снегопад",
    86: "сильный снегопад",
    95: "гроза",
    96: "гроза с небольшим градом",
    99: "гроза с сильным градом",
}


def _is_default_weather_city(city: str) -> bool:
    norm = re.sub(r"[\s\-]+", "", (city or "").lower())
    return not norm or norm in {
        "чадырлунга",
        "чадырлунге",
        "четвердунга",
        "четвердунге",
        "чедрелунге",
        "ceadirlunga",
        "ceadîrlunga",
        "chadyrlunga",
    }


def _geocode_city(city: str) -> dict[str, Any] | None:
    resp = httpx.get(
        config.OPEN_METEO_GEOCODING_URL,
        params={"name": city, "count": 1, "language": "ru", "format": "json"},
        timeout=config.WEATHER_HTTP_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    results = resp.json().get("results") or []
    return results[0] if results else None


def fetch_weather_data(city: str = "Чадыр-Лунга") -> dict[str, Any]:
    """Получает текущую погоду через Open-Meteo API. Город по умолчанию — Чадыр-Лунга (46.055, 28.830)."""
    clean_city = " ".join((city or "").split())
    if _is_default_weather_city(clean_city):
        city_name = config.WEATHER_DEFAULT_CITY
        country = config.WEATHER_DEFAULT_COUNTRY
        lat, lon = config.WEATHER_DEFAULT_LAT, config.WEATHER_DEFAULT_LON
    else:
        place = _geocode_city(clean_city)
        if place is None:
            raise ValueError(f"город '{clean_city}' не найден геокодером Open-Meteo")
        city_name = str(place.get("name") or clean_city)
        country = str(place.get("country") or "")
        lat, lon = float(place["latitude"]), float(place["longitude"])

    resp = httpx.get(
        config.OPEN_METEO_FORECAST_URL,
        params={
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,apparent_temperature,wind_speed_10m,weather_code",
            "wind_speed_unit": "ms",
            "timezone": "auto",
        },
        timeout=config.WEATHER_HTTP_TIMEOUT_SEC,
    )
    resp.raise_for_status()
    current = resp.json().get("current") or {}
    if "temperature_2m" not in current:
        raise ValueError("Open-Meteo вернул ответ без блока current")

    code = int(current.get("weather_code", -1))
    return {
        "city": city_name,
        "country": country,
        "latitude": lat,
        "longitude": lon,
        "time": current.get("time"),
        "temperature_c": round(float(current["temperature_2m"])),
        "apparent_temperature_c": round(float(current["apparent_temperature"])),
        "wind_speed_ms": round(float(current["wind_speed_10m"]), 1),
        "weather_code": code,
        "weather_description": WMO_WEATHER_CODES_RU.get(code, "без существенных осадков"),
    }


def open_weather_page(city: str) -> bool:
    encoded = urllib.parse.quote_plus(f"погода {city}")
    return open_url_in_browser(f"https://www.google.com/search?q={encoded}")


def get_weather(city: str = "Чадыр-Лунга") -> str:
    """Получает реальную погоду через Open-Meteo и открывает вкладку прогноза в браузере."""
    try:
        data = fetch_weather_data(city)
    except Exception as exc:
        logger.warning("Ошибка получения погоды для '%s': %s", city, exc)
        return f"Ошибка получения погоды для '{city}': {exc}"

    browser_opened = open_weather_page(data["city"])
    location = f"{data['city']} ({data['country']})" if data.get("country") else data["city"]
    browser_note = "Вкладка с прогнозом открыта в браузере." if browser_opened else "Не удалось открыть вкладку браузера."
    return (
        f"Актуальная погода (Open-Meteo) — {location}: "
        f"{data['weather_description']} (код {data['weather_code']}), "
        f"температура {data['temperature_c']} °C, "
        f"ощущается как {data['apparent_temperature_c']} °C, "
        f"скорость ветра {data['wind_speed_ms']} м/с. "
        f"{browser_note}"
    )


def set_timer(seconds: int, label: str = "Таймер Джарвиса") -> str:
    try:
        timer = timers.manager.add_timer(int(seconds), label)
    except (TypeError, ValueError) as exc:
        return f"Ошибка: {exc}."
    duration = timers.format_duration(timer.due_at - time.time())
    return f"Успешно: таймер №{timer.id} '{timer.label}' запущен на {duration.rstrip('.')}."


def set_reminder(time: str, label: str = "", date: str = "") -> str:
    try:
        when = timers.parse_reminder_time(time, date)
        timer = timers.manager.add_reminder(when, label)
    except (TypeError, ValueError) as exc:
        return f"Ошибка: {exc}."
    return f"Успешно: напоминание №{timer.id} '{timer.label}' — {timers.describe_due(timer)}."


def manage_timers(action: str = "list", target: str = "") -> str:
    action_norm = (action or "list").strip().lower()
    if action_norm in ("list", "show", "список", "показать"):
        active = timers.manager.active()
        if not active:
            return "Активных таймеров и напоминаний нет."
        lines = [
            f"№{t.id} {'напоминание' if t.kind == timers.KIND_REMINDER else 'таймер'} "
            f"'{t.label}' — {timers.describe_due(t)}"
            for t in active
        ]
        return f"Активно: {len(active)}. " + "; ".join(lines) + "."
    if action_norm in ("cancel", "delete", "remove", "отмена", "отменить", "удалить"):
        if not (target or "").strip():
            return "Ошибка: укажите номер или название таймера, который нужно отменить (target)."
        cancelled = timers.manager.cancel(target)
        if not cancelled:
            return f"Таймер «{target}» не найден. Посмотрите список: action='list'."
        names = ", ".join(f"№{t.id} '{t.label}'" for t in cancelled)
        return f"Отменено: {names}."
    if action_norm in ("cancel_all", "clear", "все", "отменить все"):
        count = timers.manager.cancel_all()
        return f"Отменено таймеров и напоминаний: {count}." if count else "Активных таймеров и так нет."
    return f"Ошибка: неизвестное действие '{action}'. Доступно: list, cancel, cancel_all."


def get_system_status() -> str:
    try:
        now = datetime.datetime.now()
        weekdays_ru = (
            "понедельник",
            "вторник",
            "среда",
            "четверг",
            "пятница",
            "суббота",
            "воскресенье",
        )
        weekday_str = weekdays_ru[now.weekday()]
        time_str = now.strftime("%H:%M:%S")
        date_str = now.strftime("%d.%m.%Y")

        cpu_percent = psutil.cpu_percent(interval=0.2)
        cpu_cores = psutil.cpu_count(logical=True)

        mem = psutil.virtual_memory()
        ram_used_gb = mem.used / (1024 ** 3)
        ram_total_gb = mem.total / (1024 ** 3)

        system_drive = os.getenv("SystemDrive", "C:") + "\\"
        disk = psutil.disk_usage(system_drive)
        disk_free_gb = disk.free / (1024 ** 3)
        disk_total_gb = disk.total / (1024 ** 3)

        battery = psutil.sensors_battery()
        if battery is not None:
            charging_str = "заряжается от сети" if battery.power_plugged else "работа от батареи"
            battery_info = f"{round(battery.percent)}% ({charging_str})"
        else:
            battery_info = "стационарное питание от сети (батарея отсутствует)"

        boot_dt = datetime.datetime.fromtimestamp(psutil.boot_time())
        uptime_delta = now - boot_dt
        uptime_hours = int(uptime_delta.total_seconds() // 3600)
        uptime_minutes = int((uptime_delta.total_seconds() % 3600) // 60)

        return (
            f"Дата и время: {date_str} ({weekday_str}), {time_str}. "
            f"Процессор (CPU): загрузка {cpu_percent}% (логических ядер: {cpu_cores}). "
            f"Оперативная память (RAM): {ram_used_gb:.1f} ГБ из {ram_total_gb:.1f} ГБ ({mem.percent}%). "
            f"Системный диск ({system_drive}): свободно {disk_free_gb:.1f} ГБ из {disk_total_gb:.1f} ГБ "
            f"(занято {disk.percent}%). "
            f"Питание: {battery_info}. "
            f"Время работы системы без перезагрузки: {uptime_hours} ч. {uptime_minutes} мин."
        )
    except Exception as exc:
        return f"Ошибка при получении статуса системы: {exc}"


def load_memory_safe(filepath: Path | None = None) -> dict[str, Any]:
    target_path = filepath if filepath is not None else config.get_memory_file_path()
    default_data: dict[str, Any] = {
        "name": config.get_default_user_name(),
        "status": "active",
        "history": [],
        "summary": "",
        "facts": [],
    }
    with MEMORY_LOCK:
        if target_path.exists():
            try:
                with open(target_path, "r", encoding="utf-8") as file:
                    data = json.load(file)
            except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
                logger.warning("Не удалось прочитать файл памяти '%s': %s", target_path, exc)
                data = {}
        else:
            data = {}

        if not isinstance(data, dict):
            data = {}
        for key, value in default_data.items():
            if not isinstance(data.get(key), type(value)):
                data[key] = list(value) if isinstance(value, list) else value
        data["facts"] = [str(f) for f in data["facts"] if isinstance(f, (str, int, float))]
        data["history"] = [m for m in data["history"] if isinstance(m, dict)]
        return data


def save_memory_safe(data: dict[str, Any], filepath: Path | None = None) -> bool:
    target_path = filepath if filepath is not None else config.get_memory_file_path()
    with MEMORY_LOCK:
        tmp_path = target_path.with_suffix(".json.tmp")
        try:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as out_file:
                json.dump(data, out_file, ensure_ascii=False, indent=4)
            for attempt in range(3):
                try:
                    os.replace(tmp_path, target_path)
                    return True
                except PermissionError as exc:
                    if attempt == 2:
                        logger.warning("Файл памяти '%s' заблокирован для записи: %s", target_path, exc)
                    time.sleep(0.08 * (attempt + 1))
        except OSError as exc:
            logger.warning("Ошибка сохранения файла памяти '%s': %s", target_path, exc)
        return False


def manage_jarvis_memory(action: str, fact: str = "") -> str:
    try:
        norm_action = (action or "").strip().lower()
        clean_fact = " ".join((fact or "").split())[:MAX_FACT_LEN]
        mem_path = config.get_memory_file_path()

        with MEMORY_LOCK:
            data = load_memory_safe(mem_path)
            facts_list: list[str] = data.get("facts", [])
            if not isinstance(facts_list, list):
                facts_list = []
                data["facts"] = facts_list

            if norm_action in ("list", "read", "show", "список", "показать"):
                if not facts_list:
                    return "Долговременная память фактов пока пуста."
                formatted = "; ".join(f"{idx + 1}) {item}" for idx, item in enumerate(facts_list))
                return f"Сохраненные факты о пользователе ({len(facts_list)}): {formatted}"

            if norm_action in ("remember", "add", "save", "запомнить", "сохранить"):
                if not clean_fact:
                    return "Ошибка: не указан текст факта для сохранения."
                if clean_fact in facts_list:
                    return f"Факт уже есть в памяти: '{clean_fact}'."
                facts_list.append(clean_fact)
                if len(facts_list) > MAX_FACTS:
                    facts_list.pop(0)
                if not save_memory_safe(data, mem_path):
                    return "Ошибка: не удалось записать файл памяти (файл занят)."
                return f"Успешно: факт сохранен в долговременную память — '{clean_fact}'."

            if norm_action in ("forget", "delete", "remove", "clear", "забыть", "удалить"):
                if not clean_fact:
                    return (
                        "Ошибка: укажите ключевое слово факта для удаления "
                        "(или передайте fact='all' для полной очистки с подтверждением)."
                    )

                if clean_fact.lower() in ("all", "все", "всё"):
                    count = len(facts_list)
                    data["facts"] = []
                    save_memory_safe(data, mem_path)
                    return f"Успешно: все сохраненные факты ({count} шт.) удалены из памяти."

                remaining = [f for f in facts_list if clean_fact.lower() not in f.lower()]
                removed_count = len(facts_list) - len(remaining)
                if removed_count == 0:
                    return f"Факт, содержащий '{clean_fact}', не найден в памяти."
                data["facts"] = remaining
                save_memory_safe(data, mem_path)
                return f"Успешно: удалено фактов из памяти: {removed_count}."

            return (
                f"Ошибка: неизвестное действие '{action}'. "
                "Допустимые значения: 'remember', 'list', 'forget'."
            )
    except Exception as exc:
        return f"Ошибка при работе с памятью Джарвиса: {exc}"


def install_steam_game(game_name: str) -> str:
    """Ищет игру в каталоге Steam и открывает окно её установки через steam://install/<appid>."""
    clean_name = (game_name or "").strip()
    if not clean_name:
        return "Ошибка: не указано название игры (game_name)."

    query = clean_name.lower()
    index = _get_app_index()
    steam_installed = {
        k: v for k, v in index.items() if str(v).lower().startswith("steam://rungameid/")
    }
    if steam_installed:
        installed_match = _search_app_index(query, steam_installed)
        if installed_match is not None:
            installed_name, _ = installed_match
            if query == installed_name or query in installed_name or difflib.SequenceMatcher(None, query, installed_name).ratio() >= 0.75:
                return f"Игра '{installed_name}' уже установлена на этом компьютере."

    encoded_name = urllib.parse.quote(clean_name)
    url = f"https://store.steampowered.com/api/storesearch/?term={encoded_name}&l=english&cc=US"

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "JarvisAssistant/1.0"})
        with urllib.request.urlopen(req, timeout=6.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return f"Ошибка при поиске игры '{clean_name}' в Steam Store: {exc}"

    items = [
        item for item in payload.get("items", [])
        if isinstance(item, dict) and item.get("name") and str(item.get("id", "")).isdigit()
    ]
    if not items:
        return f"Игра '{clean_name}' не найдена в магазине Steam."

    chosen: dict[str, Any] | None = None
    for item in items:
        if str(item["name"]).strip().lower() == query:
            chosen = item
            break

    if chosen is None:
        names_map = {str(item["name"]).strip().lower(): item for item in items}
        fuzzy = difflib.get_close_matches(query, list(names_map.keys()), n=1, cutoff=0.6)
        if fuzzy:
            chosen = names_map[fuzzy[0]]

    if chosen is None:
        chosen = items[0]

    found_title = str(chosen["name"]).strip()
    appid = str(chosen["id"]).strip()

    try:
        os.startfile(f"steam://install/{appid}")
    except OSError as exc:
        return f"Ошибка при открытии установки '{found_title}' (appid {appid}) в Steam: {exc}"

    return f"Успешно: открыто окно установки игры '{found_title}' (AppID: {appid}) в клиенте Steam."


TOOLS_MAP: dict[str, Callable[..., str]] = {
    "manage_application": manage_application,
    "install_steam_game": install_steam_game,
    "control_system_volume": control_system_volume,
    "manage_system_power": manage_system_power,
    "search_or_open_web": search_or_open_web,
    "get_weather": get_weather,
    "set_timer": set_timer,
    "set_reminder": set_reminder,
    "manage_timers": manage_timers,
    "get_system_status": get_system_status,
    "manage_jarvis_memory": manage_jarvis_memory,
    "look_at_screen_or_camera": look,
    "manage_notes": manage_notes,
    "manage_clipboard": manage_clipboard,
    "control_screen_brightness": control_screen_brightness,
    "find_files": find_files,
    "open_file": open_file,
}
