"""Инструменты рабочего стола: буфер обмена, яркость экрана, поиск и открытие файлов.

Только Windows и только стандартная библиотека (ctypes, PowerShell). Поиск и открытие файлов
ограничены папками config.USER_FILE_DIRECTORIES и папкой проекта; программы и скрипты
этими инструментами не запускаются.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import time
from ctypes import wintypes
from datetime import datetime
from pathlib import Path

import config
from logger import get_logger

logger = get_logger(__name__)

MAX_CLIPBOARD_READ_CHARS = 4_000
MAX_CLIPBOARD_WRITE_CHARS = 100_000

# Файлы, которые open_file не открывает: это программы и сценарии, а не документы
EXECUTABLE_EXTENSIONS: frozenset[str] = frozenset({
    ".exe", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse", ".wsf", ".wsh",
    ".msi", ".msp", ".reg", ".lnk", ".url", ".scr", ".pif", ".cpl", ".hta", ".jar", ".dll", ".sys",
    ".inf", ".application", ".appref-ms", ".gadget", ".msc", ".settingcontent-ms",
})

_SKIP_DIR_NAMES: frozenset[str] = frozenset({
    "node_modules", "__pycache__", "appdata", "$recycle.bin", "venv", "site-packages", "system volume information",
})

FOLDER_ALIASES: dict[str, str] = {
    "рабочий стол": "Desktop", "рабочем столе": "Desktop", "desktop": "Desktop",
    "документы": "Documents", "документах": "Documents", "мои документы": "Documents", "documents": "Documents",
    "загрузки": "Downloads", "загрузках": "Downloads", "downloads": "Downloads",
    "изображения": "Pictures", "картинки": "Pictures", "фото": "Pictures", "фотографии": "Pictures",
    "pictures": "Pictures",
    "музыка": "Music", "музыке": "Music", "music": "Music",
    "видео": "Videos", "videos": "Videos",
}

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# ---------------------------------------------------------------------- буфер обмена

_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
_user32.OpenClipboard.argtypes = [wintypes.HWND]
_user32.OpenClipboard.restype = wintypes.BOOL
_user32.CloseClipboard.restype = wintypes.BOOL
_user32.EmptyClipboard.restype = wintypes.BOOL
_user32.IsClipboardFormatAvailable.argtypes = [wintypes.UINT]
_user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
_user32.GetClipboardData.argtypes = [wintypes.UINT]
_user32.GetClipboardData.restype = wintypes.HANDLE
_user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
_user32.SetClipboardData.restype = wintypes.HANDLE
_kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
_kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
_kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalLock.restype = ctypes.c_void_p
_kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalUnlock.restype = wintypes.BOOL
_kernel32.GlobalFree.argtypes = [wintypes.HGLOBAL]
_kernel32.GlobalFree.restype = wintypes.HGLOBAL


def _open_clipboard() -> None:
    # Буфер может быть ненадолго занят другой программой
    for _ in range(10):
        if _user32.OpenClipboard(None):
            return
        time.sleep(0.05)
    raise OSError("буфер обмена занят другой программой")


def get_clipboard_text() -> str:
    _open_clipboard()
    try:
        if not _user32.IsClipboardFormatAvailable(_CF_UNICODETEXT):
            return ""
        handle = _user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        pointer = _kernel32.GlobalLock(handle)
        if not pointer:
            return ""
        try:
            return ctypes.wstring_at(pointer)
        finally:
            _kernel32.GlobalUnlock(handle)
    finally:
        _user32.CloseClipboard()


def set_clipboard_text(text: str) -> None:
    data = (text or "") + "\0"
    size = len(data.encode("utf-16-le"))
    handle = _kernel32.GlobalAlloc(_GMEM_MOVEABLE, size)
    if not handle:
        raise OSError("не удалось выделить память для буфера обмена")
    pointer = _kernel32.GlobalLock(handle)
    if not pointer:
        _kernel32.GlobalFree(handle)
        raise OSError("не удалось заблокировать память буфера обмена")
    ctypes.memmove(pointer, ctypes.create_unicode_buffer(data), size)
    _kernel32.GlobalUnlock(handle)

    _open_clipboard()
    try:
        _user32.EmptyClipboard()
        if not _user32.SetClipboardData(_CF_UNICODETEXT, handle):
            _kernel32.GlobalFree(handle)
            raise OSError("Windows не принял текст в буфер обмена")
        # После успешного SetClipboardData памятью владеет Windows — освобождать нельзя
    finally:
        _user32.CloseClipboard()


def manage_clipboard(action: str = "read", text: str = "") -> str:
    act = (action or "read").strip().lower()
    try:
        if act in ("read", "get", "прочитать", "прочитай"):
            content = get_clipboard_text()
            if not content.strip():
                return "Буфер обмена пуст или в нём не текст (например, картинка)."
            cut = content[:MAX_CLIPBOARD_READ_CHARS]
            more = f" (показано {len(cut)} из {len(content)} символов)" if len(content) > len(cut) else ""
            return f"Текст из буфера обмена{more}:\n<clipboard>\n{cut}\n</clipboard>"
        if act in ("write", "copy", "set", "скопировать", "скопируй"):
            if not text:
                return "Ошибка: нечего копировать (text пуст)."
            set_clipboard_text(text[:MAX_CLIPBOARD_WRITE_CHARS])
            return f"Успешно: скопировано в буфер обмена ({min(len(text), MAX_CLIPBOARD_WRITE_CHARS)} символов)."
    except OSError as exc:
        return f"Ошибка буфера обмена: {exc}."
    return f"Ошибка: неизвестное действие '{action}'. Доступно: read, write."


# ---------------------------------------------------------------------- яркость

_BRIGHTNESS_UNSUPPORTED = (
    "Ошибка: яркость этого экрана нельзя менять из Windows. Это работает на встроенном экране ноутбука; "
    "у внешнего монитора яркость меняется кнопками на нём."
)


def _run_powershell(script: str, timeout: float = 8.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        creationflags=_NO_WINDOW,
    )


def get_brightness() -> int | None:
    """Текущая яркость встроенного экрана в процентах или None, если Windows не умеет её менять."""
    result = _run_powershell(
        "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness -ErrorAction Stop "
        "| Select-Object -First 1).CurrentBrightness"
    )
    value = (result.stdout or "").strip()
    if result.returncode != 0 or not value.isdigit():
        return None
    return int(value)


def set_brightness(level: int) -> bool:
    level = max(0, min(100, int(level)))  # только число: в сценарий не попадает ничего от модели
    result = _run_powershell(
        "$m = Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods -ErrorAction Stop "
        "| Select-Object -First 1; "
        f"Invoke-CimMethod -InputObject $m -MethodName WmiSetBrightness "
        f"-Arguments @{{Timeout=1; Brightness=[byte]{level}}} -ErrorAction Stop | Out-Null"
    )
    return result.returncode == 0


def control_screen_brightness(action: str = "status", level: int = 10) -> str:
    act = (action or "status").strip().lower()
    try:
        current = get_brightness()
        if current is None:
            return _BRIGHTNESS_UNSUPPORTED
        if act in ("status", "get", "статус"):
            return f"Яркость экрана: {current}%."
        step = abs(int(level)) if level is not None else 10
        if act in ("set", "установить"):
            target = int(level)
        elif act in ("up", "brighter", "ярче"):
            target = current + (step or 10)
        elif act in ("down", "darker", "темнее"):
            target = current - (step or 10)
        else:
            return f"Ошибка: неизвестное действие '{action}'. Доступно: set, up, down, status."
        target = max(0, min(100, target))
        if not set_brightness(target):
            return _BRIGHTNESS_UNSUPPORTED
        return f"Успешно: яркость экрана {target}% (было {current}%)."
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as exc:
        return f"Ошибка управления яркостью: {type(exc).__name__}: {exc}."


# ---------------------------------------------------------------------- файлы

def _allowed_roots() -> list[Path]:
    return [p for p in (*config.USER_FILE_DIRECTORIES, config.BASE_DIR) if p.is_dir()]


def _is_inside_allowed(path: Path) -> bool:
    try:
        resolved = path.resolve()
    except OSError:
        return False
    for root in (*config.USER_FILE_DIRECTORIES, config.BASE_DIR):
        try:
            if resolved.is_relative_to(root.resolve()):
                return True
        except (OSError, ValueError):
            continue
    return False


def resolve_search_folders(folder: str = "") -> list[Path]:
    """«загрузки» -> [~/Downloads, OneDrive/…]; путь — как есть; пусто — все разрешённые папки."""
    raw = (folder or "").strip()
    if not raw:
        return [p for p in config.USER_FILE_DIRECTORIES if p.is_dir()]
    alias = FOLDER_ALIASES.get(raw.lower())
    if alias is not None:
        return [p for p in config.USER_FILE_DIRECTORIES if p.name == alias and p.is_dir()]
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = config.BASE_DIR / path
    if not _is_inside_allowed(path):
        raise ValueError(f"папка «{folder}» вне разрешённых папок")
    if not path.is_dir():
        raise ValueError(f"папка «{folder}» не найдена")
    return [path]


def search_files(
    query: str,
    folders: list[Path],
    *,
    max_results: int | None = None,
    time_budget: float | None = None,
) -> tuple[list[Path], bool]:
    """Ищет файлы и папки, в имени которых есть все слова запроса. Возвращает (найденное, обрезан_ли_поиск)."""
    words = [w for w in (query or "").lower().replace("_", " ").split() if w]
    if not words:
        return [], False
    max_results = max_results or config.FILE_SEARCH_MAX_RESULTS
    deadline = time.monotonic() + (time_budget or config.FILE_SEARCH_TIME_BUDGET_SEC)
    found: list[tuple[int, float, Path]] = []
    queue: list[Path] = list(folders)
    seen: set[str] = set()
    truncated = False

    while queue:
        if time.monotonic() > deadline:
            truncated = True
            break
        folder = queue.pop(0)
        key = os.path.normcase(str(folder))
        if key in seen:
            continue
        seen.add(key)
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for entry in entries:
            name = entry.name
            lowered = name.lower()
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            if is_dir and (lowered.startswith(".") or lowered in _SKIP_DIR_NAMES):
                continue
            haystack = lowered.replace("_", " ")
            if all(w in haystack for w in words):
                try:
                    mtime = entry.stat(follow_symlinks=False).st_mtime
                except OSError:
                    mtime = 0.0
                stem = Path(lowered).stem.replace("_", " ")
                exact = 0 if stem == " ".join(words) else 1
                found.append((exact, -mtime, Path(entry.path)))
            if is_dir:
                queue.append(Path(entry.path))

    found.sort(key=lambda item: (item[0], item[1]))
    return [p for _, _, p in found[:max_results]], truncated


def find_files(query: str, folder: str = "") -> str:
    try:
        folders = resolve_search_folders(folder)
    except ValueError as exc:
        return f"Ошибка: {exc}."
    if not folders:
        return "Ошибка: нет доступных папок для поиска."
    results, truncated = search_files(query, folders)
    if not results:
        tail = " (поиск остановлен по времени — уточните папку)" if truncated else ""
        return f"Ничего не найдено по запросу «{query}»{tail}."
    lines = []
    for i, path in enumerate(results, 1):
        try:
            when = datetime.fromtimestamp(path.stat().st_mtime).strftime("%d.%m.%Y")
        except OSError:
            when = "?"
        kind = "папка" if path.is_dir() else "файл"
        lines.append(f"{i}) {kind} «{path.name}», изменён {when}, путь: {path}")
    tail = " Поиск остановлен по времени, могли найтись не все." if truncated else ""
    return f"Найдено: {len(results)}.{tail}\n" + "\n".join(lines)


def open_file(path: str) -> str:
    raw = (path or "").strip().strip('"')
    if not raw:
        return "Ошибка: не указан путь (path)."
    target = Path(raw).expanduser()
    if not target.is_absolute():
        target = config.BASE_DIR / target
    if not _is_inside_allowed(target):
        return "Ошибка: файл вне разрешённых папок."
    if target.suffix.lower() in EXECUTABLE_EXTENSIONS:
        return f"Ошибка: файлы «{target.suffix}» — это программы или сценарии, их я не открываю."
    if not target.exists():
        return f"Ошибка: «{target.name}» не найден. Сначала найдите его через find_files."
    try:
        os.startfile(str(target))  # программа по умолчанию для этого типа файла
    except OSError as exc:
        return f"Ошибка открытия «{target.name}»: {exc}."
    kind = "папку" if target.is_dir() else "файл"
    return f"Успешно: открываю {kind} «{target.name}»."
