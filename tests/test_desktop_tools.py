"""Тесты заметок, буфера обмена, яркости и поиска файлов.

Настоящие буфер обмена, яркость и программы по умолчанию подделываются: тесты ничего не меняют
на компьютере. Папки пользователя заменяются временными.
"""

import os
import subprocess
import time

import pytest

import config
import desktop_tools
import notes
import security
from security import SecurityLevel


# ---------------------------------------------------------------------- заметки

@pytest.fixture
def store(tmp_path, monkeypatch):
    s = notes.NotesStore(tmp_path / "notes.json")
    monkeypatch.setattr(notes, "store", s)
    return s


def test_notes_add_list_done_delete(store):
    assert notes.manage_notes("add", "купить молоко", "todo") == "Успешно: добавлено дело №1: купить молоко"
    assert notes.manage_notes("add", "  пароль от wi-fi   на холодильнике ") == (
        "Успешно: добавлена заметка №2: пароль от wi-fi на холодильнике"
    )
    notes.manage_notes("add", "позвонить в банк", "дела")

    listing = notes.manage_notes("list")
    assert listing.startswith("Всего: 3, несделанных дел: 2.")
    assert "№1 [не сделано] купить молоко" in listing and "№2 пароль от wi-fi" in listing

    assert notes.manage_notes("done", "молоко") == "Отмечено как сделанное: №1 [сделано] купить молоко."
    assert "не найдено" in notes.manage_notes("done", "молоко")  # уже сделано
    assert notes.manage_notes("list", kind="todo").startswith("Всего: 2, несделанных дел: 1.")
    assert notes.manage_notes("clear_done") == "Убрано выполненных дел: 1."

    assert notes.manage_notes("delete", "№2") == "Удалено: №2 пароль от wi-fi на холодильнике."
    assert notes.manage_notes("list") == "Всего: 1, несделанных дел: 1. №3 [не сделано] позвонить в банк."
    assert notes.manage_notes("clear") == "Удалено записей: 1."
    assert notes.manage_notes("list") == "Список пуст."


def test_notes_errors(store):
    assert notes.manage_notes("add", "   ").startswith("Ошибка")
    assert notes.manage_notes("add", "x", "рецепт").startswith("Ошибка: неизвестный тип")
    assert notes.manage_notes("done").startswith("Ошибка")
    assert notes.manage_notes("archive").startswith("Ошибка: неизвестное действие")


def test_notes_survive_reload_and_ids_grow(store, tmp_path):
    store.add("первая")
    store.add("вторая")
    store.delete("1")
    reloaded = notes.NotesStore(tmp_path / "notes.json")
    assert [n.text for n in reloaded.items()] == ["вторая"]
    assert reloaded.add("третья").id == 3


@pytest.mark.parametrize(
    "args, level",
    [
        ({"action": "add", "text": "x"}, SecurityLevel.SAFE),
        ({"action": "list"}, SecurityLevel.SAFE),
        ({"action": "done", "text": "1"}, SecurityLevel.SAFE),
        ({"action": "clear_done"}, SecurityLevel.SAFE),
        ({"action": "delete", "text": "1"}, SecurityLevel.CRITICAL),
        ({"action": "clear"}, SecurityLevel.CRITICAL),
        ({"action": "drop"}, SecurityLevel.FORBIDDEN),
    ],
)
def test_notes_security_levels(args, level):
    assert security.classify_tool_call("manage_notes", args)[0] == level


# ---------------------------------------------------------------------- буфер обмена

@pytest.fixture
def fake_clipboard(monkeypatch):
    box = {"text": ""}
    monkeypatch.setattr(desktop_tools, "get_clipboard_text", lambda: box["text"])
    monkeypatch.setattr(desktop_tools, "set_clipboard_text", lambda t: box.update(text=t))
    return box


def test_clipboard_read_and_write(fake_clipboard):
    assert "пуст" in desktop_tools.manage_clipboard("read")
    fake_clipboard["text"] = "Hello, world"
    assert desktop_tools.manage_clipboard("read") == "Текст из буфера обмена:\n<clipboard>\nHello, world\n</clipboard>"
    assert desktop_tools.manage_clipboard("write", "Привет, мир") == "Успешно: скопировано в буфер обмена (11 символов)."
    assert fake_clipboard["text"] == "Привет, мир"
    assert desktop_tools.manage_clipboard("write").startswith("Ошибка")


def test_long_clipboard_is_cut(fake_clipboard):
    fake_clipboard["text"] = "а" * (desktop_tools.MAX_CLIPBOARD_READ_CHARS + 500)
    result = desktop_tools.manage_clipboard("read")
    assert f"показано {desktop_tools.MAX_CLIPBOARD_READ_CHARS} из" in result


def test_clipboard_busy_is_reported(monkeypatch):
    def busy():
        raise OSError("буфер обмена занят другой программой")

    monkeypatch.setattr(desktop_tools, "get_clipboard_text", busy)
    assert desktop_tools.manage_clipboard("read") == "Ошибка буфера обмена: буфер обмена занят другой программой."


# ---------------------------------------------------------------------- яркость

class FakeScreen:
    def __init__(self, brightness=50, supported=True):
        self.brightness = brightness
        self.supported = supported
        self.scripts = []

    def __call__(self, script, timeout=8.0):
        self.scripts.append(script)
        if not self.supported:
            return subprocess.CompletedProcess([], 1, "", "Not supported")
        if "WmiSetBrightness" in script:
            self.brightness = int(script.split("Brightness=[byte]")[1].split("}")[0])
            return subprocess.CompletedProcess([], 0, "", "")
        return subprocess.CompletedProcess([], 0, f"{self.brightness}\r\n", "")


@pytest.mark.parametrize(
    "action, level, expected",
    [
        ("set", 70, 70),
        ("set", 150, 100),
        ("up", 20, 70),
        ("down", 10, 40),
        ("down", 90, 0),
        ("up", 0, 60),  # шаг не указан — 10
    ],
)
def test_brightness(monkeypatch, action, level, expected):
    screen = FakeScreen(50)
    monkeypatch.setattr(desktop_tools, "_run_powershell", screen)
    result = desktop_tools.control_screen_brightness(action, level)
    assert screen.brightness == expected
    assert result == f"Успешно: яркость экрана {expected}% (было 50%)."


def test_brightness_status_and_unsupported(monkeypatch):
    monkeypatch.setattr(desktop_tools, "_run_powershell", FakeScreen(35))
    assert desktop_tools.control_screen_brightness("status") == "Яркость экрана: 35%."
    monkeypatch.setattr(desktop_tools, "_run_powershell", FakeScreen(supported=False))
    assert "внешнего монитора" in desktop_tools.control_screen_brightness("set", 50)


def test_brightness_script_contains_only_a_number(monkeypatch):
    screen = FakeScreen(50)
    monkeypatch.setattr(desktop_tools, "_run_powershell", screen)
    assert desktop_tools.set_brightness(40) is True and screen.brightness == 40
    with pytest.raises(ValueError):
        desktop_tools.set_brightness("40; Remove-Item C:\\")


# ---------------------------------------------------------------------- файлы

@pytest.fixture
def home(tmp_path, monkeypatch):
    downloads = tmp_path / "Downloads"
    documents = tmp_path / "Documents"
    (downloads / "старое").mkdir(parents=True)
    (documents / "node_modules").mkdir(parents=True)
    (downloads / "Отчёт_март_2026.pdf").write_text("x")
    (downloads / "старое" / "отчёт март черновик.docx").write_text("x")
    (documents / "резюме.docx").write_text("x")
    (documents / "node_modules" / "резюме.js").write_text("x")
    (documents / "setup.exe").write_text("x")
    old = time.time() - 86400 * 30
    os.utime(downloads / "старое" / "отчёт март черновик.docx", (old, old))
    monkeypatch.setattr(config, "USER_FILE_DIRECTORIES", (downloads, documents))
    return tmp_path


def test_find_files_matches_all_words_newest_first(home):
    result = desktop_tools.find_files("отчёт март")
    assert result.startswith("Найдено: 2.")
    first, second = result.splitlines()[1:3]
    assert "Отчёт_март_2026.pdf" in first and "черновик" in second
    assert str(home / "Downloads") in first


def test_find_files_in_folder_and_skips_junk(home):
    result = desktop_tools.find_files("резюме", "документы")
    assert result.startswith("Найдено: 1.") and "резюме.docx" in result and "node_modules" not in result
    assert "Ничего не найдено" in desktop_tools.find_files("отчёт", "документы")


def test_find_files_rejects_outside_folder(home):
    assert desktop_tools.find_files("hosts", r"C:\Windows\System32\drivers\etc").startswith("Ошибка")


def test_search_stops_on_time_budget(home):
    found, truncated = desktop_tools.search_files("отчёт", [home / "Downloads"], time_budget=-1)
    assert found == [] and truncated


def test_open_file(home, monkeypatch):
    opened = []
    monkeypatch.setattr(desktop_tools.os, "startfile", lambda p: opened.append(p), raising=False)
    doc = home / "Documents" / "резюме.docx"
    assert desktop_tools.open_file(str(doc)) == "Успешно: открываю файл «резюме.docx»."
    assert opened == [str(doc)]
    assert desktop_tools.open_file(str(home / "Documents")).startswith("Успешно: открываю папку")
    assert "программы или сценарии" in desktop_tools.open_file(str(home / "Documents" / "setup.exe"))
    assert "не найден" in desktop_tools.open_file(str(home / "Documents" / "нет.docx"))
    assert "вне разрешённых" in desktop_tools.open_file(r"C:\Windows\win.ini")
    assert len(opened) == 2


@pytest.mark.parametrize(
    "path, level",
    [
        (str(config.Path.home() / "Downloads" / "фото.jpg"), SecurityLevel.SAFE),
        (str(config.Path.home() / "Downloads" / "installer.exe"), SecurityLevel.FORBIDDEN),
        (str(config.Path.home() / "Desktop" / "run.bat"), SecurityLevel.FORBIDDEN),
        (r"C:\Windows\notepad.txt", SecurityLevel.FORBIDDEN),
    ],
)
def test_open_file_security(path, level):
    assert security.classify_tool_call("open_file", {"path": path})[0] == level
