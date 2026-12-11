"""Тесты озвучки чисел и единиц (voice_engine) и файла долговременной памяти (tools)."""

import json

import pytest

import config
import tools
from voice_engine import normalize_numbers_and_units


@pytest.mark.parametrize(
    "raw, spoken",
    [
        ("в 18:05", "в восемнадцать часов пять минут"),
        ("15.03.2026", "пятнадцать марта две тысячи двадцать шесть года"),
        ("1%", "один процент"),
        ("23%", "двадцать три процента"),
        ("5%", "пять процентов"),
        ("99,9%", "девяносто девять и девять процента"),
        ("-3°C", "минус три градуса"),
        ("+21°", "плюс двадцать один градус"),
        ("12 м/с", "двенадцать метров в секунду"),
        ("21 мин.", "двадцать одна минута"),
        ("3 ч.", "три часа"),
        ("$15", "пятнадцать долларов"),
        ("16 ГБ", "шестнадцать гигабайт"),
        ("2,5", "два и пять"),
        ("1001", "одна тысяча один"),
        ("-7", "минус семь"),
        ("0", "ноль"),
    ],
)
def test_numbers_and_units_are_spoken_in_russian(raw, spoken):
    assert normalize_numbers_and_units(raw) == spoken


def test_numbers_inside_sentence():
    text = normalize_numbers_and_units("Сейчас 7°, ветер 4 м/с, влажность 80%.")
    assert text == "Сейчас семь градусов, ветер четыре метра в секунду, влажность восемьдесят процентов."


def test_invalid_time_and_date_are_left_alone():
    assert normalize_numbers_and_units("25:99") != "двадцать пять часов"
    assert "года" not in normalize_numbers_and_units("40.13.2026")


def test_missing_memory_file_gives_defaults(tmp_path):
    data = tools.load_memory_safe(tmp_path / "nope.json")
    assert data == {
        "name": config.get_default_user_name(),
        "status": "active",
        "history": [],
        "summary": "",
        "facts": [],
    }


def test_broken_memory_file_gives_defaults(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text("{ это не json", encoding="utf-8")
    assert tools.load_memory_safe(path)["facts"] == []


def test_wrong_types_in_memory_are_repaired(tmp_path):
    path = tmp_path / "memory.json"
    path.write_text(
        json.dumps({"name": 5, "facts": ["чай", 42, {"bad": 1}, None], "history": ["x", {"role": "user"}]}),
        encoding="utf-8",
    )
    data = tools.load_memory_safe(path)
    assert data["name"] == config.get_default_user_name()
    assert data["facts"] == ["чай", "42"]
    assert data["history"] == [{"role": "user"}]


def test_memory_roundtrip_is_unicode_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "sub" / "memory.json"
    data = tools.load_memory_safe(path)
    data["facts"].append("Любит зелёный чай")
    assert tools.save_memory_safe(data, path) is True
    assert "Любит зелёный чай" in path.read_text(encoding="utf-8")
    assert tools.load_memory_safe(path)["facts"] == ["Любит зелёный чай"]
    assert list(path.parent.iterdir()) == [path]
