"""Римские цифры читаются порядковыми числительными в нужном падеже, а не буквами («ай-ай-ай»)."""

import pytest

import voice_engine
from roman_numerals import ordinal_ru, roman_to_int, romans_to_words


@pytest.mark.parametrize(
    ("roman", "value"),
    [("I", 1), ("III", 3), ("IV", 4), ("IX", 9), ("XIV", 14), ("XIX", 19), ("XL", 40), ("XCIX", 99),
     ("CCCXCIX", 399), ("IIII", None), ("IC", None), ("VX", None), ("", None)],
)
def test_roman_to_int(roman, value):
    assert roman_to_int(roman) == value


@pytest.mark.parametrize(
    ("n", "form", "words"),
    [(1, "m_nom", "первый"), (2, "m_nom", "второй"), (3, "m_nom", "третий"), (3, "f_obl", "третьей"),
     (21, "m_prep", "двадцать первом"), (40, "m_gen", "сорокового"), (33, "pl_nom", "тридцать третьи"),
     (100, "m_nom", "сотый"), (114, "f_nom", "сто четырнадцатая"), (300, "m_gen", "трёхсотого")],
)
def test_ordinal_ru(n, form, words):
    assert ordinal_ru(n, form) == words


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        ("Генрих III.", "Генрих третий."),
        ("Пётр I основал Петербург.", "Пётр первый основал Петербург."),
        ("При Петре I и Екатерине II.", "При Петре первом и Екатерине второй."),
        ("Людовика XIV", "Людовика четырнадцатого"),
        ("Николаем II", "Николаем вторым"),
        ("Михаила I", "Михаила первого"),
        ("Анну I", "Анну первую"),
        ("В XXI веке.", "В двадцать первом веке."),
        ("во II половине XX века", "во второй половине двадцатого века"),
        ("Это было в XIX–XX веках.", "Это было в девятнадцатом — двадцатом веках."),
        ("Начало XX-го века.", "Начало двадцатого века."),
        ("После II мировой войны.", "После второй мировой войны."),
        ("XXXIII Олимпийские игры", "тридцать третьи Олимпийские игры"),
        ("в главе IV", "в главе четвёртой"),
        ("Учебник для X класса.", "Учебник для десятого класса."),
        ("Ответ: III.", "Ответ: третий."),
    ],
)
def test_roman_numerals_in_russian_text(text, spoken):
    assert romans_to_words(text) == spoken


@pytest.mark.parametrize(
    "text",
    ["I love you", "Rocky II is great", "размер XL", "витамин C", "III", "Сериал: I.", "MIX", "CV на почту"],
)
def test_english_and_abbreviations_untouched(text):
    assert romans_to_words(text) == text


def test_speech_cleanup_reads_roman_numerals_and_ranges():
    spoken = voice_engine.clean_for_speech("**Генрих III** правил в XVI веке (1547–1559).")
    assert "Генрих третий" in spoken and "шестнадцатом веке" in spoken
    assert "одна тысяча пятьсот сорок семь — одна тысяча пятьсот пятьдесят девять" in spoken
    assert not any(ch in spoken for ch in "IVX0123456789")
