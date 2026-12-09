"""Тесты текстовой части голосового режима: без микрофона, колонок и сети."""

import numpy as np
import pytest

import config
import voice
import voice_engine
from brain import normalize_stt_text
from speech_phrases import (
    JARVIS_JOKES,
    TTS_TECH_ERROR_PHRASE,
    filter_reply_for_tts,
    normalize_phrase,
    quick_replies_for,
    strip_leading_greeting,
)


# --- Готовые фразы ---------------------------------------------------------

def test_error_replies_are_never_read_aloud():
    assert filter_reply_for_tts("❌ Traceback ...") == TTS_TECH_ERROR_PHRASE
    assert filter_reply_for_tts("  ⚠️ ключ не найден") == TTS_TECH_ERROR_PHRASE
    assert filter_reply_for_tts("Готово, сэр.") == "Готово, сэр."


def test_strip_leading_greeting():
    assert strip_leading_greeting("Привет, сэр, какая погода?") == "какая погода"
    assert strip_leading_greeting("Ты тут?") == ""
    assert strip_leading_greeting("открой браузер") == "открой браузер"
    assert strip_leading_greeting("Эй, говори быстрее") == "говори быстрее"
    assert strip_leading_greeting("Ну, тише") == "тише"
    # Приветствие убирается только целым словом
    assert strip_leading_greeting("Нужно купить хлеб") == "Нужно купить хлеб"
    assert strip_leading_greeting("Хайп растёт") == "Хайп растёт"


def test_quick_replies():
    assert quick_replies_for(normalize_phrase("Расскажи шутку!")) == JARVIS_JOKES
    assert quick_replies_for(normalize_phrase("как дела")) is not None
    assert quick_replies_for(normalize_phrase("какая погода")) is None


# --- Распознавание речи ----------------------------------------------------

def test_wake_word_with_misrecognitions():
    assert voice.extract_wake_command("Жарвис, какая погода?") == (True, "какая погода")
    assert voice.extract_wake_command("Скажи, Джарвис, который час") == (True, "Скажи который час")
    assert voice.extract_wake_command("Джарвис, Джарвис, пока!") == (True, "пока")
    assert voice.extract_wake_command("мама, где чай?") == (False, "мама, где чай")


@pytest.mark.parametrize("heard", ["Эй, Джорвис, сколько времени?", "Джавис.", "Чарвис, открой браузер", "Javis, привет"])
def test_wake_word_more_misrecognitions(heard):
    assert voice.extract_wake_command(heard)[0]


def test_prompt_echo_is_dropped_but_plain_wake_word_is_kept():
    assert voice.is_hallucination("Джарвис, Чадыр-Лунга.")
    assert voice.is_hallucination("Гагаузия, Молдова")
    assert not voice.is_hallucination("Джарвис.")
    assert not voice.is_hallucination("Джарвис, какая погода в Чадыр-Лунге?")


def test_hallucination_filter_keeps_real_commands():
    assert voice.is_hallucination("Субтитры сделал DimaTorzok")
    assert voice.is_hallucination("Продолжение следует...")
    assert voice.is_hallucination(config.STT_PROMPT)
    assert not voice.is_hallucination("Джарвис, включи субтитры")
    assert not voice.is_hallucination("Всего доброго, Джарвис")


def test_toponym_fixes():
    assert "Чадыр-Лунга" in normalize_stt_text("какая погода в четвердунге")
    assert "Чадыр-Лунга" in normalize_stt_text("погода чатыр лунга")
    assert normalize_stt_text("Чадыр-Лунга") == "Чадыр-Лунга"


# --- Нарезка ответа на предложения -----------------------------------------

def _stream(text: str, chunk: int = 3) -> list[str]:
    out: list[str] = []
    buf = voice_engine.SentenceStreamBuffer(out.append)
    for i in range(0, len(text), chunk):
        buf.push(text[i : i + chunk])
    buf.flush()
    return out


def test_first_sentence_is_emitted_before_stream_ends():
    out: list[str] = []
    buf = voice_engine.SentenceStreamBuffer(out.append)
    buf.push("Конечно. Сейчас посмотрю погоду ")
    assert out == ["Конечно."]  # первую фразу не держим, чтобы Джарвис начал говорить сразу
    buf.flush()


def test_sentences_after_first_are_merged_into_chunks():
    out = _stream("Конечно. Сейчас посмотрю, что там с погодой. Да. Тепло и солнечно весь день.")
    assert out == ["Конечно.", "Сейчас посмотрю, что там с погодой. Да. Тепло и солнечно весь день."]


def test_long_answer_is_split_into_bounded_chunks():
    sentence = "Это довольно длинное предложение для проверки нарезки ответа на куски."
    out = _stream(" ".join([sentence] * 12))
    assert out[0] == sentence
    assert all(len(s) <= voice_engine.MAX_SEGMENT_CHARS for s in out)
    assert all(len(s) >= voice_engine.TARGET_SEGMENT_CHARS for s in out[1:-1])
    assert " ".join(out) == " ".join([sentence] * 12)


def test_abbreviations_do_not_split():
    out = _stream("Есть яблоки, груши и т.д. на любой вкус, сэр. Что-нибудь ещё нужно сегодня?")
    assert len(out) == 2
    assert "так далее" in out[0]


def test_error_stream_is_suppressed():
    assert _stream("❌ Ошибка API: 500. Подробности в консоли.") == []


def test_split_sentences_matches_stream():
    text = "Первое предложение готово. Ок. Второе предложение тоже длинное и полное."
    assert voice_engine.split_sentences(text) == _stream(text, chunk=5)


def test_numbered_list_is_read_without_numbers():
    out = _stream("Вот шаги:\n1. Откройте браузер.\n2. Введите адрес сайта.\n3. Нажмите Enter.")
    spoken = " ".join(out)
    assert "Откройте браузер" in spoken and "Введите адрес" in spoken
    assert "один" not in spoken and "два" not in spoken
    assert all(len(s) > 5 for s in out)  # номер пункта не превращается в отдельную фразу


def test_code_block_is_not_read_aloud():
    text = "Вот пример.\n```python\nprint('привет')\nx = 1\n```\nГотово, сэр. Ещё пример:\n```\nls -la\n```"
    out = _stream(text)
    spoken = " ".join(out)
    assert "print" not in spoken and "ls" not in spoken
    assert spoken.count(voice_engine.CODE_ON_SCREEN_PHRASE) == 1
    assert "Готово, сэр." in spoken


def test_unclosed_code_block_is_dropped():
    out = _stream("Смотрите.\n```\nwhile True:\n    pass")
    assert out == ["Смотрите.", voice_engine.CODE_ON_SCREEN_PHRASE]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Билет стоит $15.", "пятнадцать долларов"),
        ("Это 100 MDL.", "сто лей"),
        ("Цена 3 €.", "три евро"),
        ("Дом №5.", "номер пять"),
        ("Ехать ~20 минут.", "около "),
        ("Открой WhatsApp.", "Ватсап"),
        ("Не пойду, т.к. дождь.", "так как"),
        ("Чай → кофе.", "Чай, кофе"),
        ("Открой google.com.", "Гугл точка ком"),
    ],
)
def test_speech_cleanup(raw, expected):
    assert expected in voice_engine.clean_for_speech(raw)


def test_trim_silence_keeps_short_padding():
    sr = 24_000
    speech = np.full(sr // 2, 0.2, dtype=np.float32)
    padded = np.concatenate([np.zeros(sr // 2), speech, np.zeros(sr // 2)]).astype(np.float32)
    trimmed = voice_engine._trim_silence(padded, sr)
    keep = int(sr * voice_engine.SILENCE_KEEP_SEC)
    assert trimmed.size == speech.size + 2 * keep
    assert voice_engine._trim_silence(np.zeros(1000, dtype=np.float32), sr).size == 0
