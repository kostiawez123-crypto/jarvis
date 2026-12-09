"""Тесты текстовой части голосового режима: без микрофона, колонок и сети."""

import numpy as np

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


def test_trim_silence_keeps_short_padding():
    sr = 24_000
    speech = np.full(sr // 2, 0.2, dtype=np.float32)
    padded = np.concatenate([np.zeros(sr // 2), speech, np.zeros(sr // 2)]).astype(np.float32)
    trimmed = voice_engine._trim_silence(padded, sr)
    keep = int(sr * voice_engine.SILENCE_KEEP_SEC)
    assert trimmed.size == speech.size + 2 * keep
    assert voice_engine._trim_silence(np.zeros(1000, dtype=np.float32), sr).size == 0
