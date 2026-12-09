"""Тесты звуковых сигналов, кэша фраз и голосовых настроек (без сети и колонок)."""

import json

import numpy as np
import pytest

import voice_cues
from tts_cache import PhraseCache
from voice_settings import RATE_MAX_PCT, VoiceSettings, parse_voice_command

SR = 24_000


# --- Звуковые сигналы ------------------------------------------------------

@pytest.mark.parametrize("name", voice_cues.CUE_NAMES)
def test_cues_are_short_quiet_and_click_free(name):
    pcm = voice_cues.make_cue(name, SR)
    assert pcm.dtype == np.float32
    assert 0 < pcm.size < SR * 0.4  # короче 0,4 с
    assert float(np.max(np.abs(pcm))) <= 0.25  # заметно тише речи
    assert abs(float(pcm[0])) < 0.01 and abs(float(pcm[-1])) < 0.01  # без щелчков на краях


def test_unknown_cue_is_an_error():
    with pytest.raises(ValueError):
        voice_cues.make_cue("fanfare", SR)


# --- Кэш фраз ---------------------------------------------------------------

def test_cache_roundtrip_survives_restart(tmp_path):
    key = PhraseCache.make_key("Да, слушаю.", "ru-RU-DmitryNeural", "+5%", "-2Hz", SR)
    pcm = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    PhraseCache(tmp_path).put(key, pcm)

    loaded = PhraseCache(tmp_path).get(key)  # новый экземпляр — как после перезапуска
    assert loaded is not None
    assert np.allclose(loaded, pcm, atol=1e-4)


def test_cache_key_depends_on_voice_settings():
    base = PhraseCache.make_key("Да, слушаю.", "voice", "+5%", "-2Hz", SR)
    assert base != PhraseCache.make_key("Да, слушаю.", "voice", "+15%", "-2Hz", SR)
    assert base != PhraseCache.make_key("Слушаю вас.", "voice", "+5%", "-2Hz", SR)
    assert base == PhraseCache.make_key("Да, слушаю. ", "voice", "+5%", "-2Hz", SR)


def test_cache_accepts_only_short_phrases(tmp_path):
    cache = PhraseCache(tmp_path, max_chars=20)
    assert cache.accepts("Слушаю вас.")
    assert not cache.accepts("Это слишком длинная фраза для кэша.")
    assert not cache.accepts("   ")


def test_cache_prune_keeps_newest(tmp_path):
    cache = PhraseCache(tmp_path, max_files=3)
    for i in range(5):
        cache.put(f"k{i}", np.full(100, 0.1, dtype=np.float32))
    assert cache.prune() == 2
    assert len(list(tmp_path.glob("*.npy"))) == 3


# --- Голосовые настройки ---------------------------------------------------

def test_settings_default_and_changes(tmp_path):
    settings = VoiceSettings.load(tmp_path / "missing.json", "+5%")
    assert settings.rate == "+5%" and settings.volume_gain == 1.0

    assert settings.apply("faster") == (True, "Хорошо, говорю быстрее.")
    assert settings.rate == "+15%"
    assert settings.apply("quieter")[0]
    assert settings.volume_gain < 1.0

    assert settings.apply("reset")[0]
    assert settings.rate == "+5%" and settings.volume_gain == 1.0
    assert settings.apply("reset")[0] is False  # уже обычный голос


def test_settings_have_limits():
    settings = VoiceSettings(rate_pct=0, default_rate_pct=0)
    for _ in range(20):
        settings.apply("faster")
        settings.apply("louder")
    assert settings.rate_pct == RATE_MAX_PCT
    changed, reply = settings.apply("faster")
    assert not changed and "некуда" in reply
    assert settings.volume_gain < 1.6


def test_settings_persist_and_ignore_broken_file(tmp_path):
    path = tmp_path / "voice_settings.json"
    settings = VoiceSettings.load(path, "+5%")
    settings.apply("slower")
    settings.apply("louder")
    assert settings.save(path)

    again = VoiceSettings.load(path, "+5%")
    assert (again.rate_pct, again.volume_level) == (-5, 1)

    path.write_text("{не json", encoding="utf-8")
    assert VoiceSettings.load(path, "+5%").rate == "+5%"
    path.write_text(json.dumps({"rate_pct": 999, "volume_level": "x"}), encoding="utf-8")
    broken = VoiceSettings.load(path, "+5%")
    assert broken.rate_pct == RATE_MAX_PCT and broken.volume_level == 0


@pytest.mark.parametrize(
    ("phrase", "action"),
    [
        ("говори быстрее", "faster"),
        ("побыстрее", "faster"),
        ("говори медленнее пожалуйста", "slower"),
        ("сделай погромче", "louder"),
        ("тише", "quieter"),
        ("говори потише", "quieter"),
        ("говори нормально", "reset"),
        ("верни обычный голос", "reset"),
        ("расскажи медленнее про погоду", None),
        ("какая погода", None),
    ],
)
def test_voice_commands(phrase, action):
    assert parse_voice_command(phrase) == action


# --- Запасной голос Windows -------------------------------------------------

def test_sapi_rate_mapping():
    from windows_tts import sapi_rate_for

    assert sapi_rate_for(0) == 1
    assert sapi_rate_for(45) > sapi_rate_for(5) > sapi_rate_for(-30)
    assert -10 <= sapi_rate_for(-90) and sapi_rate_for(500) <= 10
