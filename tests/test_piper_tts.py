"""Тесты голоса Piper: фонемы, частота, скачивание голоса и место Piper в движке озвучки.

Сеть и колонки подделываются. Тест настоящего голоса запускается, только если голос
уже скачан на этот компьютер.
"""

import io
import tarfile
import threading
import time

import httpx
import numpy as np
import pytest

import config
import piper_tts
import voice_engine
from tts_cache import PhraseCache


# --- Фонемы и частота ------------------------------------------------------------

needs_espeak = pytest.mark.skipif(
    not piper_tts.dependencies_available(), reason="не установлены sherpa-onnx и espeakng-loader"
)


@needs_espeak
def test_phonemize_keeps_punctuation_and_splits_sentences():
    sentences = piper_tts.phonemize("Да, слушаю. Открываю «браузер»!")
    assert len(sentences) == 2
    assert sentences[0].endswith(".") and "," in sentences[0]
    assert sentences[1].endswith("!")
    assert not any(ch in "«»" for ch in "".join(sentences))
    assert all(not any("а" <= ch <= "я" for ch in s) for s in sentences), "на выходе фонемы, не кириллица"


@needs_espeak
def test_phonemize_empty_text():
    assert piper_tts.phonemize("") == []
    assert piper_tts.phonemize(" , . ") == []


def test_resample_keeps_pitch_and_duration():
    src, dst = 22_050, 24_000
    t = np.arange(src) / src
    tone = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = piper_tts.resample(tone, src, dst)
    assert out.dtype == np.float32 and out.size == dst
    peak_hz = np.argmax(np.abs(np.fft.rfft(out))) * dst / out.size
    assert abs(peak_hz - 440) < 2
    assert piper_tts.resample(tone, src, src) is tone or np.shares_memory(piper_tts.resample(tone, src, src), tone)


# --- Скачивание голоса -------------------------------------------------------------

VOICE = "ru_RU-test-medium"


def _archive(extra: dict[str, bytes] | None = None) -> bytes:
    files = {
        f"vits-piper-{VOICE}/{VOICE}.onnx": b"\x01" * (piper_tts._MIN_MODEL_BYTES + 10),
        f"vits-piper-{VOICE}/{VOICE}.onnx.json": b"{}",
        f"vits-piper-{VOICE}/tokens.txt": b"_ 0\n",
        f"vits-piper-{VOICE}/MODEL_CARD": b"card",
        f"vits-piper-{VOICE}/espeak-ng-data/ru_dict": b"dict",
    }
    files.update(extra or {})
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_extracts_only_model_and_tokens(tmp_path):
    voices = tmp_path / "voices"
    hits = []
    payload = _archive({"../evil.txt": b"x", f"vits-piper-{VOICE}/../../evil2.txt": b"x"})

    def handler(request):
        hits.append(str(request.url))
        return httpx.Response(200, content=payload)

    target = piper_tts.download_voice(VOICE, voices, client=_client(handler))
    assert hits == [piper_tts.VOICE_URL_TEMPLATE.format(voice=VOICE)]
    assert sorted(p.name for p in target.iterdir()) == ["MODEL_CARD", "model.onnx", "tokens.txt"]
    assert piper_tts.is_installed(VOICE, voices)
    assert [p.name for p in voices.iterdir()] == [VOICE], "временные файлы убраны"
    assert not list(tmp_path.rglob("evil*")), "из архива ничего не пишется за пределы папки голоса"

    piper_tts.download_voice(VOICE, voices, client=_client(handler))
    assert len(hits) == 1, "скачанный голос повторно не качается"


def test_failed_download_leaves_nothing(tmp_path):
    voices = tmp_path / "voices"
    with pytest.raises(httpx.HTTPStatusError):
        piper_tts.download_voice(VOICE, voices, client=_client(lambda r: httpx.Response(404)))
    assert list(voices.iterdir()) == []
    assert not piper_tts.is_installed(VOICE, voices)


def test_bad_voice_name_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        piper_tts.download_voice("../../etc", tmp_path, client=_client(lambda r: httpx.Response(200)))


def test_create_returns_none_when_voice_missing(tmp_path):
    assert piper_tts.PiperSpeech.create(VOICE, 24_000, tmp_path) is None


# --- Piper в движке озвучки --------------------------------------------------------

class FakeStream:
    def __init__(self, samplerate, channels, dtype):
        self.sr = samplerate

    def start(self):
        pass

    def write(self, block):
        time.sleep(len(block) / self.sr / 50)

    def stop(self):
        pass

    def abort(self):
        pass

    def close(self):
        pass


class FakeVoice:
    def __init__(self, name, fail=False):
        self.voice_name = name
        self.name = name
        self.voice = name
        self.fail = fail
        self.texts: list[tuple[str, int]] = []
        self.lock = threading.Lock()

    def synthesize(self, text, rate_pct=0, timeout=15.0):
        with self.lock:
            self.texts.append((text, rate_pct))
        if self.fail:
            raise RuntimeError("модель сломалась")
        return np.full(1200, 0.2, dtype=np.float32)

    def close(self):
        pass


@pytest.fixture
def no_network(monkeypatch):
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)
    calls = {"edge": 0}

    async def edge(*args, **kwargs):
        calls["edge"] += 1
        raise voice_engine.EdgeTTSUnavailable("нет звука за 3 с")

    monkeypatch.setattr(voice_engine.EdgeTTSVoiceEngine, "_fetch_mp3_async", edge)
    return calls


def test_piper_is_the_main_voice_without_internet(no_network, tmp_path):
    piper, windows = FakeVoice("Piper (ru_RU-ruslan-medium)"), FakeVoice("Fake Pavel")
    eng = voice_engine.EdgeTTSVoiceEngine(cache=PhraseCache(tmp_path), local_voice=windows, piper=piper)
    try:
        assert eng.backend_name.startswith("Piper (ru_RU-ruslan-medium)")
        assert "Fake Pavel" in eng.backend_name and "edge-tts" not in eng.backend_name
        eng.speak("Да, слушаю. Открываю браузер.")
        assert eng.wait_until_done(timeout=5)
        eng.speak("Да, слушаю.")
        assert eng.wait_until_done(timeout=5)
        assert [t for t, _ in piper.texts] == ["Да, слушаю.", "Открываю браузер."], "повтор из кэша"
        assert piper.texts[0][1] == 5, "скорость +5% передаётся Piper"
        assert windows.texts == [] and no_network["edge"] == 0, "edge-tts не нужен вовсе"
    finally:
        eng.stop()


def test_broken_piper_falls_back_to_windows(no_network):
    piper, windows = FakeVoice("Piper", fail=True), FakeVoice("Fake Pavel")
    eng = voice_engine.EdgeTTSVoiceEngine(local_voice=windows, piper=piper)
    try:
        eng.speak("Проверка связи.")
        assert eng.wait_until_done(timeout=5)
        assert [t for t, _ in windows.texts] == ["Проверка связи."]
    finally:
        eng.stop()


def test_downloaded_piper_takes_over(no_network):
    windows = FakeVoice("Fake Pavel")
    eng = voice_engine.EdgeTTSVoiceEngine(local_voice=windows)
    try:
        assert eng.backend_name.startswith("edge-tts")
        eng.speak("Пока качается голос.")
        assert eng.wait_until_done(timeout=5)
        assert len(windows.texts) == 1
        piper = FakeVoice("Piper")
        eng.attach_piper(piper)
        assert eng.backend_name.startswith("Piper")
        eng.speak("Теперь говорит Piper.")
        assert eng.wait_until_done(timeout=5)
        assert [t for t, _ in piper.texts] == ["Теперь говорит Piper."]
        assert len(windows.texts) == 1
    finally:
        eng.stop()


# --- Настоящий голос, если он уже скачан ------------------------------------------

@pytest.mark.skipif(
    not (config.TTS_PIPER_VOICE and piper_tts.dependencies_available() and piper_tts.is_installed(config.TTS_PIPER_VOICE)),
    reason="голос Piper не скачан на этот компьютер",
)
def test_real_piper_voice():
    speech = piper_tts.PiperSpeech.create(config.TTS_PIPER_VOICE, 24_000)
    assert speech is not None
    try:
        started = time.monotonic()
        pcm = speech.synthesize("Добрый день, сэр. Сегодня облачно, плюс десять градусов.", 5)
        elapsed = time.monotonic() - started
        duration = pcm.size / 24_000
        assert pcm.dtype == np.float32 and 2.0 < duration < 8.0
        assert 0.05 < float(np.max(np.abs(pcm))) <= 1.5
        assert elapsed < duration, "синтез быстрее, чем звучит фраза"
    finally:
        speech.close()
