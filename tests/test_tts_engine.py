"""Тесты очереди озвучки с поддельными колонками и поддельным edge-tts (без сети и звука)."""

import threading
import time

import numpy as np
import pytest

import voice_engine


class FakeStream:
    opened = 0
    instances: list["FakeStream"] = []

    def __init__(self, samplerate, channels, dtype):
        FakeStream.opened += 1
        FakeStream.instances.append(self)
        self.samplerate = samplerate
        self.writes: list[np.ndarray] = []
        self.closed = False
        self.aborted = False

    def start(self):
        pass

    def write(self, block):
        if self.aborted:
            raise RuntimeError("stream aborted")
        self.writes.append(np.array(block))
        time.sleep(len(block) / self.samplerate / 20)  # «играем» в 20 раз быстрее реального

    def stop(self):
        self.closed = True

    def abort(self):
        self.aborted = True

    def close(self):
        self.closed = True


@pytest.fixture
def engine(monkeypatch):
    FakeStream.opened = 0
    FakeStream.instances = []
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)

    state = {"active": 0, "max_active": 0}
    lock = threading.Lock()

    def fake_synth(self, text, gen):
        with lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.15)
        with lock:
            state["active"] -= 1
        if self._is_stale(gen):
            return np.zeros(0, dtype=np.float32)
        # Длина «звука» кодирует номер фразы, чтобы проверить порядок воспроизведения
        return np.full(1000 + len(text), 0.1, dtype=np.float32)

    monkeypatch.setattr(voice_engine.EdgeTTSVoiceEngine, "_synthesize_pcm", fake_synth)

    events = {"start": 0, "end": 0}
    eng = voice_engine.EdgeTTSVoiceEngine(
        on_playback_start=lambda: events.__setitem__("start", events["start"] + 1),
        on_playback_end=lambda: events.__setitem__("end", events["end"] + 1),
    )
    eng.test_state = state
    eng.test_events = events
    yield eng
    eng.stop()


def _played_lengths(stream: FakeStream) -> list[int]:
    """Склеивает блоки в фразы по тишине между ними и возвращает длины фраз."""
    lengths, current = [], 0
    for block in stream.writes:
        if np.any(block != 0):
            current += block.size
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def test_sentences_are_synthesized_in_parallel_and_played_in_order(engine):
    texts = ["а" * 10, "б" * 20, "в" * 30, "г" * 40]
    for t in texts:
        engine.enqueue_segment(t)
    assert engine.wait_until_done(timeout=5)

    assert engine.test_state["max_active"] > 1, "синтез должен идти параллельно"
    assert FakeStream.opened == 1, "все фразы одного ответа играются через одно устройство"
    assert _played_lengths(FakeStream.instances[0]) == [1000 + len(t) for t in texts]
    assert FakeStream.instances[0].closed
    assert engine.test_events == {"start": 1, "end": 1}


def test_interrupt_drops_queued_sentences(engine):
    for i in range(5):
        engine.enqueue_segment(f"фраза номер {i}")
    time.sleep(0.05)
    engine.interrupt()
    assert engine.wait_until_done(timeout=3)
    assert not engine.has_pending
    assert engine.test_events["end"] == 1

    # После прерывания движок продолжает работать
    engine.enqueue_segment("новая фраза")
    assert engine.wait_until_done(timeout=3)
    assert engine.test_events == {"start": 2, "end": 2}


def test_cue_plays_in_order_with_speech(engine):
    engine.play_cue("ack")
    engine.enqueue_segment("ответ")
    assert engine.wait_until_done(timeout=5)

    stream = FakeStream.instances[0]
    lengths = _played_lengths(stream)
    assert len(lengths) >= 2  # сигнал «принято» — две ноты, затем речь
    assert lengths[-1] == 1000 + len("ответ"), "речь идёт после сигнала, а не поверх него"
    assert engine.test_events == {"start": 1, "end": 1}


def test_volume_is_applied_at_playback(engine):
    engine.set_volume(0.5)
    engine.enqueue_segment("тихо")
    assert engine.wait_until_done(timeout=5)
    peak = max(float(np.max(np.abs(b))) for b in FakeStream.instances[0].writes)
    assert peak == pytest.approx(0.05, abs=1e-6)


def test_loud_volume_never_clips(engine):
    engine.set_volume(20.0)
    engine.enqueue_segment("громко")
    assert engine.wait_until_done(timeout=5)
    peak = max(float(np.max(np.abs(b))) for b in FakeStream.instances[0].writes)
    assert peak <= 0.98 + 1e-6


@pytest.fixture
def cached_engine(monkeypatch, tmp_path):
    """Движок с настоящим кэшем на диске и поддельным edge-tts, считающим запросы."""
    FakeStream.opened = 0
    FakeStream.instances = []
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)
    calls: list[tuple[str, str]] = []

    async def fake_fetch(self, text, rate, expected_gen=None):
        calls.append((text, rate))
        return b"mp3", True

    monkeypatch.setattr(voice_engine.EdgeTTSVoiceEngine, "_fetch_mp3_async", fake_fetch)
    monkeypatch.setattr(
        voice_engine.EdgeTTSVoiceEngine,
        "_decode_mp3_to_pcm",
        lambda self, data: np.full(2400, 0.1, dtype=np.float32),
    )
    eng = voice_engine.EdgeTTSVoiceEngine(cache=voice_engine.PhraseCache(tmp_path))
    eng.fetch_calls = calls
    yield eng
    eng.stop()


def test_cached_phrase_is_not_downloaded_twice(cached_engine):
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    assert cached_engine.fetch_calls == [("Слушаю вас.", "+5%")]

    cached_engine.set_rate("+15%")  # новая скорость — фраза озвучивается заново
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    assert cached_engine.fetch_calls[-1] == ("Слушаю вас.", "+15%")


def test_long_answers_are_not_cached(cached_engine):
    long_text = "Это длинный ответ ИИ, " * 10
    cached_engine.enqueue_segment(long_text)
    cached_engine.enqueue_segment(long_text)
    assert cached_engine.wait_until_done(timeout=5)
    assert len(cached_engine.fetch_calls) == 2


def test_precache_prepares_phrases_in_background(cached_engine):
    cached_engine.precache(["Да, слушаю.", "Рад помочь."])
    deadline = time.monotonic() + 3
    while len(cached_engine.fetch_calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sorted(t for t, _ in cached_engine.fetch_calls) == ["Да, слушаю.", "Рад помочь."]

    cached_engine.speak("Да, слушаю.")
    assert cached_engine.wait_until_done(timeout=5)
    assert len(cached_engine.fetch_calls) == 2  # прозвучало из кэша
    assert FakeStream.opened == 1


# --- Запасной голос Windows, когда edge-tts не отвечает ----------------------

class FakeLocalVoice:
    voice_name = "Fake Pavel"

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def synthesize(self, text, rate_pct=0, timeout=15.0):
        self.calls.append((text, rate_pct))
        return np.full(1200, 0.3, dtype=np.float32)

    def close(self):
        pass


@pytest.fixture
def fallback_engine(monkeypatch):
    FakeStream.opened = 0
    FakeStream.instances = []
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)
    monkeypatch.setattr(voice_engine, "EDGE_TTS_RETRY_AFTER_SEC", 0.3)
    state = {"edge_ok": False, "fetches": 0}

    async def fake_fetch(self, text, rate, expected_gen=None):
        state["fetches"] += 1
        if not state["edge_ok"]:
            raise voice_engine.EdgeTTSUnavailable("нет звука за 3 с")
        return b"mp3", True

    monkeypatch.setattr(voice_engine.EdgeTTSVoiceEngine, "_fetch_mp3_async", fake_fetch)
    monkeypatch.setattr(
        voice_engine.EdgeTTSVoiceEngine,
        "_decode_mp3_to_pcm",
        lambda self, data: np.full(2400, 0.1, dtype=np.float32),
    )
    local = FakeLocalVoice()
    eng = voice_engine.EdgeTTSVoiceEngine(local_voice=local)
    eng.local = local
    eng.state = state
    yield eng
    eng.stop()


def test_edge_failure_switches_to_windows_voice_without_retrying(fallback_engine):
    fallback_engine.speak("Первая фраза. Вторая фраза ответа, она подлиннее первой.")
    assert fallback_engine.wait_until_done(timeout=5)
    assert len(fallback_engine.local.calls) == 2, "обе фразы прозвучали запасным голосом"
    assert fallback_engine.state["fetches"] <= 2, "после сбоя edge-tts не дёргаем его на каждую фразу"
    assert fallback_engine.local.calls[0][1] == 5, "скорость +5% передаётся запасному голосу"
    assert "Fake Pavel" in fallback_engine.backend_name


def test_edge_comes_back_after_background_check(fallback_engine):
    fallback_engine.speak("Проверка.")
    assert fallback_engine.wait_until_done(timeout=5)
    fallback_engine.state["edge_ok"] = True
    time.sleep(0.35)  # прошло EDGE_TTS_RETRY_AFTER_SEC
    assert fallback_engine._edge_usable() is False  # запускает фоновую проверку, пока говорим локально
    deadline = time.monotonic() + 3
    while not fallback_engine._edge_usable() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert fallback_engine._edge_usable()

    local_before = len(fallback_engine.local.calls)
    fallback_engine.speak("Снова основной голос.")
    assert fallback_engine.wait_until_done(timeout=5)
    assert len(fallback_engine.local.calls) == local_before


def test_rate_pct_parsing():
    assert voice_engine._rate_pct("+15%") == 15
    assert voice_engine._rate_pct("-20%") == -20
    assert voice_engine._rate_pct("") == 0


def test_duck_lowers_voice_smoothly_and_resets_after_answer(engine):
    engine.duck(0.3)
    assert engine.ducked
    engine.enqueue_segment("приглушённо")
    assert engine.wait_until_done(timeout=5)

    voiced = [b for b in FakeStream.instances[0].writes if np.any(b != 0)]
    assert float(voiced[0][0]) == pytest.approx(0.1, abs=1e-6), "приглушение плавное, без щелчка"
    assert float(np.max(np.abs(voiced[-1]))) == pytest.approx(0.03, abs=1e-6)
    assert not engine.ducked, "следующий ответ звучит в полную громкость"


def test_interrupt_resets_duck(engine):
    engine.enqueue_segment("длинная фраза")
    engine.duck(0.3)
    engine.interrupt()
    assert not engine.ducked
