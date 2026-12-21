"""Тесты очереди озвучки с поддельными колонками и поддельными голосами (без звука)."""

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

    @property
    def active(self):
        return not (self.aborted or self.closed)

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
    monkeypatch.setattr(voice_engine, "STREAM_IDLE_CLOSE_SEC", 0.3)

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

    monkeypatch.setattr(voice_engine.VoiceEngine, "_synthesize_pcm", fake_synth)

    events = {"start": 0, "end": 0}
    eng = voice_engine.VoiceEngine(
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
    assert engine.test_events == {"start": 1, "end": 1}
    _wait_for(lambda: FakeStream.instances[0].closed, 2)  # устройство освобождается после паузы


def _wait_for(cond, timeout):
    deadline = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < deadline, "не дождались"
        time.sleep(0.02)


def test_device_stays_open_while_answer_is_still_being_written(engine):
    # ИИ прислал первое предложение, оно доиграло, следующее пришло чуть позже
    engine.enqueue_segment("первое предложение")
    assert engine.wait_until_done(timeout=5)
    engine.enqueue_segment("второе предложение")
    assert engine.wait_until_done(timeout=5)
    assert FakeStream.opened == 1, "звуковая карта не переоткрывается посреди ответа"
    assert not FakeStream.instances[0].closed

    _wait_for(lambda: FakeStream.instances[0].closed, 2)
    engine.enqueue_segment("новый ответ")
    assert engine.wait_until_done(timeout=5)
    assert FakeStream.opened == 2


def test_device_is_opened_while_first_sentence_is_synthesized(engine):
    engine.enqueue_segment("первое предложение")
    _wait_for(lambda: FakeStream.opened == 1, 1)
    assert engine.test_state["active"] == 1, "устройство открыто ещё до готовности звука"
    assert engine.wait_until_done(timeout=5)


def test_interrupt_while_device_waits_reopens_it(engine):
    engine.enqueue_segment("первое предложение")
    assert engine.wait_until_done(timeout=5)
    engine.interrupt()
    assert FakeStream.instances[0].aborted

    engine.enqueue_segment("после прерывания")
    assert engine.wait_until_done(timeout=5)
    assert FakeStream.opened == 2
    assert _played_lengths(FakeStream.instances[1]) == [1000 + len("после прерывания")]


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


class FakePiper:
    name = "Piper (fake)"
    voice = "fake"

    def __init__(self):
        self.calls: list[tuple[str, int]] = []

    def synthesize(self, text, rate_pct=0):
        self.calls.append((text, rate_pct))
        return np.full(2400, 0.1, dtype=np.float32)

    def close(self):
        pass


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
def cached_engine(monkeypatch, tmp_path):
    """Движок с настоящим кэшем на диске и поддельным Piper, считающим фразы."""
    FakeStream.opened = 0
    FakeStream.instances = []
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)
    piper = FakePiper()
    eng = voice_engine.VoiceEngine(cache=voice_engine.PhraseCache(tmp_path), piper=piper)
    eng.synth_calls = piper.calls
    yield eng
    eng.stop()


def test_cached_phrase_is_not_synthesized_twice(cached_engine):
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    assert cached_engine.synth_calls == [("Слушаю вас.", 5)]

    cached_engine.set_rate("+15%")  # новая скорость — фраза озвучивается заново
    cached_engine.speak("Слушаю вас.")
    assert cached_engine.wait_until_done(timeout=5)
    assert cached_engine.synth_calls[-1] == ("Слушаю вас.", 15)


def test_long_answers_are_not_cached(cached_engine):
    long_text = "Это длинный ответ ИИ, " * 10
    cached_engine.enqueue_segment(long_text)
    cached_engine.enqueue_segment(long_text)
    assert cached_engine.wait_until_done(timeout=5)
    assert len(cached_engine.synth_calls) == 2


def test_precache_prepares_phrases_in_background(cached_engine):
    cached_engine.precache(["Да, слушаю.", "Рад помочь."])
    deadline = time.monotonic() + 3
    while len(cached_engine.synth_calls) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sorted(t for t, _ in cached_engine.synth_calls) == ["Да, слушаю.", "Рад помочь."]

    cached_engine.speak("Да, слушаю.")
    assert cached_engine.wait_until_done(timeout=5)
    assert len(cached_engine.synth_calls) == 2  # прозвучало из кэша
    assert FakeStream.opened == 1


def test_windows_voice_speaks_until_piper_is_ready_and_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setattr(voice_engine.sd, "OutputStream", FakeStream)
    local = FakeLocalVoice()
    eng = voice_engine.VoiceEngine(cache=voice_engine.PhraseCache(tmp_path), local_voice=local)
    try:
        assert eng.backend_name == "голос Windows (Fake Pavel)"
        eng.precache(["Да, слушаю."])  # без Piper готовить в кэш нечего
        eng.speak("Да, слушаю.")
        assert eng.wait_until_done(timeout=5)
        eng.speak("Да, слушаю.")
        assert eng.wait_until_done(timeout=5)
        assert local.calls == [("Да, слушаю.", 5), ("Да, слушаю.", 5)]
    finally:
        eng.stop()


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
