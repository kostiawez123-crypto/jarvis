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
