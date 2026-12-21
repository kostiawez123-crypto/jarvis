"""Эхоподавление и шумоподавление микрофона: кадры, такт с колонками, отказ и связь с voice.py."""

import numpy as np
import pytest

import mic_cleanup
import voice
import voice_engine
from mic_cleanup import MicCleaner
from voice import VoiceLoop

CAPTURE, RENDER = 16_000, 24_000


class FakeBackend:
    """Записывает вызовы; «очищенный» кадр — исходный, ослабленный вдвое."""

    def __init__(self):
        self.calls: list[tuple] = []
        self.fail = False

    def capture(self, frame, sample_rate):
        if self.fail:
            raise RuntimeError("apm сломался")
        self.calls.append(("capture", frame.size, sample_rate))
        return (frame // 2).astype(np.int16)

    def render(self, frame, sample_rate):
        self.calls.append(("render", frame.size, sample_rate, bool(np.any(frame))))

    def set_delay_ms(self, delay_ms):
        self.calls.append(("delay", delay_ms))

    def kinds(self):
        return [c[0] for c in self.calls]


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def _cleaner(**kw):
    backend, clock = FakeBackend(), Clock()
    cleaner = MicCleaner(CAPTURE, RENDER, backend=backend, clock=clock, **kw)
    return cleaner, backend, clock


def test_block_is_split_into_10ms_frames_and_keeps_length():
    cleaner, backend, _ = _cleaner()
    block = np.full(480, 0.5, dtype=np.float32)  # 30 мс, как в voice.py
    out = cleaner.process(block)
    assert out.shape == (480,) and out.dtype == np.float32
    assert np.allclose(out, 0.25, atol=1e-3)
    assert [c for c in backend.calls if c[0] == "capture"] == [("capture", 160, CAPTURE)] * 3


def test_odd_block_sizes_converge_to_same_length():
    cleaner, backend, _ = _cleaner()
    sizes = [400, 400, 400, 250, 480]
    for size in sizes:
        assert cleaner.process(np.full(size, 0.5, dtype=np.float32)).size == size
    captured = sum(c[1] for c in backend.calls if c[0] == "capture")
    assert sum(sizes) - captured < 160  # в запасе меньше одного кадра


def test_delay_is_set_before_every_captured_frame():
    cleaner, backend, _ = _cleaner()
    cleaner.set_delay(0.137)
    cleaner.process(np.zeros(320, dtype=np.float32))
    kinds = [k for k in backend.kinds() if k != "render"]
    assert kinds == ["delay", "capture", "delay", "capture"]
    assert ("delay", 137) in backend.calls


def test_playback_is_fed_in_10ms_frames_with_remainder_carried():
    cleaner, backend, _ = _cleaner()
    cleaner.push_playback(np.full(480, 0.1, dtype=np.float32), RENDER)  # 20 мс → 2 кадра
    cleaner.push_playback(np.full(100, 0.1, dtype=np.float32), RENDER)  # меньше кадра — ждёт
    cleaner.push_playback(np.full(140, 0.1, dtype=np.float32), RENDER)  # 100 + 140 = кадр
    renders = [c for c in backend.calls if c[0] == "render"]
    assert renders == [("render", 240, RENDER, True)] * 3


def test_silence_is_fed_to_echo_canceller_while_speakers_are_idle():
    cleaner, backend, clock = _cleaner()
    cleaner.process(np.zeros(480, dtype=np.float32))
    silent = [c for c in backend.calls if c[0] == "render"]
    assert silent == [("render", 240, RENDER, False)] * 3  # по кадру тишины на кадр микрофона

    backend.calls.clear()
    cleaner.push_playback(np.full(480, 0.1, dtype=np.float32), RENDER)
    cleaner.process(np.zeros(480, dtype=np.float32))
    assert not [c for c in backend.calls if c[0] == "render" and not c[3]]  # колонки играют — тишину не подмешиваем

    backend.calls.clear()
    clock.now += 1.0
    cleaner.process(np.zeros(480, dtype=np.float32))
    assert [c for c in backend.calls if c[0] == "render"] == [("render", 240, RENDER, False)] * 3


def test_playback_at_other_rate_is_resampled():
    cleaner, backend, _ = _cleaner()
    cleaner.push_playback(np.full(441, 0.1, dtype=np.float32), 22_050)  # 20 мс при 22 050 Гц
    assert [c for c in backend.calls if c[0] == "render"] == [("render", 240, RENDER, True)] * 2


def test_noise_suppression_only_needs_no_playback():
    cleaner, backend, _ = _cleaner(echo_cancellation=False, noise_suppression=True)
    cleaner.push_playback(np.full(480, 0.1, dtype=np.float32), RENDER)
    cleaner.process(np.zeros(480, dtype=np.float32))
    assert set(backend.kinds()) == {"capture"}
    assert cleaner.description == "шумоподавление"


def test_failure_turns_cleaning_off_and_passes_sound_through():
    cleaner, backend, _ = _cleaner()
    backend.fail = True
    block = np.full(480, 0.3, dtype=np.float32)
    out = cleaner.process(block)
    assert np.array_equal(out, block) and out is not block
    assert not cleaner.active
    backend.fail = False
    assert np.array_equal(cleaner.process(block), block)  # больше не трогаем модуль
    assert "capture" not in backend.kinds()


def test_process_returns_a_copy_of_the_sounddevice_buffer():
    cleaner, backend, _ = _cleaner()
    backend.fail = True
    indata = np.full((480, 1), 0.3, dtype=np.float32)
    out = cleaner.process(indata[:, 0])
    indata[:] = 0.0  # sounddevice переиспользует буфер
    assert np.allclose(out, 0.3)


def test_both_off_creates_nothing():
    assert mic_cleanup.create(CAPTURE, RENDER, echo_cancellation=False, noise_suppression=False) is None


def test_missing_livekit_creates_nothing(monkeypatch):
    monkeypatch.setattr(mic_cleanup, "dependencies_available", lambda: False)
    assert mic_cleanup.create(CAPTURE, RENDER, echo_cancellation=True, noise_suppression=True) is None


# --- Связь с колонками и микрофоном ------------------------------------------

class _Stream:
    def __init__(self, samplerate, channels, dtype):
        self.writes = []

    def start(self):
        pass

    def write(self, block):
        self.writes.append(np.array(block))

    def stop(self):
        pass

    def abort(self):
        pass

    def close(self):
        pass


def test_engine_hands_every_block_to_listener_before_speakers(monkeypatch):
    monkeypatch.setattr(voice_engine.sd, "OutputStream", _Stream)
    eng = voice_engine.VoiceEngine()
    try:
        heard: list[tuple[int, int]] = []
        stream = eng._ensure_stream()
        eng.set_playback_listener(lambda block, rate: heard.append((len(stream.writes), block.size, rate)))
        eng._play_pcm(np.full(1200, 0.1, dtype=np.float32), eng._generation)
        assert heard and len(heard) == len(stream.writes)
        assert all(rate == eng.sample_rate for _, _, rate in heard)
        assert [n for n, _, _ in heard] == list(range(len(heard)))  # слушатель раньше записи в колонки
        assert sum(size for _, size, _ in heard) == sum(w.size for w in stream.writes)
    finally:
        eng.stop()


def test_engine_drops_broken_listener_and_keeps_playing(monkeypatch):
    monkeypatch.setattr(voice_engine.sd, "OutputStream", _Stream)
    eng = voice_engine.VoiceEngine()
    try:
        stream = eng._ensure_stream()

        def broken(block, rate):
            raise RuntimeError("сломался")

        eng.set_playback_listener(broken)
        eng._play_pcm(np.full(1200, 0.1, dtype=np.float32), eng._generation)
        assert stream.writes and eng._playback_listener is None
    finally:
        eng.stop()


class _Assistant:
    def handle_command(self, command):
        return ""


def test_microphone_blocks_go_through_cleaner():
    vl = VoiceLoop(_Assistant())
    cleaner, _, _ = _cleaner()
    vl._cleaner = cleaner
    vl._on_audio(np.full((480, 1), 0.4, dtype=np.float32), 480, None, None)
    block, _ = vl._audio_q.get_nowait()
    assert np.allclose(block, 0.2, atol=1e-3)


def test_cleaner_is_connected_to_tts():
    vl = VoiceLoop(_Assistant())

    class _TTS:
        listener = None

        def set_playback_listener(self, listener):
            self.listener = listener

    vl._tts = _TTS()
    vl._cleaner, _, _ = _cleaner()
    vl._connect_cleaner_to_tts()
    assert vl._tts.listener == vl._cleaner.push_playback


# --- Настоящий модуль WebRTC (если установлен livekit) ----------------------

def _speechlike(n: int, sr: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / sr)
    spec *= 1 / (1 + (f / 1500) ** 2) + 0.3 * np.exp(-(((f - 3000) / 800) ** 2))
    x = np.fft.irfft(spec, n)
    x *= (0.5 + 0.5 * np.sin(2 * np.pi * 4 * np.arange(n) / sr)) ** 2
    return (0.3 * x / np.max(np.abs(x))).astype(np.float32)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    n_out = int(len(x) * dst / src)
    spec = np.fft.rfft(x)
    out = np.zeros(n_out // 2 + 1, complex)
    m = min(len(spec), len(out))
    out[:m] = spec[:m]
    return (np.fft.irfft(out, n_out) * dst / src).astype(np.float32)


def _db(x: np.ndarray) -> float:
    return 10 * np.log10(float(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


@pytest.mark.skipif(not mic_cleanup.dependencies_available(), reason="нет пакета livekit")
def test_webrtc_removes_jarvis_echo_from_microphone():
    seconds = 4.0
    played = _speechlike(int(RENDER * seconds), RENDER, 1)
    rng = np.random.default_rng(3)
    room = rng.standard_normal(int(0.08 * CAPTURE)) * np.exp(-np.arange(int(0.08 * CAPTURE)) / (0.015 * CAPTURE))
    room[0] += 3
    room /= np.sqrt(np.sum(room**2))
    echo = np.convolve(_resample(played, RENDER, CAPTURE), room)[: int(CAPTURE * seconds)] * 0.6
    delay = int(0.08 * CAPTURE)
    mic = np.concatenate([np.zeros(delay, np.float32), echo[:-delay]]).astype(np.float32)

    cleaner = mic_cleanup.create(CAPTURE, RENDER, echo_cancellation=True, noise_suppression=False)
    assert cleaner is not None
    cleaner.set_delay(0.06)
    out = []
    capture_block = voice.FRAME_SAMPLES
    for i in range(int(seconds / voice.FRAME_SEC)):
        t0, t1 = i * voice.FRAME_SEC, (i + 1) * voice.FRAME_SEC
        cleaner.push_playback(played[int(t0 * RENDER) : int(t1 * RENDER)], RENDER)
        out.append(cleaner.process(mic[i * capture_block : (i + 1) * capture_block]))
    cleaned = np.concatenate(out)
    tail = slice(int(CAPTURE * 1.5), None)  # после того как эхоподавление подстроилось
    assert cleaner.active
    assert _db(mic[tail]) - _db(cleaned[tail]) > 12  # эхо тише хотя бы в 16 раз по мощности
