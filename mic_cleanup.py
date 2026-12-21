"""Очистка звука микрофона: эхоподавление (AEC) и шумоподавление.

Пока Джарвис говорит через колонки, микрофон слышит и его самого. Раньше с этим боролись
только косвенно: на время ответа поднимался порог громкости (barge_in.SpeechLevelGate),
а слова Джарвиса, распознанные в чужой фразе, выбрасывались (barge_in.looks_like_echo).
Перебить его тихим голосом без наушников было трудно, а в распознавание попадали его же слова.

Здесь звук микрофона проходит через модуль обработки звука WebRTC (тот же, что в браузерных
звонках; берётся из пакета livekit, отдельно на Python 3.15 его нет):
  • эхоподавление — Джарвис знает, что сам сейчас играет (voice_engine отдаёт каждый блок
    перед выводом в колонки), и вычитает это из микрофона. Задержку и искажения
    комнаты модуль находит сам;
  • шумоподавление — убирает ровный шум: вентилятор, гул, шипение микрофона;
  • фильтр низких частот (гул сети, стук по столу) включён вместе с любым из них.

Обработка идёт кадрами по 10 мс прямо в обработчике микрофона, около 50 мкс на кадр.
Нет пакета livekit или модуль дал сбой — звук идёт без изменений, как раньше.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from typing import Callable, Protocol

import numpy as np

from logger import get_logger

logger = get_logger(__name__)

FRAME_SEC = 0.01  # WebRTC принимает кадры ровно по 10 мс
# Если колонки молчат дольше этого, модулю отдаётся тишина в такт микрофону: без опорного
# звука эхоподавление «теряет» задержку и в начале следующего ответа пропускает эхо.
RENDER_IDLE_SEC = 0.1
# Запас по времени до звука в колонках и после звука в микрофоне, если устройства его не сообщают
DEFAULT_DELAY_MS = 100


class Backend(Protocol):
    """Модуль обработки звука: кадры int16 по 10 мс, моно. В работе — WebRTC из livekit."""

    def capture(self, frame: np.ndarray, sample_rate: int) -> np.ndarray: ...

    def render(self, frame: np.ndarray, sample_rate: int) -> None: ...

    def set_delay_ms(self, delay_ms: int) -> None: ...


def dependencies_available() -> bool:
    try:
        return importlib.util.find_spec("livekit.rtc") is not None
    except ModuleNotFoundError:
        return False


class _WebRtcBackend:
    def __init__(self, echo_cancellation: bool, noise_suppression: bool) -> None:
        from livekit import rtc

        self._rtc = rtc
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=echo_cancellation,
            noise_suppression=noise_suppression,
            high_pass_filter=True,
            auto_gain_control=False,  # усиление поднимало бы и шум, пороги в voice.py его не ждут
        )

    def capture(self, frame: np.ndarray, sample_rate: int) -> np.ndarray:
        audio = self._rtc.AudioFrame(bytearray(frame.tobytes()), sample_rate, 1, frame.size)
        self._apm.process_stream(audio)
        return np.frombuffer(audio.data, dtype=np.int16).copy()

    def render(self, frame: np.ndarray, sample_rate: int) -> None:
        self._apm.process_reverse_stream(self._rtc.AudioFrame(bytearray(frame.tobytes()), sample_rate, 1, frame.size))

    def set_delay_ms(self, delay_ms: int) -> None:
        self._apm.set_stream_delay_ms(delay_ms)


def _to_int16(samples: np.ndarray) -> np.ndarray:
    return (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)


def _resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Грубая (линейная) смена частоты — только на случай, если голос вдруг пришёл не на той частоте."""
    if src_rate == dst_rate or samples.size == 0:
        return samples
    n_out = max(1, round(samples.size * dst_rate / src_rate))
    x_old = np.arange(samples.size, dtype=np.float64)
    x_new = np.linspace(0, samples.size - 1, n_out)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class MicCleaner:
    """Чистит блоки микрофона; голос Джарвиса для эхоподавления получает через push_playback.

    process(блок) зовётся из обработчика микрофона, push_playback(блок, частота) — из потока
    воспроизведения, прямо перед выводом блока в колонки. Оба потокобезопасны и никогда
    не бросают исключений: при сбое очистка выключается, и звук идёт как есть.
    """

    def __init__(
        self,
        capture_rate: int,
        render_rate: int,
        *,
        echo_cancellation: bool = True,
        noise_suppression: bool = True,
        backend: Backend | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (echo_cancellation or noise_suppression):
            raise ValueError("нужно включить хотя бы эхоподавление или шумоподавление")
        self.capture_rate = int(capture_rate)
        self.render_rate = int(render_rate)
        self.echo_cancellation = echo_cancellation
        self.noise_suppression = noise_suppression
        self._backend: Backend = backend or _WebRtcBackend(echo_cancellation, noise_suppression)
        self._clock = clock
        self._lock = threading.Lock()
        self._capture_frame = int(round(self.capture_rate * FRAME_SEC))
        self._render_frame = int(round(self.render_rate * FRAME_SEC))
        self._capture_in = np.zeros(0, dtype=np.int16)
        self._capture_out = np.zeros(0, dtype=np.float32)
        self._render_in = np.zeros(0, dtype=np.int16)
        self._render_silence = np.zeros(self._render_frame, dtype=np.int16)
        self._last_render_at = float("-inf")
        self._delay_ms = DEFAULT_DELAY_MS
        self._failed = False

    @property
    def active(self) -> bool:
        return not self._failed

    @property
    def description(self) -> str:
        parts = []
        if self.echo_cancellation:
            parts.append("эхоподавление")
        if self.noise_suppression:
            parts.append("шумоподавление")
        return " и ".join(parts)

    def set_delay(self, delay_sec: float) -> None:
        """Сколько от вывода блока в колонки до его эха в process(): задержки вывода и ввода звука."""
        self._delay_ms = max(0, min(500, int(round(delay_sec * 1000))))

    def _fail(self, where: str) -> None:
        if not self._failed:
            self._failed = True
            logger.exception("Сбой очистки звука микрофона (%s) — дальше звук идёт без неё", where)

    def push_playback(self, samples: np.ndarray, sample_rate: int) -> None:
        """Блок, который сейчас уйдёт в колонки (уже с громкостью и приглушением)."""
        if self._failed or not self.echo_cancellation or samples is None or samples.size == 0:
            return
        try:
            data = _to_int16(_resample(np.asarray(samples, dtype=np.float32).reshape(-1), int(sample_rate), self.render_rate))
            with self._lock:
                buf = np.concatenate((self._render_in, data))
                n = self._render_frame
                full = buf.size // n
                for i in range(full):
                    self._backend.render(buf[i * n : (i + 1) * n], self.render_rate)
                self._render_in = buf[full * n :]
                self._last_render_at = self._clock()
        except Exception:
            self._fail("голос Джарвиса")

    def process(self, block: np.ndarray) -> np.ndarray:
        """Очищенный блок той же длины (float32). Первые миллисекунды могут прийти с задержкой в кадр."""
        block = np.array(block, dtype=np.float32).reshape(-1)  # копия: буфер sounddevice переиспользуется
        if self._failed or block.size == 0:
            return block
        try:
            with self._lock:
                buf = np.concatenate((self._capture_in, _to_int16(block)))
                n = self._capture_frame
                full = buf.size // n
                idle = self.echo_cancellation and self._clock() - self._last_render_at > RENDER_IDLE_SEC
                cleaned = []
                for i in range(full):
                    if idle:
                        self._backend.render(self._render_silence, self.render_rate)
                    if self.echo_cancellation:
                        self._backend.set_delay_ms(self._delay_ms)
                    cleaned.append(self._backend.capture(buf[i * n : (i + 1) * n], self.capture_rate))
                self._capture_in = buf[full * n :]
                if cleaned:
                    out = np.concatenate(cleaned).astype(np.float32) / 32767.0
                    self._capture_out = np.concatenate((self._capture_out, out))
                if self._capture_out.size < block.size:
                    # Блоки микрофона не кратны 10 мс: в самом начале добавляем тишину, дальше длина сходится
                    pad = np.zeros(block.size - self._capture_out.size, dtype=np.float32)
                    self._capture_out = np.concatenate((pad, self._capture_out))
                result = self._capture_out[: block.size]
                self._capture_out = self._capture_out[block.size :]
                return result
        except Exception:
            self._fail("микрофон")
            return block


def create(
    capture_rate: int,
    render_rate: int,
    *,
    echo_cancellation: bool,
    noise_suppression: bool,
) -> MicCleaner | None:
    """Очистка по настройкам; None — обе функции выключены, нет livekit или модуль не запустился."""
    if not (echo_cancellation or noise_suppression):
        return None
    if not dependencies_available():
        logger.warning(
            "Эхоподавление и шумоподавление выключены: не установлен пакет livekit (pip install livekit)."
        )
        return None
    try:
        return MicCleaner(
            capture_rate,
            render_rate,
            echo_cancellation=echo_cancellation,
            noise_suppression=noise_suppression,
        )
    except Exception:
        logger.exception("Модуль очистки звука WebRTC не запустился — микрофон работает без него")
        return None
