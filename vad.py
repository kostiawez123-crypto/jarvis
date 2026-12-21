"""Определение речи (VAD) нейросетью Silero: отличает голос от шума, а не громкое от тихого.

Раньше начало и конец фразы определялись только по громкости: вентилятор, стук клавиатуры,
хлопок двери или музыка включали запись, фраза уходила в Groq, а Whisper на шуме
«придумывал» текст. Silero VAD (около 0,6 МБ, работает через sherpa-onnx, который уже стоит
ради голоса Piper) смотрит, похож ли звук на речь. Окно в 32 мс считается за доли миллисекунды.

Порог громкости в voice.py остаётся, но становится мягче: блок считается речью, только если
он и достаточно громкий, и похож на голос. Пока модели нет (не скачалась, нет sherpa-onnx,
config.VOICE_VAD = False), всё работает по громкости, как раньше.
"""
from __future__ import annotations

import importlib.util
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

import config
from logger import get_logger
from model_download import download_file

logger = get_logger(__name__)

MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
MODEL_FILE = "silero_vad.onnx"
_MIN_MODEL_BYTES = 100_000
SAMPLE_RATE = 16_000
WINDOW = 512  # Silero принимает окна по 512 отсчётов (32 мс при 16 кГц)
# Сглаживание внутри модели: столько речи нужно, чтобы «включиться», и столько тишины — чтобы
# «выключиться». Держим их короткими: начало и конец фразы решает voice.py по своим блокам.
MIN_SPEECH_SEC = 0.064
MIN_SILENCE_SEC = 0.1


def model_path(models_dir: Path | None = None) -> Path:
    return Path(models_dir or config.VAD_MODELS_DIR) / MODEL_FILE


def is_installed(models_dir: Path | None = None) -> bool:
    path = model_path(models_dir)
    return path.is_file() and path.stat().st_size >= _MIN_MODEL_BYTES


def dependencies_available() -> bool:
    return importlib.util.find_spec("sherpa_onnx") is not None


class SpeechDetector:
    """Говорят ли в этом блоке микрофона. Не потокобезопасен: зовётся только из голосового потока.

    is_speech(окно из WINDOW отсчётов) -> речь или нет, reset() — сброс состояния модели;
    в работе это методы sherpa_onnx.VadModel, в тестах — подделка.
    """

    def __init__(self, is_speech: Callable[[list[float]], bool], reset: Callable[[], None]) -> None:
        self._is_speech = is_speech
        self._reset = reset
        self._pending = np.zeros(0, dtype=np.float32)
        self._last = False

    @classmethod
    def from_model(cls, path: Path, threshold: float | None = None) -> "SpeechDetector":
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig(
            silero_vad=sherpa_onnx.SileroVadModelConfig(
                model=str(path),
                threshold=float(config.VAD_THRESHOLD if threshold is None else threshold),
                min_silence_duration=MIN_SILENCE_SEC,
                min_speech_duration=MIN_SPEECH_SEC,
                window_size=WINDOW,
            ),
            sample_rate=SAMPLE_RATE,
            num_threads=1,
        )
        if not cfg.validate():
            raise RuntimeError(f"файл модели VAD {path} повреждён")
        model = sherpa_onnx.VadModel.create(cfg)
        return cls(model.is_speech, model.reset)

    def reset(self) -> None:
        """Новая фраза: забыть прошлый звук (между фразами микрофон мог не слушаться)."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._last = False
        self._reset()

    def is_speech(self, block: np.ndarray) -> bool:
        """True — в блоке слышна речь. Блок любой длины: окна по 512 отсчётов собираются внутри."""
        data = np.concatenate((self._pending, np.asarray(block, dtype=np.float32).reshape(-1)))
        heard = False
        decided = False
        offset = 0
        while offset + WINDOW <= data.size:
            speech = bool(self._is_speech(data[offset:offset + WINDOW].tolist()))
            heard = heard or speech
            self._last = speech
            decided = True
            offset += WINDOW
        self._pending = data[offset:].copy()
        # Блок короче окна (30 мс против 32 мс): ответа модели ещё нет — берём прошлое решение
        return heard if decided else self._last


def create(models_dir: Path | None = None) -> SpeechDetector | None:
    """Готовый детектор или None (причина — в журнале). Модель не качает."""
    if not dependencies_available() or not is_installed(models_dir):
        return None
    try:
        return SpeechDetector.from_model(model_path(models_dir))
    except Exception as exc:
        logger.warning("Определение речи Silero не загрузилось (%s: %s). Слушаю по громкости.", type(exc).__name__, exc)
        return None


def download_model(models_dir: Path | None = None, client: httpx.Client | None = None) -> Path:
    return download_file(MODEL_URL, model_path(models_dir), client)


def install_in_background(
    on_ready: Callable[[SpeechDetector], None], models_dir: Path | None = None
) -> threading.Thread:
    """Скачивает модель в фоне и отдаёт готовый детектор в on_ready. Пока качается — слушаю по громкости."""

    def worker() -> None:
        started = time.monotonic()
        try:
            download_model(models_dir)
        except Exception as exc:
            logger.warning("Не удалось скачать модель Silero VAD (%s: %s). Попробую при следующем запуске.", type(exc).__name__, exc)
            return
        logger.info("Модель Silero VAD скачана за %.1f с.", time.monotonic() - started)
        detector = create(models_dir)
        if detector is not None:
            on_ready(detector)

    thread = threading.Thread(target=worker, name="jarvis-vad-download", daemon=True)
    thread.start()
    return thread
