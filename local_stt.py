"""Распознавание речи прямо на компьютере: без интернета и без отправки голоса в облако.

Модель — GigaAM v3 от «Сбера» (лицензия MIT) в сборке sherpa-onnx: русский язык, расставляет
знаки препинания и заглавные буквы. Пакет sherpa-onnx уже стоит ради голоса Piper.
Модель (архив около 163 МБ, на диске около 225 МБ, в памяти около 300 МБ) один раз
скачивается сама в config.STT_LOCAL_MODELS_DIR.

Режимы (config.STT_LOCAL_MODE):
  * "fallback" — обычно распознаёт Groq Whisper, а когда нет интернета, Groq недоступен
    или исчерпан лимит, распознаёт модель на компьютере;
  * "always"   — всегда распознаёт на компьютере: голос не уходит в облако совсем;
  * "off"      — только Groq, модель не качается и не загружается.

Фраза в 2–4 секунды распознаётся за 0,1–0,25 с на 4 потоках обычного процессора.
"""
from __future__ import annotations

import importlib.util
import re
import threading
import time
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

import config
from logger import get_logger
from model_download import download_tar_bz2

logger = get_logger(__name__)

MODE_OFF = "off"
MODE_FALLBACK = "fallback"
MODE_ALWAYS = "always"
MODES: tuple[str, ...] = (MODE_OFF, MODE_FALLBACK, MODE_ALWAYS)

MODEL_URL_TEMPLATE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{model}.tar.bz2"
MODEL_FILE = "model.int8.onnx"
TOKENS_FILE = "tokens.txt"
# Поддерживаются модели NeMo CTC из релизов sherpa-onnx (GigaAM и похожие): model.int8.onnx + tokens.txt
_MODEL_RE = re.compile(r"^sherpa-onnx-nemo-ctc-[a-z0-9.-]+$")
_MIN_MODEL_BYTES = 1_000_000
SAMPLE_RATE = 16_000
# GigaAM считает 64 мел-полосы (а не 80, как большинство моделей)
FEATURE_DIM = 64


def mode() -> str:
    """Режим из config.STT_LOCAL_MODE; незнакомое значение считается "fallback"."""
    value = (config.STT_LOCAL_MODE or MODE_OFF).strip().lower()
    return value if value in MODES else MODE_FALLBACK


def model_dir(model: str | None = None, models_dir: Path | None = None) -> Path:
    return Path(models_dir or config.STT_LOCAL_MODELS_DIR) / (model or config.STT_LOCAL_MODEL)


def is_installed(model: str | None = None, models_dir: Path | None = None) -> bool:
    d = model_dir(model, models_dir)
    onnx = d / MODEL_FILE
    return onnx.is_file() and onnx.stat().st_size >= _MIN_MODEL_BYTES and (d / TOKENS_FILE).is_file()


def dependencies_available() -> bool:
    return importlib.util.find_spec("sherpa_onnx") is not None


class LocalRecognizer:
    """Распознаёт фразу (float32, 16 кГц, моно) в текст. Один вызов за раз."""

    def __init__(self, path: Path, num_threads: int = 2) -> None:
        import sherpa_onnx

        self.name = f"на компьютере ({path.name})"
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(path / MODEL_FILE),
            tokens=str(path / TOKENS_FILE),
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=FEATURE_DIM,
        )
        self._lock = threading.Lock()

    def transcribe(self, audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
        samples = np.ascontiguousarray(audio, dtype=np.float32)
        if samples.size == 0:
            return ""
        with self._lock:
            stream = self._recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._recognizer.decode_stream(stream)
            text = stream.result.text
        return re.sub(r"\s+", " ", text or "").strip()


def create(model: str | None = None, models_dir: Path | None = None) -> LocalRecognizer | None:
    """Готовый распознаватель или None (причина — в журнале). Модель не качает."""
    if not dependencies_available():
        logger.warning("Распознавание на компьютере недоступно: не установлен пакет sherpa-onnx.")
        return None
    if not is_installed(model, models_dir):
        return None
    path = model_dir(model, models_dir)
    try:
        started = time.monotonic()
        recognizer = LocalRecognizer(path, num_threads=config.STT_LOCAL_THREADS)
        recognizer.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))  # прогрев
        logger.info("Модель распознавания %s загружена за %d мс.", path.name, (time.monotonic() - started) * 1000)
        return recognizer
    except Exception as exc:
        logger.warning("Модель распознавания %s не загрузилась (%s: %s).", path.name, type(exc).__name__, exc)
        return None


def _pick_file(name: str) -> str | None:
    if name == TOKENS_FILE:
        return TOKENS_FILE
    if name.endswith(".onnx"):
        return MODEL_FILE
    if name in ("LICENSE", "README.md"):
        return name
    return None


def download_model(
    model: str | None = None, models_dir: Path | None = None, client: httpx.Client | None = None
) -> Path:
    """Скачивает и распаковывает модель (только модель, токены и лицензию). Повторно не качает."""
    name = model or config.STT_LOCAL_MODEL
    if not _MODEL_RE.match(name):
        raise ValueError(f"неподдерживаемая модель распознавания: {name!r} (нужна sherpa-onnx-nemo-ctc-…)")
    target = model_dir(name, models_dir)
    if is_installed(name, models_dir):
        return target
    return download_tar_bz2(
        MODEL_URL_TEMPLATE.format(model=name),
        target,
        pick=_pick_file,
        required=(MODEL_FILE, TOKENS_FILE),
        client=client,
    )


def load_or_install(
    on_ready: Callable[[LocalRecognizer], None],
    model: str | None = None,
    models_dir: Path | None = None,
) -> threading.Thread:
    """В фоне: скачивает модель, если её ещё нет, загружает и отдаёт готовый распознаватель в on_ready.

    Загрузка занимает пару секунд, поэтому и для уже скачанной модели идёт в фоне:
    Джарвис тем временем здоровается и слушает через Groq.
    """

    def worker() -> None:
        if not is_installed(model, models_dir):
            started = time.monotonic()
            logger.info("Скачиваю модель распознавания речи (около 163 МБ, один раз). Пока распознаёт Groq.")
            try:
                download_model(model, models_dir)
            except Exception as exc:
                logger.warning(
                    "Не удалось скачать модель распознавания (%s: %s). Попробую при следующем запуске.",
                    type(exc).__name__,
                    exc,
                )
                return
            logger.info("Модель распознавания скачана за %d с.", time.monotonic() - started)
        recognizer = create(model, models_dir)
        if recognizer is not None:
            on_ready(recognizer)

    thread = threading.Thread(target=worker, name="jarvis-local-stt", daemon=True)
    thread.start()
    return thread
