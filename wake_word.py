"""Локальное слово «Джарвис»: фраза уходит в Groq, только если в ней слышно обращение.

Без этого модуля в облако отправляется каждая фраза, которую поймал микрофон, а «Джарвис»
ищется уже в распознанном тексте. Здесь короткая русская модель Vosk (около 45 МБ, работает
на компьютере, без интернета) слушает фразу с грамматикой из нескольких вариантов слова
«Джарвис». Нашла — фраза идёт в Whisper как обычно; не нашла — фраза никуда не уходит.

Фраза отправляется и без проверки:
* в окне после ответа Джарвиса (config.VOICE_FOLLOWUP_SEC), когда обращаться по имени не нужно;
* когда фраза прозвучала поверх речи Джарвиса (перебивание и «стоп» решаются по тексту);
* когда модель или пакет vosk недоступны, или проверка упала — Джарвис должен слышать.

Включается config.VOICE_LOCAL_WAKE_WORD. Пакет: pip install vosk. Модель скачивается сама
при первом запуске в config.WAKE_MODELS_DIR.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np

import config
from logger import get_logger

logger = get_logger(__name__)

SAMPLE_RATE = 16_000
MODEL_URL_TEMPLATE = "https://alphacephei.com/vosk/models/{model}.zip"
# Без этих файлов модель Vosk не загрузится
_REQUIRED_FILES = ("am/final.mdl", "conf/model.conf")


def dependencies_available() -> bool:
    return importlib.util.find_spec("vosk") is not None


def model_dir(model: str | None = None, models_dir: Path | None = None) -> Path:
    return Path(models_dir or config.WAKE_MODELS_DIR) / (model or config.WAKE_MODEL_NAME)


def is_installed(model: str | None = None, models_dir: Path | None = None) -> bool:
    d = model_dir(model, models_dir)
    return all((d / rel).is_file() for rel in _REQUIRED_FILES)


def known_words(model_path: Path) -> set[str] | None:
    """Словарь модели (graph/words.txt), если он есть. None — словарь неизвестен."""
    words_file = model_path / "graph" / "words.txt"
    if not words_file.is_file():
        return None
    words: set[str] = set()
    with open(words_file, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            word = line.split(" ", 1)[0].strip()
            if word:
                words.add(word)
    return words


def usable_wake_words(variants: tuple[str, ...], vocabulary: set[str] | None) -> list[str]:
    """Варианты «Джарвиса», которые модель умеет слышать. Слова вне словаря Vosk молча пропускает."""
    clean = list(dict.fromkeys(v.strip().lower() for v in variants if v.strip()))
    if vocabulary is None:
        return clean
    return [v for v in clean if v in vocabulary]


def should_check_locally(*, followup_active: bool, overlapped: bool) -> bool:
    """Нужна ли локальная проверка этой фразы (иначе она идёт в облако как раньше)."""
    return not followup_active and not overlapped


def _to_pcm16(audio: np.ndarray) -> bytes:
    clipped = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


class WakeWordDetector:
    """Ищет одно из слов-обращений в записанной фразе (16 кГц, float32)."""

    def __init__(self, recognizer_factory: Callable[[], Any], wake_words: list[str]) -> None:
        self._make_recognizer = recognizer_factory
        self._wake_words = set(wake_words)
        self._lock = threading.Lock()

    @classmethod
    def from_model(cls, model_path: Path, variants: tuple[str, ...]) -> "WakeWordDetector":
        import vosk

        vosk.SetLogLevel(-1)
        words = usable_wake_words(variants, known_words(model_path))
        if not words:
            raise RuntimeError(
                "ни один вариант слова «Джарвис» не входит в словарь модели — проверьте config.WAKE_WORD_VARIANTS"
            )
        model = vosk.Model(str(model_path))
        grammar = json.dumps(words + ["[unk]"], ensure_ascii=False)

        def factory() -> Any:
            return vosk.KaldiRecognizer(model, SAMPLE_RATE, grammar)

        logger.info("Локальное слово «Джарвис»: слушаю варианты %s.", ", ".join(words))
        return cls(factory, words)

    def heard(self, audio: np.ndarray) -> bool:
        if audio is None or audio.size == 0:
            return False
        with self._lock:
            recognizer = self._make_recognizer()
            recognizer.AcceptWaveform(_to_pcm16(audio))
            result = json.loads(recognizer.FinalResult() or "{}")
        heard_words = set(str(result.get("text", "")).lower().split())
        return bool(heard_words & self._wake_words)


def create(variants: tuple[str, ...] | None = None, models_dir: Path | None = None) -> WakeWordDetector | None:
    """Готовый детектор или None (причина — в журнале). Модель не качает."""
    if not dependencies_available():
        logger.warning("Локальное слово «Джарвис» выключено: не установлен пакет vosk (pip install vosk).")
        return None
    path = model_dir(None, models_dir)
    if not is_installed(None, models_dir):
        return None
    try:
        return WakeWordDetector.from_model(path, variants or config.WAKE_WORD_VARIANTS)
    except Exception as exc:
        logger.warning("Локальное слово «Джарвис» недоступно (%s: %s). Слушаю как раньше.", type(exc).__name__, exc)
        return None


def _safe_extract(archive: zipfile.ZipFile, top: str, out: Path) -> None:
    """Распаковывает только файлы из папки модели и не даёт архиву писать вне out."""
    out_resolved = out.resolve()
    for info in archive.infolist():
        name = info.filename.replace("\\", "/")
        if info.is_dir() or not name.startswith(f"{top}/"):
            continue
        dest = (out / name[len(top) + 1:]).resolve()
        if not dest.is_relative_to(out_resolved):
            raise RuntimeError(f"подозрительный путь в архиве модели: {info.filename}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(info) as src, open(dest, "wb") as fh:
            shutil.copyfileobj(src, fh)


def download_model(
    model: str | None = None, models_dir: Path | None = None, client: httpx.Client | None = None
) -> Path:
    """Скачивает и распаковывает модель Vosk. Повторно не качает."""
    name = model or config.WAKE_MODEL_NAME
    if not name.replace("-", "").replace(".", "").replace("_", "").isalnum():
        raise ValueError(f"неизвестное имя модели: {name!r}")
    target = model_dir(name, models_dir)
    if is_installed(name, models_dir):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=target.parent))
    own_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=10.0))
    try:
        archive_path = tmp / "model.zip"
        with http.stream("GET", MODEL_URL_TEMPLATE.format(model=name)) as response:
            response.raise_for_status()
            with open(archive_path, "wb") as fh:
                for chunk in response.iter_bytes(1 << 20):
                    fh.write(chunk)
        out = tmp / name
        out.mkdir()
        with zipfile.ZipFile(archive_path) as archive:
            _safe_extract(archive, name, out)
        if not all((out / rel).is_file() for rel in _REQUIRED_FILES):
            raise RuntimeError("в архиве нет модели Vosk")
        if target.exists():
            shutil.rmtree(target)
        out.rename(target)
        return target
    finally:
        if own_client:
            http.close()
        shutil.rmtree(tmp, ignore_errors=True)


def install_in_background(
    on_ready: Callable[[WakeWordDetector], None], models_dir: Path | None = None
) -> threading.Thread:
    """Скачивает модель в фоне и отдаёт готовый детектор в on_ready. Пока качается — слушаю как раньше."""

    def worker() -> None:
        started = time.monotonic()
        logger.info("Скачиваю модель для слова «Джарвис» (около 45 МБ, один раз).")
        try:
            download_model(None, models_dir)
        except Exception as exc:
            logger.warning("Не удалось скачать модель Vosk (%s: %s). Попробую при следующем запуске.", type(exc).__name__, exc)
            return
        logger.info("Модель Vosk скачана за %d с.", time.monotonic() - started)
        detector = create(models_dir=models_dir)
        if detector is not None:
            on_ready(detector)

    thread = threading.Thread(target=worker, name="jarvis-wake-download", daemon=True)
    thread.start()
    return thread
