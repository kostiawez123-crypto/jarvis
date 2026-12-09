"""Основной голос Джарвиса: нейросеть Piper прямо на компьютере, без ключей и интернета.

Фраза готовится за 0,05–0,3 с на обычном процессоре. Голос (около 65 МБ) один раз
скачивается сам при первом запуске в config.TTS_VOICES_DIR; пока он качается, Джарвис
говорит онлайн-голосом или голосом Windows.

Как это устроено:
  * sherpa-onnx запускает модель Piper (VITS) через onnxruntime;
  * espeak-ng (пакет espeakng-loader) превращает текст в фонемы IPA. В sherpa-onnx 2.x
    своего espeak больше нет, поэтому фонемы готовим здесь так же, как piper-phonemize.
"""

from __future__ import annotations

import ctypes
import importlib.util
import re
import shutil
import tarfile
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Callable

import httpx
import numpy as np

import config
from logger import get_logger

logger = get_logger(__name__)

VOICE_URL_TEMPLATE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-{voice}.tar.bz2"
MODEL_FILE = "model.onnx"
TOKENS_FILE = "tokens.txt"
_VOICE_RE = re.compile(r"^[a-z]{2,3}_[A-Z]{2}-[a-z0-9_]+-(?:x_low|low|medium|high)$")
_MIN_MODEL_BYTES = 1_000_000

# --- Текст -> фонемы (espeak-ng) ----------------------------------------------

_AUDIO_OUTPUT_SYNCHRONOUS = 0x02
_ESPEAK_CHARS_UTF8 = 1
_ESPEAK_PHONEMES_IPA = 0x02
# Кусок текста до знака препинания и сам знак: знаки Piper слышит как паузы и интонацию
_CLAUSE_RE = re.compile(r"([^.,!?;:…—–]+)([.,!?;:…—–]*)")
_SENTENCE_END = ".!?;"
_DROP_CHARS_RE = re.compile(r"[«»\"“”„()\[\]{}*_#]")
_LANG_SWITCH_RE = re.compile(r"\([a-z-]+\)")


class _Espeak:
    """Один экземпляр espeak-ng на процесс; библиотека не потокобезопасна, поэтому под замком."""

    _lock = threading.Lock()
    _lib: ctypes.CDLL | None = None
    _language: str | None = None

    @classmethod
    def phonemes(cls, text: str, language: str) -> str:
        with cls._lock:
            lib = cls._load(language)
            buf = ctypes.create_string_buffer(text.encode("utf-8"))
            ptr = ctypes.c_void_p(ctypes.addressof(buf))
            parts: list[str] = []
            while ptr.value:
                out = lib.espeak_TextToPhonemes(ctypes.byref(ptr), _ESPEAK_CHARS_UTF8, _ESPEAK_PHONEMES_IPA)
                if out:
                    part = out.decode("utf-8", errors="ignore").strip()
                    if part:
                        parts.append(part)
        return _LANG_SWITCH_RE.sub("", " ".join(parts)).strip()

    @classmethod
    def _load(cls, language: str) -> ctypes.CDLL:
        if cls._lib is None:
            import espeakng_loader

            lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
            lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
            lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
            lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int, ctypes.c_int]
            lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
            data_path = espeakng_loader.get_data_path().encode("utf-8")
            if lib.espeak_Initialize(_AUDIO_OUTPUT_SYNCHRONOUS, 0, data_path, 0) <= 0:
                raise RuntimeError("espeak-ng не запустился")
            cls._lib = lib
        if cls._language != language:
            if cls._lib.espeak_SetVoiceByName(language.encode("ascii")) != 0:
                raise RuntimeError(f"в espeak-ng нет языка {language}")
            cls._language = language
        return cls._lib


def phonemize(text: str, language: str = "ru") -> list[str]:
    """Фонемы IPA по предложениям, со знаками препинания, как их ждёт модель Piper."""
    text = _DROP_CHARS_RE.sub(" ", text)
    sentences: list[str] = []
    current: list[str] = []
    for words, punct in _CLAUSE_RE.findall(text):
        words = words.strip()
        if not words:
            continue
        ph = _Espeak.phonemes(words, language)
        if not ph:
            continue
        mark = punct.strip()[:1].replace("—", ",").replace("–", ",").replace("…", ".")
        current.append(ph + mark)
        if mark and mark in _SENTENCE_END:
            sentences.append(" ".join(current))
            current = []
    if current:
        sentences.append(" ".join(current))
    # Как в piper-phonemize: составные символы раскладываются на базовый и диакритику
    return [unicodedata.normalize("NFD", s) for s in sentences]


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Меняет частоту через спектр: чище линейной интерполяции, без лишних зависимостей."""
    if src_rate == dst_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    n_out = max(1, int(round(samples.size * dst_rate / src_rate)))
    out = np.fft.irfft(np.fft.rfft(samples), n_out) * (n_out / samples.size)
    return out.astype(np.float32)


# --- Голос --------------------------------------------------------------------

def voice_dir(voice: str, voices_dir: Path | None = None) -> Path:
    return Path(voices_dir or config.TTS_VOICES_DIR) / voice


def is_installed(voice: str, voices_dir: Path | None = None) -> bool:
    d = voice_dir(voice, voices_dir)
    model = d / MODEL_FILE
    return model.is_file() and model.stat().st_size >= _MIN_MODEL_BYTES and (d / TOKENS_FILE).is_file()


def dependencies_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("sherpa_onnx", "espeakng_loader"))


class PiperSpeech:
    """Синтез фразы голосом Piper в массив float32 с частотой sample_rate."""

    def __init__(self, voice: str, sample_rate: int, voices_dir: Path | None = None, num_threads: int = 2) -> None:
        import sherpa_onnx

        d = voice_dir(voice, voices_dir)
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(d / MODEL_FILE), tokens=str(d / TOKENS_FILE)),
                num_threads=num_threads,
            ),
        )
        if not cfg.validate():
            raise RuntimeError(f"файлы голоса Piper в {d} повреждены")
        self.voice = voice
        self.sample_rate = int(sample_rate)
        self.language = voice.split("_", 1)[0]
        self._sherpa = sherpa_onnx
        self._tts: object | None = sherpa_onnx.OfflineTts(cfg)
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"Piper ({self.voice})"

    @property
    def voice_name(self) -> str:
        return self.name

    @classmethod
    def create(cls, voice: str, sample_rate: int, voices_dir: Path | None = None) -> "PiperSpeech | None":
        """Голос Piper, если он скачан и пакеты установлены, иначе None."""
        if not voice or not dependencies_available() or not is_installed(voice, voices_dir):
            return None
        try:
            started = time.monotonic()
            speech = cls(voice, sample_rate, voices_dir)
            speech.synthesize("Да.")  # прогрев: первая фраза в работе уже не тормозит
            logger.info("Голос %s загружен за %d мс.", speech.name, (time.monotonic() - started) * 1000)
            return speech
        except Exception as exc:
            logger.warning("Голос Piper %s не загрузился (%s: %s).", voice, type(exc).__name__, exc)
            return None

    def synthesize(self, text: str, rate_pct: int = 0) -> np.ndarray:
        sentences = phonemize(text, self.language)
        if not sentences:
            return np.zeros(0, dtype=np.float32)
        gen_cfg = self._sherpa.GenerationConfig()
        gen_cfg.sid = 0
        gen_cfg.speed = max(0.5, min(2.0, 1.0 + rate_pct / 100.0))
        gen_cfg.phoneme_codepoints = [[ord(ch) for ch in s] for s in sentences]
        with self._lock:
            tts = self._tts
            if tts is None:
                raise RuntimeError("голос Piper уже закрыт")
            audio = tts.generate(text, gen_cfg)  # type: ignore[attr-defined]
        samples = np.asarray(audio.samples, dtype=np.float32)
        if samples.size == 0:
            raise RuntimeError("Piper вернул пустой звук")
        return resample(samples, int(audio.sample_rate), self.sample_rate)

    def close(self) -> None:
        with self._lock:
            self._tts = None


# --- Скачивание голоса ----------------------------------------------------------

def download_voice(voice: str, voices_dir: Path | None = None, client: httpx.Client | None = None) -> Path:
    """Скачивает и распаковывает голос (только модель и токены). Повторно не качает."""
    if not _VOICE_RE.match(voice):
        raise ValueError(f"неизвестное имя голоса Piper: {voice!r}")
    target = voice_dir(voice, voices_dir)
    if is_installed(voice, voices_dir):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{voice}-", dir=target.parent))
    own_client = client is None
    http = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60.0, connect=10.0))
    try:
        archive = tmp / "voice.tar.bz2"
        with http.stream("GET", VOICE_URL_TEMPLATE.format(voice=voice)) as response:
            response.raise_for_status()
            with open(archive, "wb") as fh:
                for chunk in response.iter_bytes(1 << 20):
                    fh.write(chunk)
        out = tmp / voice
        out.mkdir()
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                parts = member.name.split("/")
                if not member.isfile() or len(parts) != 2:
                    continue
                base = parts[1]
                # Имена файлов задаём сами: содержимое архива не может записать что-то вне папки голоса
                dest = MODEL_FILE if base.endswith(".onnx") else {TOKENS_FILE: TOKENS_FILE, "MODEL_CARD": "MODEL_CARD"}.get(base)
                src = tar.extractfile(member) if dest else None
                if src is None:
                    continue
                with src, open(out / dest, "wb") as fh:
                    shutil.copyfileobj(src, fh)
        if not ((out / MODEL_FILE).is_file() and (out / TOKENS_FILE).is_file()):
            raise RuntimeError("в архиве нет модели голоса")
        if target.exists():
            shutil.rmtree(target)
        out.rename(target)
        return target
    finally:
        if own_client:
            http.close()
        shutil.rmtree(tmp, ignore_errors=True)


def install_in_background(
    voice: str,
    sample_rate: int,
    on_ready: Callable[[PiperSpeech], None],
    voices_dir: Path | None = None,
) -> threading.Thread:
    """Скачивает голос в фоне и отдаёт готовый PiperSpeech в on_ready."""

    def worker() -> None:
        started = time.monotonic()
        logger.info("Скачиваю голос %s (около 65 МБ, один раз). Пока говорю запасным голосом.", voice)
        try:
            download_voice(voice, voices_dir)
        except Exception as exc:
            logger.warning("Не удалось скачать голос %s (%s: %s). Попробую при следующем запуске.", voice, type(exc).__name__, exc)
            return
        logger.info("Голос %s скачан за %d с.", voice, time.monotonic() - started)
        speech = PiperSpeech.create(voice, sample_rate, voices_dir)
        if speech is not None:
            on_ready(speech)

    thread = threading.Thread(target=worker, name="jarvis-piper-download", daemon=True)
    thread.start()
    return thread
