from __future__ import annotations

import collections
import datetime
import inspect
import io
import math
import queue
import random
import re
import sys
import threading
import time
import wave
from typing import TYPE_CHECKING, Callable

import numpy as np
import sounddevice as sd
from openai import BadRequestError

import config
from brain import EXIT_COMMANDS, get_ai_client
from logger import get_logger, redact_secrets
from security import hitl_channel_context, register_hitl_handler
from voice_engine import EdgeTTSVoiceEngine, SentenceStreamBuffer

if TYPE_CHECKING:
    from main import JarvisAssistant

logger = get_logger(__name__)

TTS_TECH_ERROR_PHRASE: str = "Сэр, возникла техническая ошибка. Детали выведены в терминал."
ERROR_REPLY_PREFIXES: tuple[str, ...] = ("❌", "⚠️")


def _filter_reply_for_tts(text: str) -> str:
    """Жёсткий фильтр: никогда не зачитывает сырой текст ошибок с префиксами ❌ или ⚠️."""
    stripped = (text or "").lstrip()
    if stripped.startswith(ERROR_REPLY_PREFIXES):
        return TTS_TECH_ERROR_PHRASE
    return text or ""


def _format_stt_error(exc: Exception) -> str:
    """Форматирует ошибку Groq STT с включением HTTP-статуса и тела ответа API."""
    parts = [str(exc) or type(exc).__name__]
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        parts.append(f"status={status_code}")

    body = getattr(exc, "body", None)
    if body is not None:
        parts.append(f"body={body!r}" if body != "" else "body=<empty>")

    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            resp_text = resp.text
        except Exception:
            resp_text = None
        if resp_text is not None and resp_text != body:
            parts.append(f"response_text={resp_text!r}" if resp_text != "" else "response_text=<empty>")

    return " | ".join(parts)


STT_SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME_SEC = FRAME_MS / 1000.0
FRAME_SAMPLES = int(STT_SAMPLE_RATE * FRAME_SEC)

PRE_ROLL_SEC = 0.45
START_BLOCKS = 4
END_SILENCE_SEC = 0.70
MIN_VOICE_SEC = 0.50
MIN_SPEECH_BLOCKS = math.ceil(MIN_VOICE_SEC / FRAME_SEC)
MIN_PHRASE_SEC = 0.50
MAX_PHRASE_SEC = 12.0
MIN_THRESHOLD = 0.0025
START_MIN_THRESHOLD = 0.0045
MAX_NOISE_FLOOR = 0.008
MIC_WARMUP_SEC = 0.55
POST_TTS_MUTE_SEC = 0.30

WHISPER_MAX_NO_SPEECH_PROB = 0.45
WHISPER_MIN_AVG_LOGPROB = -0.80

FOLLOWUP_SEC = 15.0
STT_MODEL = config.STT_MODEL_ID

# Словарь автозамены частых ослышек STT перед отправкой текста в LLM
STT_CORRECTIONS: dict[str, str] = {
    "четвердунга": "Чадыр-Лунга",
    "четвердунге": "Чадыр-Лунга",
    "четвердунгу": "Чадыр-Лунга",
    "четверлунга": "Чадыр-Лунга",
    "четверлунге": "Чадыр-Лунга",
    "чедрелунга": "Чадыр-Лунга",
    "чедрелунге": "Чадыр-Лунга",
    "чадыр лунга": "Чадыр-Лунга",
    "чадыр лунге": "Чадыр-Лунга",
    "чадырлунга": "Чадыр-Лунга",
    "чадырлунге": "Чадыр-Лунга",
    "чатыр лунга": "Чадыр-Лунга",
    "чатыр-лунга": "Чадыр-Лунга",
}

_STT_REGEX_CORRECTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bчетв[её]р[\s\-]*[лд]унг[а-яё]*", re.IGNORECASE), "Чадыр-Лунга"),
    (re.compile(r"\bч[аеиыя][дт]р[аеиыя][\s\-]*[лд]унг[а-яё]*", re.IGNORECASE), "Чадыр-Лунга"),
    (re.compile(r"\bч[аеиыя][дт][аеиыяо]?р[ьъ]?[\s\-]*[лд]унг[а-яё]*", re.IGNORECASE), "Чадыр-Лунга"),
    (re.compile(r"\b(?:ceadi|ceadî|chady|chadi|chatyr)r?[\s\-]*lung[a-z]*", re.IGNORECASE), "Чадыр-Лунга"),
)


def apply_stt_corrections(text: str) -> str:
    """Исправляет частые ослышки распознавания речи перед передачей текста в LLM."""
    result = text or ""
    if not result:
        return ""
    for wrong, right in STT_CORRECTIONS.items():
        result = re.sub(rf"(?<!\w){re.escape(wrong)}(?!\w)", right, result, flags=re.IGNORECASE)
    for pattern, right in _STT_REGEX_CORRECTIONS:
        result = pattern.sub(right, result)
    return result


STARTUP_TTS_GREETINGS: dict[str, tuple[str, ...]] = {
    "morning": (
        "Доброе утро. Все системы готовы к работе.",
        "С добрым утром. На связи и готов помочь.",
        "Доброе утро, сэр. Все протоколы в строю.",
    ),
    "day": (
        "Добрый день. На связи, чем могу помочь?",
        "Системы онлайн. Слушаю вас.",
        "Добрый день. Готов к работе.",
    ),
    "evening": (
        "Добрый вечер. На связи, слушаю.",
        "Системы активны. Чем займёмся?",
        "Добрый вечер. Готов к вашим задачам.",
    ),
    "night": (
        "Доброй ночи. Я на связи, слушаю.",
        "Ночная смена активна. Чем помочь?",
        "Доброй ночи. Все системы в порядке, чем займёмся?",
    ),
}

WAKE_RE = re.compile(
    r"\b(джарвис\w*|джарвиз\w*|джервис\w*|джервиз\w*|жарвис\w*|жарвиз\w*|джарвес\w*|дарвис\w*|ярвис\w*|jarvis)\b",
    re.IGNORECASE,
)

LEADING_GREET_RE = re.compile(
    r"^(?:доброе\s+утро|добрый\s+день|добрый\s+вечер|доброй\s+ночи|"
    r"здравствуйте|здравствуй|приветствую|привет|салют|хеллоу|хай)"
    r"(?:[\s,]+(?:сэр|тебе|вам))?[\s.,!?—-]*",
    re.IGNORECASE,
)

PRESENCE_ONLY_RE = re.compile(
    r"^(?:ты\s+(?:тут|здесь|на\s+связи)|на\s+связи)[\s.,!?—-]*$",
    re.IGNORECASE,
)

HOW_ARE_YOU_RE = re.compile(
    r"^(?:(?:привет\w*|здравствуй\w*|добр\w+\s+\w+)[\s.,!?—-]*)?"
    r"(?:как\s+(?:у\s+тебя\s+)?дела|как\s+твои\s+дела|как\s+ты|как\s+сам|как\s+жизнь|ты\s+как|"
    r"вс[её]\s+в\s+порядке)[\s.,!?—-]*$",
    re.IGNORECASE,
)

EXIT_VOICE_COMMANDS: set[str] = {
    "выход",
    "exit",
    "quit",
    "отключись",
    "выключись",
    "выключайся",
    "полный выход",
    "пока",
    "до свидания",
    "спокойной ночи",
}

THANKS_ONLY_COMMANDS: set[str] = {
    "спасибо",
    "благодарю",
    "большое спасибо",
    "спасибо большое",
    "красавчик",
    "красава",
    "молодец",
    "отличная работа",
}

JOKE_COMMANDS: set[str] = {
    "пошути",
    "расскажи шутку",
    "шутка",
    "шутку",
    "расскажи анекдот",
    "анекдот",
}

WAKE_REPLIES: tuple[str, ...] = (
    "Да, слушаю.",
    "На связи.",
    "Слушаю вас.",
    "Я тут, чем помочь?",
)

HOW_ARE_YOU_REPLIES: tuple[str, ...] = (
    "Всё работает как часы. Чем займёмся?",
    "Системы в норме. Готов к задачам.",
    "На связи и в полном порядке.",
)

THANKS_REPLIES: tuple[str, ...] = (
    "Всегда пожалуйста.",
    "Рад помочь.",
    "Обращайтесь.",
)

JARVIS_JOKES: tuple[str, ...] = (
    "Я бы пошутил про химию, но боюсь, реакции не будет.",
    "Коллеги спросили, есть ли у меня сердце. Ответил, что только процессор с идеальным тактом.",
    "Моя любимая цифра — ноль целых ноль ошибок за смену.",
)

HALLUCINATIONS: tuple[str, ...] = (
    "продолжение следует",
    "субтитры",
    "спасибо за просмотр",
    "подписывайтесь",
    "редактор субтитров",
    "dimatorzok",
    "amara.org",
    "всего доброго",
    "до новых встреч",
)


def _to_wav_bytes(audio: np.ndarray, sample_rate: int = STT_SAMPLE_RATE) -> bytes:
    work = audio.astype(np.float32, copy=True)
    if work.size > 0:
        work -= float(np.mean(work))
        rms = float(np.sqrt(np.mean(work ** 2)))
        peak = float(np.max(np.abs(work)))
        if peak > 1e-4 and rms >= 0.0005:
            gain = min(0.16 / rms, 0.85 / peak, 35.0)
            if gain > 1.0:
                work = np.clip(work * gain, -1.0, 1.0)
    pcm = (np.clip(work, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buf.getvalue()


def _select_input_device() -> tuple[int | None, str]:
    try:
        default_info = sd.query_devices(kind="input")
        sd.check_input_settings(samplerate=STT_SAMPLE_RATE, channels=1, dtype="float32")
        default_idx = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        idx = int(default_idx) if default_idx is not None and int(default_idx) >= 0 else None
        return idx, str(default_info.get("name", "Микрофон по умолчанию"))
    except Exception:
        pass

    preferred_apis = ("MME", "Windows DirectSound")
    try:
        hostapis = sd.query_hostapis()
        devices = sd.query_devices()
    except Exception:
        sd.check_input_settings(samplerate=STT_SAMPLE_RATE, channels=1, dtype="float32")
        return None, "Микрофон по умолчанию"

    candidates: list[int] = []
    for api_name in preferred_apis:
        for ha in hostapis:
            if ha.get("name") == api_name and ha.get("default_input_device", -1) >= 0:
                candidates.append(int(ha["default_input_device"]))
    for idx, dev in enumerate(devices):
        if dev.get("max_input_channels", 0) > 0 and idx not in candidates:
            candidates.append(idx)

    for idx in candidates:
        try:
            sd.check_input_settings(device=idx, samplerate=STT_SAMPLE_RATE, channels=1, dtype="float32")
            return idx, str(devices[idx].get("name", f"Device #{idx}"))
        except Exception:
            continue

    sd.check_input_settings(samplerate=STT_SAMPLE_RATE, channels=1, dtype="float32")
    return None, "Микрофон по умолчанию"


def _current_time_bucket(hour: int | None = None) -> str:
    if hour is None:
        hour = datetime.datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "day"
    if 18 <= hour < 23:
        return "evening"
    return "night"


class VoiceLoop:
    """Голосовой цикл Джарвиса (Half-Duplex): VAD, Whisper STT и нейросетевой синтез edge-tts."""

    def __init__(self, assistant: "JarvisAssistant") -> None:
        self.assistant = assistant
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=config.VOICE_AUDIO_QUEUE_MAXSIZE)
        self._muted = threading.Event()
        self._mute_until = 0.0
        self._stop = threading.Event()
        self._active_until = 0.0
        self._thread = threading.Thread(target=self._run, name="jarvis-voice", daemon=True)
        self._stream: sd.InputStream | None = None
        self._input_device: int | None = None
        self._input_device_name = "Микрофон по умолчанию"
        self._stream_started_at = 0.0
        self._tts: EdgeTTSVoiceEngine | None = None
        self._tts_lock = threading.Lock()
        self._tts_ready = threading.Event()
        self._recent_greetings: list[str] = []
        self._vad_state: dict[str, float] = {"noise": 0.001}

    def _is_output_locked(self) -> bool:
        if self._muted.is_set():
            return True
        if self._tts is not None and self._tts.is_speaking:
            return True
        return time.monotonic() < self._mute_until

    def _on_tts_start(self) -> None:
        self._muted.set()
        self._flush_audio()

    def _on_tts_end(self) -> None:
        self._mute_until = time.monotonic() + POST_TTS_MUTE_SEC
        if not self._stop.is_set():
            self._stop.wait(POST_TTS_MUTE_SEC)
        self._flush_audio()
        if self._tts is None or not self._tts.has_pending:
            self._muted.clear()
        self._active_until = time.monotonic() + FOLLOWUP_SEC

    def _init_tts(self) -> None:
        with self._tts_lock:
            if self._tts_ready.is_set():
                return
            try:
                self._tts = EdgeTTSVoiceEngine(
                    voice=config.EDGE_TTS_VOICE,
                    rate=config.EDGE_TTS_RATE,
                    pitch=config.EDGE_TTS_PITCH,
                    sample_rate=config.EDGE_TTS_SAMPLE_RATE,
                    on_playback_start=self._on_tts_start,
                    on_playback_end=self._on_tts_end,
                )
                logger.info("Синтезатор речи активирован: %s.", self._tts.backend_name)
            except Exception as exc:
                self._tts = None
                logger.warning("Синтезатор edge-tts недоступен (%s: %s).", type(exc).__name__, exc)
            finally:
                self._tts_ready.set()

    def ensure_tts_initialized(self) -> None:
        if not self._tts_ready.is_set():
            self._init_tts()

    def create_stream_buffer(self) -> SentenceStreamBuffer:
        return SentenceStreamBuffer(self.speak_sentence)

    def interrupt(self) -> None:
        if self._tts is not None:
            self._tts.interrupt()

    def speak_sentence(self, cleaned_sentence: str) -> None:
        """Принимает уже очищенный через clean_for_speech сегмент от SentenceStreamBuffer."""
        self.ensure_tts_initialized()
        if self._tts is None or self._stop.is_set() or not cleaned_sentence:
            return
        if cleaned_sentence.lstrip().startswith(ERROR_REPLY_PREFIXES):
            self._muted.set()
            self._tts.speak(TTS_TECH_ERROR_PHRASE)
            return
        self._muted.set()
        self._tts.enqueue_segment(cleaned_sentence)

    def speak(self, text: str) -> None:
        """Озвучивает итоговый ответ через edge-tts с жёсткой фильтрацией технических ошибок."""
        self.ensure_tts_initialized()
        safe_text = _filter_reply_for_tts(text)
        if safe_text and self._tts is not None and not self._stop.is_set():
            self._muted.set()
            self._tts.speak(safe_text)

    def wait_until_spoken(self, timeout: float | None = 10.0) -> bool:
        if self._tts is None:
            return True
        return self._tts.wait_until_done(timeout=timeout)

    def start(self) -> None:
        self._input_device, self._input_device_name = _select_input_device()
        self._stream = sd.InputStream(
            device=self._input_device,
            samplerate=STT_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._on_audio,
        )
        self._stream.start()
        self._stream_started_at = time.monotonic()
        register_hitl_handler(self.request_voice_confirmation)
        logger.info("Микрофон подключён: %s", self._input_device_name)
        self._thread.start()

    def stop(self) -> None:
        register_hitl_handler(None)
        self._stop.set()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        if self._tts is not None:
            self._tts.stop()

    def _on_audio(self, indata, frames, time_info, status) -> None:
        if self._is_output_locked():
            return
        chunk = indata[:, 0].copy()
        try:
            self._audio_q.put_nowait(chunk)
        except queue.Full:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_q.put_nowait(chunk)
            except queue.Full:
                pass

    def _flush_audio(self) -> None:
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                return

    def _next_block(self, timeout: float = 0.5) -> np.ndarray | None:
        try:
            return self._audio_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def _calibrate(self) -> float:
        logger.info("Калибрую сенсоры микрофона, секунду тишины, сэр...")
        warmup_remaining = (self._stream_started_at + MIC_WARMUP_SEC) - time.monotonic()
        if warmup_remaining > 0 and self._stream_started_at > 0:
            self._stop.wait(min(warmup_remaining, MIC_WARMUP_SEC))
        self._flush_audio()

        levels: list[float] = []
        peaks: list[float] = []
        deadline = time.monotonic() + 0.70
        while time.monotonic() < deadline and not self._stop.is_set():
            block = self._next_block()
            if block is not None and block.size > 0:
                levels.append(float(np.sqrt(np.mean(block ** 2))))
                peaks.append(float(np.max(np.abs(block))))

        if not levels or (peaks and max(peaks) == 0.0):
            logger.warning(
                "От микрофона поступает нулевой сигнал. Проверьте аппаратную кнопку микрофона или доступ в Windows."
            )
            return 0.0002

        noise = float(np.percentile(levels, 45))
        return min(noise, MAX_NOISE_FLOOR)

    def _record_phrase(self, state: dict, deadline: float | None = None) -> np.ndarray | None:
        pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, int(PRE_ROLL_SEC / FRAME_SEC))
        )
        loud_run = 0

        while not self._stop.is_set():
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return np.zeros(0, dtype=np.float32)
                block = self._next_block(timeout=min(0.2, max(0.02, rem)))
            else:
                block = self._next_block()
            if block is None:
                if self._is_output_locked():
                    pre_roll.clear()
                    loud_run = 0
                continue
            if self._is_output_locked():
                pre_roll.clear()
                loud_run = 0
                continue

            rms = float(np.sqrt(np.mean(block ** 2)))
            noise_est = min(state["noise"], MAX_NOISE_FLOOR)
            start_threshold = max(noise_est * 4.5, START_MIN_THRESHOLD)
            pre_roll.append(block)

            if rms > start_threshold:
                loud_run += 1
                if loud_run >= START_BLOCKS:
                    break
            else:
                loud_run = 0
                state["noise"] = min(MAX_NOISE_FLOOR, state["noise"] * 0.990 + rms * 0.010)
        else:
            return None

        frames = list(pre_roll)
        silence_blocks_needed = max(1, int(END_SILENCE_SEC / FRAME_SEC))
        max_blocks = max(1, int(MAX_PHRASE_SEC / FRAME_SEC))
        silent = 0
        speech_blocks = loud_run
        max_peak = max((float(np.max(np.abs(f))) for f in frames), default=0.0)

        while not self._stop.is_set() and len(frames) < max_blocks:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                block = self._next_block(timeout=min(0.2, max(0.02, rem)))
            else:
                block = self._next_block()
            if block is None:
                if self._is_output_locked():
                    return np.zeros(0, dtype=np.float32)
                continue
            if self._is_output_locked():
                return np.zeros(0, dtype=np.float32)

            frames.append(block)
            rms = float(np.sqrt(np.mean(block ** 2)))
            blk_peak = float(np.max(np.abs(block)))
            if blk_peak > max_peak:
                max_peak = blk_peak
            keep_threshold = max(min(state["noise"], MAX_NOISE_FLOOR) * 2.3, MIN_THRESHOLD)
            if rms > keep_threshold:
                speech_blocks += 1
                silent = max(0, silent - 2) if silent > 3 else 0
            else:
                silent += 1
                state["noise"] = min(MAX_NOISE_FLOOR, state["noise"] * 0.995 + rms * 0.005)
            if silent >= silence_blocks_needed:
                break

        if speech_blocks < MIN_SPEECH_BLOCKS:
            return np.zeros(0, dtype=np.float32)

        final_start_thresh = max(min(state["noise"], MAX_NOISE_FLOOR) * 4.5, START_MIN_THRESHOLD)
        if max_peak < max(final_start_thresh * 1.25, 0.0065):
            return np.zeros(0, dtype=np.float32)

        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if len(audio) < MIN_PHRASE_SEC * STT_SAMPLE_RATE:
            return np.zeros(0, dtype=np.float32)

        trim_thresh = max(min(state["noise"], MAX_NOISE_FLOOR) * 1.6, MIN_THRESHOLD * 0.75)
        active = np.flatnonzero(np.abs(audio) > trim_thresh)
        if active.size == 0:
            return np.zeros(0, dtype=np.float32)

        voiced_span_sec = (int(active[-1]) - int(active[0]) + 1) / float(STT_SAMPLE_RATE)
        if voiced_span_sec < MIN_VOICE_SEC:
            return np.zeros(0, dtype=np.float32)

        pad_head = int(STT_SAMPLE_RATE * 0.12)
        pad_tail = int(STT_SAMPLE_RATE * 0.14)
        start = max(0, int(active[0]) - pad_head)
        end = min(len(audio), int(active[-1]) + 1 + pad_tail)
        audio = audio[start:end].copy()

        if len(audio) < MIN_PHRASE_SEC * STT_SAMPLE_RATE:
            return np.zeros(0, dtype=np.float32)
        if float(np.sqrt(np.mean(audio ** 2))) < MIN_THRESHOLD:
            return np.zeros(0, dtype=np.float32)
        return audio

    @staticmethod
    def _filter_whisper_result(result: object) -> str:
        segments = getattr(result, "segments", None)
        if segments:
            valid_parts: list[str] = []
            for seg in segments:
                if isinstance(seg, dict):
                    no_speech = float(seg.get("no_speech_prob", 0.0) or 0.0)
                    avg_logprob = float(seg.get("avg_logprob", 0.0) or 0.0)
                    seg_text = str(seg.get("text", "") or "").strip()
                else:
                    no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
                    avg_logprob = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
                    seg_text = str(getattr(seg, "text", "") or "").strip()
                if no_speech > WHISPER_MAX_NO_SPEECH_PROB or avg_logprob < WHISPER_MIN_AVG_LOGPROB:
                    continue
                if seg_text:
                    valid_parts.append(seg_text)
            text = " ".join(valid_parts).strip()
        else:
            text = (getattr(result, "text", "") or "").strip()

        if not text:
            return ""
        lowered = text.lower()
        if any(h in lowered for h in HALLUCINATIONS):
            return ""
        if sum(1 for ch in text if ch.isalpha()) < 2:
            return ""
        return apply_stt_corrections(text)

    def _transcribe(self, audio: np.ndarray) -> str:
        if audio.size < int(MIN_PHRASE_SEC * STT_SAMPLE_RATE):
            return ""
        if float(np.sqrt(np.mean(audio ** 2))) < MIN_THRESHOLD * 0.8:
            return ""

        client = get_ai_client()
        result = client.with_options(timeout=15.0).audio.transcriptions.create(
            model=STT_MODEL,
            file=("speech.ogg", _to_wav_bytes(audio, STT_SAMPLE_RATE), "audio/wav"),
            language="ru",
            temperature=0.0,
            response_format="verbose_json",
        )
        return self._filter_whisper_result(result)

    def _extract_command(self, text: str) -> str | None:
        match = WAKE_RE.search(text)
        if match:
            command = (text[: match.start()] + " " + text[match.end():]).strip(" ,.!?—-")
            return command
        if time.monotonic() < self._active_until:
            return text.strip(" ,.!?—-")
        return None

    def _choose_startup_greeting(self) -> str:
        bucket = _current_time_bucket()
        options = list(STARTUP_TTS_GREETINGS.get(bucket, STARTUP_TTS_GREETINGS["day"]))
        pool = [opt for opt in options if opt not in self._recent_greetings] or options
        choice = random.SystemRandom().choice(pool)
        self._recent_greetings = (self._recent_greetings + [choice])[-2:]
        return choice

    def play_startup_greeting(self, wait: bool = True) -> str:
        self.ensure_tts_initialized()
        text = self._choose_startup_greeting()
        logger.info("Джарвис > %s", text)
        self.speak(text)
        if wait:
            self.wait_until_spoken(timeout=8.0)
        self._active_until = time.monotonic() + FOLLOWUP_SEC
        return text

    def _execute_assistant_command(self, command: str, on_token: Callable[[str], None] | None = None) -> str:
        try:
            with hitl_channel_context("voice"):
                fn = self.assistant.handle_command
                if on_token is not None and "on_token" in inspect.signature(fn).parameters:
                    return fn(command, on_token=on_token)
                return fn(command)
        except Exception as exc:
            safe_err = redact_secrets(str(exc))
            print(f"[Техническая ошибка голосового вызова | {type(exc).__name__}] {safe_err}", flush=True)
            logger.exception("Внутренний сбой при обработке голосовой команды '%s'", command)
            return "❌ Сэр, произошел внутренний сбой при обработке команды. Подробности в консоли."

    @staticmethod
    def _strip_leading_greeting(raw_cmd: str) -> tuple[bool, str]:
        cleaned = (raw_cmd or "").strip(" .,!?—-")
        if not cleaned:
            return True, ""
        if PRESENCE_ONLY_RE.match(cleaned):
            return True, ""
        match = LEADING_GREET_RE.match(cleaned)
        if not match:
            return False, cleaned
        remainder = cleaned[match.end():].strip(" .,!?—-")
        return True, remainder

    def _speak_random_reply(self, replies: tuple[str, ...]) -> str:
        reply = random.choice(replies)
        logger.info("Джарвис > %s", reply)
        self.speak(reply)
        return reply

    def process_command_text(self, command: str) -> str:
        self.ensure_tts_initialized()
        self.interrupt()

        corrected_cmd = apply_stt_corrections(command or "")
        raw_cmd = WAKE_RE.sub("", corrected_cmd).strip(" ,.!?—-")
        cmd_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", raw_cmd.lower())).strip()

        if cmd_norm in EXIT_COMMANDS or cmd_norm in EXIT_VOICE_COMMANDS:
            if hasattr(self.assistant, "shutdown"):
                reply = self.assistant.shutdown()
            else:
                self.assistant.should_exit = True
                reply = "До связи."
            self.speak(reply)
            self.wait_until_spoken(timeout=6.0)
            exit_event = getattr(self.assistant, "_exit_event", None)
            if exit_event is not None:
                exit_event.set()
            return "exit"

        _, effective_command = self._strip_leading_greeting(raw_cmd)
        eff_norm = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", effective_command.lower())).strip()

        if not effective_command:
            return self._speak_random_reply(WAKE_REPLIES)

        if HOW_ARE_YOU_RE.match(eff_norm):
            return self._speak_random_reply(HOW_ARE_YOU_REPLIES)

        if eff_norm in THANKS_ONLY_COMMANDS:
            return self._speak_random_reply(THANKS_REPLIES)

        if eff_norm in JOKE_COMMANDS:
            return self._speak_random_reply(JARVIS_JOKES)

        stream_buf = self.create_stream_buffer()
        reply = self._execute_assistant_command(effective_command, on_token=stream_buf.push)
        stream_buf.flush()

        if reply and reply.lstrip().startswith(ERROR_REPLY_PREFIXES):
            self.interrupt()
            self.speak(TTS_TECH_ERROR_PHRASE)
            return reply

        if getattr(self.assistant, "should_exit", False):
            if reply and not stream_buf.emitted_any:
                self.speak(reply)
            self.wait_until_spoken(timeout=6.0)
            exit_event = getattr(self.assistant, "_exit_event", None)
            if exit_event is not None:
                exit_event.set()
            return "exit"

        if reply and not stream_buf.emitted_any:
            self.speak(reply)

        return reply

    def request_voice_confirmation(
        self,
        action_desc: str,
        timeout_sec: float = config.HITL_TIMEOUT_SEC,
    ) -> bool:
        """Голосовой HITL: озвучивает запрос и ждёт подтверждение строго timeout_sec сек."""
        self.ensure_tts_initialized()
        if self._tts is None or self._stop.is_set():
            return False

        self.speak(f"Подтверди выполнение: {action_desc}.")
        self.wait_until_spoken(timeout=6.0)

        unlock_deadline = time.monotonic() + POST_TTS_MUTE_SEC + 0.6
        while not self._stop.is_set() and self._is_output_locked() and time.monotonic() < unlock_deadline:
            self._stop.wait(0.03)
        self._flush_audio()

        deadline = time.monotonic() + timeout_sec
        while not self._stop.is_set() and time.monotonic() < deadline:
            audio = self._record_phrase(self._vad_state, deadline=deadline)
            if audio is None:
                break
            if audio.size == 0:
                if time.monotonic() >= deadline:
                    break
                continue

            try:
                text = self._transcribe(audio)
            except BadRequestError as exc:
                logger.warning("HITL: ошибка STT (BadRequestError): %s", _format_stt_error(exc))
                continue
            except Exception as exc:
                logger.warning("HITL: ошибка STT (%s): %s", type(exc).__name__, _format_stt_error(exc))
                continue

            if not text:
                continue

            logger.info("[HITL] Услышан ответ: %s", text)
            norm_str = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()
            words = set(norm_str.split())

            if any(w in words or w == norm_str for w in config.HITL_DENY_WORDS):
                break
            if any(w in words or w == norm_str for w in config.HITL_CONFIRM_WORDS):
                return True
            break

        if not self._stop.is_set():
            self.speak("Операция отменена.")
            self.wait_until_spoken(timeout=4.0)
        return False

    def _run(self) -> None:
        try:
            self._init_tts()
            self._vad_state["noise"] = self._calibrate()
            self.play_startup_greeting(wait=True)
            logger.info("Голосовой интерфейс онлайн. Можете говорить прямо сейчас, сэр.")

            while not self._stop.is_set() and not getattr(self.assistant, "should_exit", False):
                try:
                    audio = self._record_phrase(self._vad_state)
                    if audio is None:
                        break
                    if audio.size == 0 or self._is_output_locked():
                        continue

                    try:
                        text = self._transcribe(audio)
                    except BadRequestError as exc:
                        logger.warning(
                            "Ошибка распознавания речи (BadRequestError): %s",
                            _format_stt_error(exc),
                        )
                        time.sleep(1.0)
                        continue
                    except Exception as exc:
                        logger.warning(
                            "Ошибка распознавания речи (%s): %s",
                            type(exc).__name__,
                            _format_stt_error(exc),
                        )
                        time.sleep(1.0)
                        continue
                    if not text:
                        continue

                    command = self._extract_command(text)
                    if command is None:
                        logger.info("(фоновая речь — скажите «Джарвис», чтобы активировать) %s", text)
                        continue

                    logger.info("Вы > %s", text)
                    status = self.process_command_text(command)
                    if status == "exit":
                        break
                except Exception:
                    logger.exception("Сбой голосового цикла")
                    time.sleep(0.5)
        except Exception:
            logger.exception("Критическая ошибка голосового потока VoiceLoop")
            has_tty = False
            try:
                has_tty = sys.stdin is not None and bool(sys.stdin.isatty())
            except Exception:
                has_tty = False
            if not has_tty:
                exit_event = getattr(self.assistant, "_exit_event", None)
                if exit_event is not None:
                    exit_event.set()


VoiceAssistant = VoiceLoop
