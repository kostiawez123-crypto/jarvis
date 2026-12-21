from __future__ import annotations

import collections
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
from openai import APIConnectionError, APITimeoutError, BadRequestError, RateLimitError

import barge_in
import config
import events
from health import AI, MIC, NETWORK, SPEECH, STT, health
from brain import EXIT_COMMANDS, get_ai_client, warm_up_connection
from logger import get_logger
from security import hitl_channel_context, register_hitl_handler
from speech_phrases import (
    CANCELLED_PHRASE,
    ERROR_REPLY_PREFIXES,
    EXIT_VOICE_COMMANDS,
    PRECACHE_PHRASES,
    SOFT_EXIT_VOICE_COMMANDS,
    TTS_TECH_ERROR_PHRASE,
    WAKE_REPLIES,
    choose_startup_greeting,
    filter_reply_for_tts,
    normalize_phrase,
    quick_replies_for,
    strip_leading_greeting,
)
from tts_cache import PhraseCache
from voice_engine import CODE_ON_SCREEN_PHRASE, SentenceStreamBuffer, VoiceEngine
from voice_settings import VoiceSettings, parse_voice_command
import local_stt
import mic_cleanup
import piper_tts
import vad
from piper_tts import PiperSpeech
from windows_tts import WindowsSpeech

if TYPE_CHECKING:
    from core import JarvisCore as JarvisAssistant

logger = get_logger(__name__)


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
# С Silero конец фразы виден надёжнее (шум не тянет запись), поэтому ждём тишину короче
END_SILENCE_SEC_VAD = 0.55
MIN_VOICE_SEC = 0.50
MIN_SPEECH_BLOCKS = math.ceil(MIN_VOICE_SEC / FRAME_SEC)
MIN_PHRASE_SEC = 0.50
MAX_PHRASE_SEC = 12.0
MIN_THRESHOLD = 0.0025
START_MIN_THRESHOLD = 0.0045
MAX_NOISE_FLOOR = 0.008
MIC_WARMUP_SEC = 0.55
POST_TTS_MUTE_SEC = 0.30
# Перебивание: голос поверх речи Джарвиса должен звучать дольше (меньше ложных срабатываний),
# а фраза-перебивка короче обычной команды
BARGE_IN_START_BLOCKS = 6
BARGE_IN_MAX_PHRASE_SEC = 8.0
# С нейросетью Silero (vad.py) шум отсекает она, поэтому порог громкости мягче:
# тихая речь записывается, а громкий вентилятор — нет
VAD_START_NOISE_FACTOR = 2.5
VAD_START_MIN_THRESHOLD = 0.003
VAD_KEEP_MIN_THRESHOLD = MIN_THRESHOLD * 0.5
VAD_MIN_PEAK = 0.0045

WHISPER_MAX_NO_SPEECH_PROB = 0.45
WHISPER_MIN_AVG_LOGPROB = -0.80

STT_ERROR_BACKOFF_START_SEC = 1.0
STT_ERROR_BACKOFF_MAX_SEC = 8.0
STT_RATE_LIMIT_WAIT_SEC = 5.0

FOLLOWUP_SEC = config.VOICE_FOLLOWUP_SEC
STT_MODEL = config.STT_MODEL_ID

WAKE_RE = re.compile(
    r"\b(джарвис\w*|джарвиз\w*|джервис\w*|джервиз\w*|джорвис\w*|джорвиз\w*|джавис\w*|джарвес\w*|"
    r"жарвис\w*|жарвиз\w*|чарвис\w*|дарвис\w*|ярвис\w*|jarvis|jarvys|jervis|javis)\b",
    re.IGNORECASE,
)

# Фразы, которые Whisper «придумывает» на тишине и шуме (из субтитров YouTube, на которых он учился).
# Маркеры отбрасывают фразу, если встречаются в ней где угодно: в живой речи их не бывает.
HALLUCINATION_MARKERS: tuple[str, ...] = (
    "редактор субтитров",
    "субтитры сделал",
    "субтитры создавал",
    "субтитры подготовил",
    "dimatorzok",
    "amara.org",
    "подписывайтесь на канал",
    "спасибо за просмотр",
)
# Эти фразы отбрасываются, только если кроме них ничего не распознано:
# «включи субтитры» или «всего доброго, Джарвис» — это живые команды.
HALLUCINATION_EXACT: frozenset[str] = frozenset({
    "продолжение следует",
    "субтитры",
    "подписывайтесь",
    "всего доброго",
    "до новых встреч",
})


def is_hallucination(text: str) -> bool:
    lowered = (text or "").lower()
    if any(marker in lowered for marker in HALLUCINATION_MARKERS):
        return True
    norm = normalize_phrase(text)
    if norm in HALLUCINATION_EXACT:
        return True
    prompt_norm = normalize_phrase(config.STT_PROMPT)
    if not prompt_norm or not norm:
        return False
    # Whisper на шуме повторяет подсказку целиком или её кусок («Джарвис, Чадыр-Лунга»).
    # Одно слово «Джарвис» — это живое обращение, его не трогаем.
    return norm == prompt_norm or (len(norm.split()) >= 2 and f" {norm} " in f" {prompt_norm} ")


# Ослышки, которых нет в WAKE_RE («Джарес», «Джарлис» — так слышит модель на компьютере):
# слово похоже на «джарвис» с точностью до двух букв и начинается так же
_WORD_RE = re.compile(r"[а-яёa-z]+", re.IGNORECASE)
_WAKE_TARGET = "джарвис"
_WAKE_FUZZY_PREFIXES = ("дж", "жар", "чар")
_WAKE_FUZZY_MAX_DISTANCE = 2


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _is_misheard_wake(word: str) -> bool:
    w = word.lower().replace("ё", "е")
    if not 5 <= len(w) <= 9 or not w.startswith(_WAKE_FUZZY_PREFIXES):
        return False
    return _edit_distance(w, _WAKE_TARGET) <= _WAKE_FUZZY_MAX_DISTANCE


def normalize_wake_word(text: str) -> str:
    """«Джарес, который час» -> «Джарвис, который час»: похожие ослышки заменяются на имя."""
    if not text:
        return text or ""
    return _WORD_RE.sub(lambda m: "Джарвис" if _is_misheard_wake(m.group(0)) else m.group(0), text)


def extract_wake_command(text: str) -> tuple[bool, str]:
    """Ищет слово «Джарвис» (и его ослышки). Возвращает (было_обращение, текст_без_обращения)."""
    text = normalize_wake_word(text or "")
    if not WAKE_RE.search(text):
        return False, (text or "").strip(" ,.!?—-")
    command = re.sub(rf"[\s,.!?—-]*(?:{WAKE_RE.pattern})[\s,.!?—-]*", " ", text, flags=re.IGNORECASE)
    command = command.strip(" ,.!?—-")
    return True, re.sub(r"\s+", " ", command)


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


def _check_input(device: int | None) -> None:
    sd.check_input_settings(device=device, samplerate=STT_SAMPLE_RATE, channels=1, dtype="float32")


def _select_input_device() -> tuple[int | None, str]:
    try:
        devices = sd.query_devices()
    except Exception:
        devices = []

    wanted = (config.VOICE_INPUT_DEVICE or "").strip().lower()
    if wanted:
        for idx, dev in enumerate(devices):
            name = str(dev.get("name", ""))
            if dev.get("max_input_channels", 0) > 0 and wanted in name.lower():
                try:
                    _check_input(idx)
                    return idx, name
                except Exception:
                    continue
        logger.warning("Микрофон «%s» из config.VOICE_INPUT_DEVICE не найден, беру микрофон по умолчанию.", wanted)

    try:
        default_info = sd.query_devices(kind="input")
        _check_input(None)
        default_idx = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        idx = int(default_idx) if default_idx is not None and int(default_idx) >= 0 else None
        return idx, str(default_info.get("name", "Микрофон по умолчанию"))
    except Exception:
        pass

    preferred_apis = ("MME", "Windows DirectSound")
    try:
        hostapis = sd.query_hostapis()
    except Exception:
        _check_input(None)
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
            _check_input(idx)
            return idx, str(devices[idx].get("name", f"Device #{idx}"))
        except Exception:
            continue

    _check_input(None)
    return None, "Микрофон по умолчанию"


class VoiceLoop:
    """Голосовой цикл Джарвиса: VAD, распознавание (Groq Whisper или на компьютере) и синтез речи."""

    # Подключаются в фоне, когда модели скачаны и загружены; до этого None — работает как раньше
    _vad: vad.SpeechDetector | None = None
    _local_stt: local_stt.LocalRecognizer | None = None

    def __init__(self, assistant: "JarvisAssistant") -> None:
        self.assistant = assistant
        # Блок микрофона и флаг «в этот момент Джарвис говорил» (для перебивания)
        self._audio_q: queue.Queue[tuple[np.ndarray, bool]] = queue.Queue(maxsize=config.VOICE_AUDIO_QUEUE_MAXSIZE)
        self._muted = threading.Event()
        self._mute_until = 0.0
        self._stop = threading.Event()
        self._active_until = 0.0
        self._thread = threading.Thread(target=self._run, name="jarvis-voice", daemon=True)
        self._stream: sd.InputStream | None = None
        self._input_device: int | None = None
        self._input_device_name = "Микрофон по умолчанию"
        self._stream_started_at = 0.0
        self._tts: VoiceEngine | None = None
        self._tts_lock = threading.Lock()
        self._tts_ready = threading.Event()
        self._recent_greetings: list[str] = []
        self._noise_floor = 0.001
        self._stt_backoff_sec = STT_ERROR_BACKOFF_START_SEC
        self._voice_settings = VoiceSettings.load(config.VOICE_SETTINGS_PATH, config.TTS_RATE)
        self._thinking_stop: threading.Event | None = None
        self._spoken = barge_in.SpokenMemory()
        self._speech_levels = barge_in.SpeechLevelGate()
        self._last_phrase_overlapped = False
        self._mic_enabled = threading.Event()
        self._mic_enabled.set()
        self._unsubscribe_timers: Callable[[], None] | None = None
        # Эхоподавление и шумоподавление микрофона (mic_cleanup.py); None — звук идёт как есть
        self._cleaner: mic_cleanup.MicCleaner | None = None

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
        # Вызывается из потока воспроизведения: здесь нельзя спать, иначе следующая фраза
        # ответа начнётся с опозданием. Эхо отсекается через _mute_until в _on_audio.
        self._mute_until = time.monotonic() + POST_TTS_MUTE_SEC
        self._flush_audio()
        if self._tts is None or not self._tts.has_pending:
            self._muted.clear()
            events.activity.set_exclusive("speaking", False)
        self._active_until = time.monotonic() + FOLLOWUP_SEC

    def _init_tts(self) -> None:
        with self._tts_lock:
            if self._tts_ready.is_set():
                return
            try:
                cache = None
                if config.TTS_CACHE_DIR is not None:
                    cache = PhraseCache(config.TTS_CACHE_DIR, max_files=config.TTS_CACHE_MAX_FILES)
                    cache.prune()
                local_voice = None
                if config.TTS_LOCAL_FALLBACK:
                    local_voice = WindowsSpeech.create(config.TTS_LOCAL_VOICE, config.TTS_SAMPLE_RATE)
                piper = None
                if config.TTS_PIPER_VOICE:
                    piper = PiperSpeech.create(config.TTS_PIPER_VOICE, config.TTS_SAMPLE_RATE)
                self._tts = VoiceEngine(
                    rate=self._voice_settings.rate,
                    sample_rate=config.TTS_SAMPLE_RATE,
                    on_playback_start=self._on_tts_start,
                    on_playback_end=self._on_tts_end,
                    cache=cache,
                    volume=self._voice_settings.volume_gain,
                    local_voice=local_voice,
                    piper=piper,
                )
                logger.info(
                    "Синтезатор речи активирован: %s, скорость %s, громкость ×%.2f.",
                    self._tts.backend_name,
                    self._voice_settings.rate,
                    self._voice_settings.volume_gain,
                )
                self._install_piper_if_missing(piper)
                self._connect_cleaner_to_tts()
                health.report(SPEECH, True, self._tts.backend_name)
            except Exception as exc:
                self._tts = None
                logger.warning("Синтезатор речи недоступен (%s: %s).", type(exc).__name__, exc)
                health.report(SPEECH, False, f"синтез речи не запустился: {type(exc).__name__}")
            finally:
                self._tts_ready.set()

    def _install_piper_if_missing(self, piper: PiperSpeech | None) -> None:
        """Первый запуск: голос Piper ещё не скачан — качаем в фоне и подключаем, когда готов."""
        voice = config.TTS_PIPER_VOICE
        if piper is not None or not voice or self._tts is None:
            return
        if not piper_tts.dependencies_available():
            logger.warning(
                "Голос Piper недоступен: не установлены пакеты sherpa-onnx и espeakng-loader "
                "(pip install -r requirements.txt)."
            )
            return
        if piper_tts.is_installed(voice):
            return  # файлы есть, но не загрузились: причина уже в журнале
        piper_tts.install_in_background(voice, config.TTS_SAMPLE_RATE, on_ready=self._tts.attach_piper)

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
        self._muted.set()
        events.activity.set_exclusive("speaking", True)
        if cleaned_sentence.lstrip().startswith(ERROR_REPLY_PREFIXES):
            self._spoken.add(TTS_TECH_ERROR_PHRASE)
            self._tts.speak(TTS_TECH_ERROR_PHRASE)
            return
        self._spoken.add(cleaned_sentence)
        self._tts.enqueue_segment(cleaned_sentence)

    def speak(self, text: str) -> None:
        """Озвучивает итоговый ответ с жёсткой фильтрацией технических ошибок."""
        self.ensure_tts_initialized()
        safe_text = filter_reply_for_tts(text)
        if safe_text and self._tts is not None and not self._stop.is_set():
            self._muted.set()
            events.activity.set_exclusive("speaking", True)
            self._spoken.add(safe_text)
            self._tts.speak(safe_text)

    def _duck(self, on: bool) -> None:
        """Приглушить Джарвиса, пока поверх его речи звучит голос, или вернуть громкость."""
        if self._tts is not None:
            self._tts.duck(config.VOICE_BARGE_IN_DUCK_GAIN if on else 1.0)

    def wait_until_spoken(self, timeout: float | None = 10.0) -> bool:
        if self._tts is None:
            return True
        return self._tts.wait_until_done(timeout=timeout)

    def play_cue(self, name: str) -> None:
        if config.VOICE_CUES_ENABLED and self._tts is not None and not self._stop.is_set():
            self._tts.play_cue(name)

    def _precache_phrases(self) -> None:
        if self._tts is not None:
            self._tts.precache(PRECACHE_PHRASES + (CODE_ON_SCREEN_PHRASE,))

    def _start_thinking_cues(self) -> threading.Event:
        """Сигнал «принял команду», а если ИИ думает долго — тихий «тик» каждые пару секунд.

        Возвращает событие: set() останавливает тиканье (первое предложение ответа,
        конец команды или голосовое подтверждение, во время которого слушаем микрофон).
        """
        stop = threading.Event()
        if not config.VOICE_CUES_ENABLED or self._tts is None:
            stop.set()
            return stop
        self.play_cue("ack")
        self._thinking_stop = stop

        def tick() -> None:
            if stop.wait(config.VOICE_THINKING_CUE_AFTER_SEC):
                return
            while not stop.is_set() and not self._stop.is_set():
                self.play_cue("thinking")
                if stop.wait(config.VOICE_THINKING_CUE_EVERY_SEC):
                    return

        threading.Thread(target=tick, name="jarvis-thinking-cue", daemon=True).start()
        return stop

    def _stop_thinking_cues(self) -> None:
        stop = self._thinking_stop
        if stop is not None:
            stop.set()

    def _change_voice(self, action: str) -> str:
        """«Говори быстрее», «тише» и т. п.: меняет голос сразу и запоминает настройку."""
        settings = self._voice_settings
        old_rate = settings.rate
        changed, reply = settings.apply(action)
        if changed and self._tts is not None:
            self._tts.set_rate(settings.rate)
            self._tts.set_volume(settings.volume_gain)
            if not settings.save(config.VOICE_SETTINGS_PATH):
                logger.warning("Не удалось сохранить настройки голоса в %s.", config.VOICE_SETTINGS_PATH)
            logger.info("Голос: скорость %s, громкость ×%.2f.", settings.rate, settings.volume_gain)
            if settings.rate != old_rate:
                self._precache_phrases()  # готовые фразы — заново, уже с новой скоростью
        events.bus.emit(events.REPLY, text=reply, source="voice")
        self.speak(reply)
        return reply

    @property
    def mic_enabled(self) -> bool:
        return self._mic_enabled.is_set()

    def set_mic_enabled(self, enabled: bool) -> None:
        """Выключенный микрофон не слушает совсем (и слово «Джарвис» тоже). Речь Джарвиса не трогает."""
        if enabled == self._mic_enabled.is_set():
            return
        if enabled:
            self._flush_audio()
            self._mic_enabled.set()
        else:
            self._mic_enabled.clear()
            self._flush_audio()
        events.activity.set_exclusive("mic", enabled)
        logger.info("Микрофон %s.", "включён" if enabled else "выключен")

    def _init_cleaner(self) -> None:
        """Эхоподавление и шумоподавление (config.VOICE_ECHO_CANCELLATION / VOICE_NOISE_SUPPRESSION)."""
        self._cleaner = mic_cleanup.create(
            STT_SAMPLE_RATE,
            config.TTS_SAMPLE_RATE,
            echo_cancellation=config.VOICE_ECHO_CANCELLATION,
            noise_suppression=config.VOICE_NOISE_SUPPRESSION,
        )
        if self._cleaner is not None:
            logger.info("Микрофон очищается: %s (WebRTC).", self._cleaner.description)
        self._connect_cleaner_to_tts()

    def _connect_cleaner_to_tts(self) -> None:
        """Голос Джарвиса уходит в эхоподавление прямо перед выводом в колонки."""
        cleaner, tts = self._cleaner, self._tts
        if cleaner is not None and cleaner.echo_cancellation and tts is not None:
            tts.set_playback_listener(cleaner.push_playback)

    def _set_echo_delay(self) -> None:
        """Подсказка эхоподавлению: задержка ввода микрофона плюс вывода в колонки (дальше оно уточнит само)."""
        if self._cleaner is None or self._stream is None:
            return
        try:
            output = sd.query_devices(kind="output")
            delay = float(self._stream.latency) + float(output["default_high_output_latency"])
        except Exception:
            delay = mic_cleanup.DEFAULT_DELAY_MS / 1000.0
        self._cleaner.set_delay(delay)

    def _init_vad(self) -> None:
        """Нейросеть Silero, отличающая речь от шума (config.VOICE_VAD). Модель при первом запуске качается в фоне."""
        if not config.VOICE_VAD:
            return
        if not vad.dependencies_available():
            logger.warning("Определение речи Silero выключено: не установлен пакет sherpa-onnx. Слушаю по громкости.")
            return
        if vad.is_installed():
            detector = vad.create()
            if detector is not None:
                self._attach_vad(detector)
        else:
            vad.install_in_background(self._attach_vad)

    def _attach_vad(self, detector: vad.SpeechDetector) -> None:
        self._vad = detector
        logger.info("Определение речи Silero включено: шум больше не включает запись.")

    def _vad_heard(self, block: np.ndarray) -> bool:
        """Silero слышит в блоке речь. Без модели — True: решает только громкость, как раньше."""
        detector = self._vad
        if detector is None:
            return True
        try:
            return detector.is_speech(block)
        except Exception:
            logger.exception("Сбой определения речи Silero — дальше слушаю по громкости")
            self._vad = None
            return True

    def _init_local_stt(self) -> None:
        """Распознавание на компьютере (config.STT_LOCAL_MODE). Модель скачивается и загружается в фоне."""
        if local_stt.mode() == local_stt.MODE_OFF:
            return
        if not local_stt.dependencies_available():
            logger.warning("Распознавание на компьютере выключено: не установлен пакет sherpa-onnx.")
            return
        if local_stt.mode() == local_stt.MODE_ALWAYS:
            logger.info("Пока модель распознавания загружается, речь распознаёт Groq.")
        local_stt.load_or_install(self._attach_local_stt)

    def _attach_local_stt(self, recognizer: local_stt.LocalRecognizer) -> None:
        self._local_stt = recognizer
        if local_stt.mode() == local_stt.MODE_ALWAYS:
            logger.info("Речь распознаётся на компьютере: голос больше не уходит в облако.")
            health.report(STT, True, recognizer.name)
        else:
            logger.info("Распознавание на компьютере готово: включится само, если Groq недоступен.")

    def _prefer_local_stt(self) -> bool:
        """Распознавать на компьютере: так настроено или Groq сейчас недоступен (нет сети, ключа, лимита)."""
        if self._local_stt is None:
            return False
        if local_stt.mode() == local_stt.MODE_ALWAYS:
            return True
        status = health.snapshot()
        return status[NETWORK].ok is False or status[AI].ok is False

    def _on_timer_event(self, event: events.Event) -> None:
        """Сработавший таймер или напоминание Джарвис произносит вслух (после текущей фразы)."""
        if event.get("action") != "fired" or self._stop.is_set():
            return
        label = event.get("label") or ""
        if event.get("missed"):
            text = f"Сэр, пока я был выключен, сработало напоминание: {label}."
        elif event.get("kind") == "reminder":
            text = f"Сэр, напоминаю: {label}."
        else:
            text = f"Сэр, время вышло: {label}."
        self.speak(text)

    def start(self) -> None:
        self._input_device, self._input_device_name = _select_input_device()
        if self._cleaner is None:
            self._init_cleaner()
        self._stream = sd.InputStream(
            device=self._input_device,
            samplerate=STT_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._on_audio,
        )
        self._set_echo_delay()
        self._stream.start()
        self._stream_started_at = time.monotonic()
        register_hitl_handler(self.request_voice_confirmation)
        logger.info("Микрофон подключён: %s", self._input_device_name)
        events.activity.set_exclusive("mic", self._mic_enabled.is_set())
        self._unsubscribe_timers = events.bus.subscribe(events.TIMER, self._on_timer_event)
        self._thread.start()

    def stop(self) -> None:
        register_hitl_handler(None)
        if self._unsubscribe_timers is not None:
            self._unsubscribe_timers()
            self._unsubscribe_timers = None
        self._stop.set()
        events.activity.set_exclusive("mic", False)
        events.activity.set_exclusive("speaking", False)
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
        if not self._mic_enabled.is_set():
            return
        speaking = self._is_output_locked()
        cleaner = self._cleaner
        block = cleaner.process(indata[:, 0]) if cleaner is not None else indata[:, 0].copy()
        if speaking and not config.VOICE_BARGE_IN:
            return
        chunk = (block, speaking)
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
        return self._next_tagged_block(timeout)[0]

    def _next_tagged_block(self, timeout: float = 0.5) -> tuple[np.ndarray | None, bool]:
        """Блок микрофона и признак «записан, пока Джарвис говорил»."""
        try:
            return self._audio_q.get(timeout=timeout)
        except queue.Empty:
            return None, False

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
            health.report(MIC, False, "микрофон даёт нулевой сигнал: проверьте кнопку микрофона и доступ в Windows")
            return 0.0002
        health.report(MIC, True, self._input_device_name)

        noise = float(np.percentile(levels, 45))
        return min(noise, MAX_NOISE_FLOOR)

    def _record_phrase(self, deadline: float | None = None, barge_in: bool = False) -> np.ndarray | None:
        """Ждёт начала фразы и записывает её до паузы.

        barge_in=True — слушать и пока Джарвис говорит: порог тогда выше уровня эха,
        Джарвис на время фразы приглушается, а self._last_phrase_overlapped = True
        сообщает, что фраза прозвучала поверх его речи.

        Если подключена нейросеть Silero (self._vad), блок считается речью, только когда он
        похож на голос; порог громкости тогда мягче, а громкий шум без голоса — это тишина.
        """
        self._last_phrase_overlapped = False
        use_vad = self._vad is not None
        if use_vad:
            try:
                self._vad.reset()
            except Exception:
                logger.exception("Сбой определения речи Silero — дальше слушаю по громкости")
                self._vad = None
                use_vad = False
        pre_roll: collections.deque[np.ndarray] = collections.deque(
            maxlen=max(1, int(PRE_ROLL_SEC / FRAME_SEC))
        )
        loud_run = 0
        overlapped = False

        while not self._stop.is_set():
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return np.zeros(0, dtype=np.float32)
                block, during_speech = self._next_tagged_block(timeout=min(0.2, max(0.02, rem)))
            else:
                block, during_speech = self._next_tagged_block()
            speaking = during_speech or self._is_output_locked()
            if speaking and not barge_in:
                pre_roll.clear()
                loud_run = 0
                continue
            if block is None:
                continue

            rms = float(np.sqrt(np.mean(block ** 2)))
            heard = self._vad_heard(block) if use_vad else True
            noise_est = min(self._noise_floor, MAX_NOISE_FLOOR)
            if speaking:
                self._speech_levels.note(rms)
            else:
                self._log_echo_report(noise_est)
            start_threshold = self._start_threshold(noise_est, use_vad and not speaking)
            blocks_needed = START_BLOCKS
            if speaking:
                start_threshold = self._speech_levels.start_threshold(start_threshold)
                blocks_needed = BARGE_IN_START_BLOCKS
            pre_roll.append(block)

            if rms > start_threshold and heard:
                loud_run += 1
                if loud_run >= blocks_needed:
                    overlapped = speaking
                    break
            else:
                loud_run = 0
                if speaking:
                    self._speech_levels.observe(rms)
                else:
                    self._noise_floor = min(MAX_NOISE_FLOOR, self._noise_floor * 0.990 + rms * 0.010)
        else:
            return None

        if overlapped:
            self._duck(True)
        warm_up_connection()  # пока пользователь договаривает, соединение с Groq уже откроется
        frames = list(pre_roll)
        silence_blocks_needed = max(1, round((END_SILENCE_SEC_VAD if use_vad else END_SILENCE_SEC) / FRAME_SEC))
        max_blocks = max(1, int((BARGE_IN_MAX_PHRASE_SEC if overlapped else MAX_PHRASE_SEC) / FRAME_SEC))
        silent = 0
        speech_blocks = loud_run
        max_peak = max((float(np.max(np.abs(f))) for f in frames), default=0.0)

        while not self._stop.is_set() and len(frames) < max_blocks:
            if deadline is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                block, during_speech = self._next_tagged_block(timeout=min(0.2, max(0.02, rem)))
            else:
                block, during_speech = self._next_tagged_block()
            speaking = during_speech or self._is_output_locked()
            if speaking and not barge_in:
                return np.zeros(0, dtype=np.float32)
            if block is None:
                continue

            frames.append(block)
            rms = float(np.sqrt(np.mean(block ** 2)))
            heard = self._vad_heard(block) if use_vad else True
            max_peak = max(max_peak, float(np.max(np.abs(block))))
            keep_threshold = max(min(self._noise_floor, MAX_NOISE_FLOOR) * 2.3, MIN_THRESHOLD)
            if speaking:
                overlapped = True
                keep_threshold = self._speech_levels.keep_threshold(keep_threshold)
            elif use_vad:
                keep_threshold = VAD_KEEP_MIN_THRESHOLD
            if rms > keep_threshold and heard:
                speech_blocks += 1
                silent = max(0, silent - 2) if silent > 3 else 0
            else:
                silent += 1
                if not speaking:
                    self._noise_floor = min(MAX_NOISE_FLOOR, self._noise_floor * 0.995 + rms * 0.005)
            if silent >= silence_blocks_needed:
                break

        self._last_phrase_overlapped = overlapped
        if speech_blocks < MIN_SPEECH_BLOCKS:
            return np.zeros(0, dtype=np.float32)

        noise = min(self._noise_floor, MAX_NOISE_FLOOR)
        final_start_thresh = self._start_threshold(noise, use_vad and not overlapped)
        min_peak = VAD_MIN_PEAK if use_vad and not overlapped else 0.0065
        if max_peak < max(final_start_thresh * 1.25, min_peak):
            return np.zeros(0, dtype=np.float32)

        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        if len(audio) < MIN_PHRASE_SEC * STT_SAMPLE_RATE:
            return np.zeros(0, dtype=np.float32)

        trim_thresh = max(noise * 1.6, MIN_THRESHOLD * 0.75)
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

    def _log_echo_report(self, noise: float) -> None:
        """После ответа: насколько громко было эхо Джарвиса и каким громким нужно было быть, чтобы перебить."""
        report = self._speech_levels.take_report(self._start_threshold(noise, False))
        if report is None or not config.VOICE_TIMING_LOGS:
            return
        echo, threshold, loudest = report
        cleaner = self._cleaner
        cleaning = cleaner.description if cleaner is not None and cleaner.active else "без очистки звука"
        logger.info(
            "[перебивание] эхо Джарвиса в микрофоне %.4f, чтобы перебить, голос громче %.4f "
            "(%d блоков подряд); самый громкий звук за ответ %.4f; %s",
            echo,
            threshold,
            BARGE_IN_START_BLOCKS,
            loudest,
            cleaning,
        )

    @staticmethod
    def _start_threshold(noise: float, with_vad: bool) -> float:
        """Громкость, с которой блок может начать фразу. С Silero ниже: шум отсекает она."""
        if with_vad:
            return max(noise * VAD_START_NOISE_FACTOR, VAD_START_MIN_THRESHOLD)
        return max(noise * 4.5, START_MIN_THRESHOLD)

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
        return VoiceLoop._clean_transcript(text)

    @staticmethod
    def _clean_transcript(text: str) -> str:
        """Пустая строка вместо «галлюцинаций» на шуме и обрывков без букв."""
        text = (text or "").strip()
        if not text or is_hallucination(text):
            return ""
        if sum(1 for ch in text if ch.isalpha()) < 2:
            return ""
        return text

    @staticmethod
    def _too_short_or_quiet(audio: np.ndarray) -> bool:
        if audio.size < int(MIN_PHRASE_SEC * STT_SAMPLE_RATE):
            return True
        return float(np.sqrt(np.mean(audio ** 2))) < MIN_THRESHOLD * 0.8

    def _transcribe_locally(self, audio: np.ndarray, where: str) -> str | None:
        """Распознаёт фразу моделью на компьютере. None — модель дала сбой (он в журнале)."""
        recognizer = self._local_stt
        if recognizer is None:
            return None
        if self._too_short_or_quiet(audio):
            return ""
        started = time.monotonic()
        try:
            text = recognizer.transcribe(audio, STT_SAMPLE_RATE)
        except Exception as exc:
            logger.exception("%s: сбой распознавания на компьютере", where)
            health.report(STT, False, f"распознавание на компьютере: {type(exc).__name__}")
            return None
        if config.VOICE_TIMING_LOGS:
            logger.info(
                "[тайминг] распознавание на компьютере %.1f с речи заняло %d мс",
                audio.size / STT_SAMPLE_RATE,
                (time.monotonic() - started) * 1000,
            )
        health.report(STT, True, recognizer.name)
        return self._clean_transcript(text)

    def _transcribe(self, audio: np.ndarray) -> str:
        if self._too_short_or_quiet(audio):
            return ""

        started = time.monotonic()
        client = get_ai_client()
        request: dict[str, object] = {
            "model": STT_MODEL,
            "file": ("speech.wav", _to_wav_bytes(audio, STT_SAMPLE_RATE), "audio/wav"),
            "language": "ru",
            "temperature": 0.0,
            "response_format": "verbose_json",
        }
        if config.STT_PROMPT:
            request["prompt"] = config.STT_PROMPT
        result = client.with_options(timeout=15.0).audio.transcriptions.create(**request)
        if config.VOICE_TIMING_LOGS:
            logger.info(
                "[тайминг] распознавание %.1f с речи заняло %d мс",
                audio.size / STT_SAMPLE_RATE,
                (time.monotonic() - started) * 1000,
            )
        return self._filter_whisper_result(result)

    def _transcribe_safely(self, audio: np.ndarray, where: str) -> str | None:
        """Распознаёт речь: Groq или модель на компьютере (config.STT_LOCAL_MODE).

        Если Groq не ответил, а модель на компьютере есть, эта же фраза сразу распознаётся
        на компьютере, без паузы; следующие фразы идут туда же, пока проверка связи (health.py)
        не увидит, что Groq снова доступен. Без модели при ошибке — пауза с нарастанием и None.
        """
        if self._prefer_local_stt():
            return self._transcribe_locally(audio, where)
        try:
            text = self._transcribe(audio)
        except Exception as exc:
            local_ready = self._local_stt is not None and not isinstance(exc, BadRequestError)
            self._handle_stt_error(exc, where, wait=not local_ready)
            if local_ready:
                logger.info("%s: Groq недоступен — распознаю на компьютере.", where)
                return self._transcribe_locally(audio, where)
            return None
        health.report_ai_ok()
        health.report(STT, True, "Groq Whisper")
        self._stt_backoff_sec = STT_ERROR_BACKOFF_START_SEC
        return text

    def _handle_stt_error(self, exc: Exception, where: str, wait: bool = True) -> None:
        """Пишет ошибку распознавания в журнал, сообщает статус и (wait=True) выжидает паузу перед следующей попыткой."""
        if isinstance(exc, BadRequestError):
            # Groq не принял этот кусок звука — связь и ключ при этом в порядке
            logger.warning("%s: ошибка STT (BadRequestError): %s", where, _format_stt_error(exc))
            return
        health.report_exception(exc)
        if wait:  # модели на компьютере нет — распознавать нечем, пока Groq не вернётся
            local_note = "" if local_stt.mode() == local_stt.MODE_OFF else ", а модель на компьютере ещё не готова"
            health.report(STT, False, f"Groq не распознаёт речь{local_note}")
        if isinstance(exc, RateLimitError):
            logger.warning("%s: Groq просит подождать (лимит запросов): %s", where, _format_stt_error(exc))
            if wait:
                self._stop.wait(STT_RATE_LIMIT_WAIT_SEC)
            return
        if isinstance(exc, (APIConnectionError, APITimeoutError)):
            if wait:
                logger.warning(
                    "%s: нет связи с Groq (%s), повтор через %.0f с.", where, type(exc).__name__, self._stt_backoff_sec
                )
            else:
                logger.warning("%s: нет связи с Groq (%s).", where, type(exc).__name__)
        else:
            logger.warning("%s: ошибка STT (%s): %s", where, type(exc).__name__, _format_stt_error(exc))
        if not wait:
            return
        self._stop.wait(self._stt_backoff_sec)
        self._stt_backoff_sec = min(self._stt_backoff_sec * 2, STT_ERROR_BACKOFF_MAX_SEC)

    def play_startup_greeting(self, wait: bool = True) -> str:
        self.ensure_tts_initialized()
        text = choose_startup_greeting(self._recent_greetings)
        self._recent_greetings = (self._recent_greetings + [text])[-2:]
        events.bus.emit(events.REPLY, text=text, source="voice")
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
            events.emit_error("Техническая ошибка голосового вызова", exc)
            logger.exception("Внутренний сбой при обработке голосовой команды '%s'", command)
            return "❌ Сэр, произошел внутренний сбой при обработке команды. Подробности в консоли."

    def _speak_random_reply(self, replies: tuple[str, ...]) -> str:
        reply = random.choice(replies)
        events.bus.emit(events.REPLY, text=reply, source="voice")
        self.speak(reply)
        return reply

    def _signal_exit(self) -> str:
        self.wait_until_spoken(timeout=6.0)
        exit_event = getattr(self.assistant, "_exit_event", None)
        if exit_event is not None:
            exit_event.set()
        return "exit"

    def process_command_text(self, command: str, addressed_by_name: bool = True) -> str:
        """Выполняет голосовую команду (уже без слова «Джарвис»).

        addressed_by_name=False — фраза пришла в окне после ответа, без обращения по имени.
        """
        self.ensure_tts_initialized()
        self.interrupt()

        raw_cmd = (command or "").strip(" ,.!?—-")
        cmd_norm = normalize_phrase(raw_cmd)

        is_exit = cmd_norm in EXIT_COMMANDS or cmd_norm in EXIT_VOICE_COMMANDS
        if addressed_by_name and cmd_norm in SOFT_EXIT_VOICE_COMMANDS:
            is_exit = True
        if is_exit:
            if hasattr(self.assistant, "shutdown"):
                reply = self.assistant.shutdown()
            else:
                self.assistant.should_exit = True
                reply = "До связи."
            self.speak(reply)
            return self._signal_exit()

        effective_command = strip_leading_greeting(raw_cmd)
        if not effective_command:
            return self._speak_random_reply(WAKE_REPLIES)

        effective_norm = normalize_phrase(effective_command)
        voice_action = parse_voice_command(effective_norm)
        if voice_action is not None:
            return self._change_voice(voice_action)

        quick = quick_replies_for(effective_norm)
        if quick is not None:
            return self._speak_random_reply(quick)

        started = time.monotonic()
        first_sentence_logged = False
        thinking = self._start_thinking_cues()

        def on_sentence(sentence: str) -> None:
            nonlocal first_sentence_logged
            thinking.set()
            if config.VOICE_TIMING_LOGS and not first_sentence_logged:
                first_sentence_logged = True
                logger.info("[тайминг] первое предложение ответа от ИИ через %d мс", (time.monotonic() - started) * 1000)
            self.speak_sentence(sentence)

        stream_buf = SentenceStreamBuffer(on_sentence)
        try:
            reply = self._execute_assistant_command(effective_command, on_token=stream_buf.push)
        finally:
            thinking.set()
        stream_buf.flush()

        if reply and reply.lstrip().startswith(ERROR_REPLY_PREFIXES):
            self.interrupt()
            self.speak(TTS_TECH_ERROR_PHRASE)
            return reply

        if reply and not stream_buf.emitted_any:
            self.speak(reply)

        if getattr(self.assistant, "should_exit", False):
            return self._signal_exit()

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

        self._stop_thinking_cues()  # пока ждём «да/нет», тиканье мешало бы микрофону
        self.speak(f"Подтверди выполнение: {action_desc}.")
        self.wait_until_spoken(timeout=6.0)

        unlock_deadline = time.monotonic() + POST_TTS_MUTE_SEC + 0.6
        while not self._stop.is_set() and self._is_output_locked() and time.monotonic() < unlock_deadline:
            self._stop.wait(0.03)
        self._flush_audio()

        deadline = time.monotonic() + timeout_sec
        while not self._stop.is_set() and time.monotonic() < deadline:
            audio = self._record_phrase(deadline=deadline)
            if audio is None:
                break
            if audio.size == 0:
                if time.monotonic() >= deadline:
                    break
                continue

            text = self._transcribe_safely(audio, "HITL")
            if not text:
                continue

            logger.info("[HITL] Услышан ответ: %s", text)
            norm_str = normalize_phrase(text)
            words = set(norm_str.split())

            if any(w in words or w == norm_str for w in config.HITL_DENY_WORDS):
                break
            if any(w in words or w == norm_str for w in config.HITL_CONFIRM_WORDS):
                return True
            break

        if not self._stop.is_set():
            self.play_cue("cancel")
            self.speak(CANCELLED_PHRASE)
            self.wait_until_spoken(timeout=4.0)
        return False

    @staticmethod
    def _command_after_wake(text: str) -> str:
        """Команда после «Джарвис» в фразе-перебивке: «…градусов. Джарвис, а завтра?» -> «а завтра?»."""
        text = normalize_wake_word(text or "")
        match = WAKE_RE.search(text)
        if match is not None:
            tail = text[match.end():].strip(" ,.!?—-")
            if tail:
                return re.sub(r"\s+", " ", tail)
        return extract_wake_command(text)[1]

    def _handle_overlapped_phrase(self, text: str) -> str | None:
        """Фраза прозвучала, пока Джарвис говорил (перебивание).

        Возвращает статус, если фраза обработана здесь, или None — разобрать её как обычно.
        """
        spoken = self._spoken.words()
        still_speaking = self._tts is not None and self._tts.has_pending
        if not still_speaking:
            # Джарвис договорил, пока звучала фраза: это обычная фраза в окне после ответа,
            # только своё эхо и «стоп» (останавливать уже нечего) пропускаем.
            if barge_in.looks_like_echo(text, spoken):
                logger.info("(эхо собственного голоса, пропускаю) %s", text)
                return "ignored"
            if barge_in.is_stop_request(extract_wake_command(text)[1]):
                logger.info("Вы > %s (Джарвис уже замолчал)", text)
                return "ignored"
            return None

        decision = barge_in.decide(text, spoken, extract_wake_command)
        if decision.action == "ignore":
            logger.info("(не перебиваю: %s) %s", decision.reason, text)
            return "ignored"
        events.bus.emit(events.USER_TEXT, text=text, source="voice", note="перебили")
        self.interrupt()
        if decision.action == "stop":
            self._active_until = time.monotonic() + FOLLOWUP_SEC
            return "stopped"
        return self.process_command_text(self._command_after_wake(text), addressed_by_name=True)

    def _run(self) -> None:
        try:
            self._init_tts()
            self._init_vad()
            self._init_local_stt()
            self._noise_floor = self._calibrate()
            self.play_startup_greeting(wait=True)
            self._precache_phrases()
            logger.info("Голосовой интерфейс онлайн. Можете говорить прямо сейчас, сэр.")

            while not self._stop.is_set() and not getattr(self.assistant, "should_exit", False):
                try:
                    audio = self._record_phrase(barge_in=config.VOICE_BARGE_IN)
                    if audio is None:
                        break
                    overlapped = self._last_phrase_overlapped
                    try:
                        if audio.size == 0 or (self._is_output_locked() and not overlapped):
                            continue

                        text = self._transcribe_safely(audio, "Распознавание речи")
                        if not text:
                            continue

                        if overlapped:
                            status = self._handle_overlapped_phrase(text)
                            if status == "exit":
                                break
                            if status is not None:
                                continue
                    finally:
                        self._duck(False)

                    addressed, command = extract_wake_command(text)
                    if not addressed and time.monotonic() >= self._active_until:
                        logger.info("(фоновая речь — скажите «Джарвис», чтобы активировать) %s", text)
                        continue

                    events.bus.emit(events.USER_TEXT, text=text, source="voice")
                    status = self.process_command_text(command, addressed_by_name=addressed)
                    if status == "exit":
                        break
                except Exception:
                    logger.exception("Сбой голосового цикла")
                    self._stop.wait(0.5)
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
