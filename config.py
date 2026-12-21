from __future__ import annotations

import os
from pathlib import Path

# Корневая директория проекта (строится динамически относительно config.py)
BASE_DIR: Path = Path(__file__).resolve().parent

# Демонстрационный режим: изолирует память в demo_memory.json и блокирует опасные команды питания ПК
DEMO_MODE: bool = False

# Файлы долговременной памяти
MAIN_MEMORY_FILE_PATH: Path = BASE_DIR / "jarvis_memory.json"
DEMO_MEMORY_FILE_PATH: Path = BASE_DIR / "demo_memory.json"
MEMORY_FILE_PATH: Path = DEMO_MEMORY_FILE_PATH if DEMO_MODE else MAIN_MEMORY_FILE_PATH


def get_memory_file_path() -> Path:
    """Возвращает актуальный путь к файлу памяти с учётом флага DEMO_MODE."""
    return DEMO_MEMORY_FILE_PATH if DEMO_MODE else MAIN_MEMORY_FILE_PATH


# Пользователи этого компьютера. Джарвис обращается к ним только по этим полным именам или «сэр».
# Первое имя — профиль по умолчанию.
USER_NAMES: tuple[str, ...] = ("Константин", "Сергей")
# Уменьшительные и разговорные формы имён, которые Джарвису запрещено использовать
USER_NAME_FORBIDDEN_FORMS: tuple[str, ...] = ("Костя", "Костик", "Серёжа", "Серёга", "Серж")


def get_default_user_name() -> str:
    """Возвращает имя профиля по умолчанию с учётом флага DEMO_MODE."""
    return "Гость" if DEMO_MODE else USER_NAMES[0]


# Параметры логирования (RotatingFileHandler)
LOGS_DIR: Path = BASE_DIR / "logs"
LOG_FILE_PATH: Path = LOGS_DIR / "jarvis.log"
CRASH_LOG_PATH: Path = BASE_DIR / "crash.log"
LOG_MAX_BYTES: int = 5 * 1024 * 1024  # 5 МБ
LOG_BACKUP_COUNT: int = 2
LOG_ENCODING: str = "utf-8"
LOG_LEVEL: str = "INFO"

# Синтез речи: скорость по умолчанию (её меняют голосом: «говори быстрее») и частота звука
TTS_RATE: str = "+5%"
TTS_SAMPLE_RATE: int = 24_000
# Сколько кусков ответа синтезировать одновременно (заранее, пока звучит текущий)
TTS_SYNTH_CONCURRENCY: int = 2
# Пауза между предложениями внутри одного ответа, сек
TTS_INTER_SENTENCE_PAUSE_SEC: float = 0.12
# Сколько секунд держать звуковое устройство открытым после фразы. Если ИИ дошлёт следующее
# предложение раньше, оно зазвучит без повторного открытия звуковой карты (это 50–200 мс)
TTS_STREAM_IDLE_CLOSE_SEC: float = 2.0
# Кэш озвученных коротких фраз: звучат мгновенно и без интернета. None — кэш выключен
TTS_CACHE_DIR: Path | None = BASE_DIR / "tts_cache"
TTS_CACHE_MAX_FILES: int = 300
# Основной голос: нейросеть Piper прямо на компьютере, без ключей и интернета (piper_tts.py).
# При первом запуске голос (около 65 МБ) сам скачивается в TTS_VOICES_DIR.
# Русские голоса: ru_RU-ruslan-medium (мужской; набор записей разрешён только для
# некоммерческого использования), ru_RU-dmitri-medium и ru_RU-denis-medium (мужские,
# CC0 — можно где угодно), ru_RU-irina-medium (женский). Пустая строка — Piper выключен,
# тогда говорит голос Windows.
TTS_PIPER_VOICE: str = "ru_RU-ruslan-medium"
TTS_VOICES_DIR: Path = Path(os.environ.get("LOCALAPPDATA") or BASE_DIR) / "Jarvis" / "voices"
# Запасной голос (встроенный синтез Windows): пока Piper не скачан или если он не справился
TTS_LOCAL_FALLBACK: bool = True
TTS_LOCAL_VOICE: str = "Pavel"  # часть имени голоса Windows: "Pavel" (мужской) или "Irina"
# Скорость и громкость, заданные голосом («говори быстрее», «тише»), хранятся здесь
VOICE_SETTINGS_PATH: Path = BASE_DIR / "voice_settings.json"
# Короткие звуковые сигналы: «принял команду» и тихий «тик», пока ИИ думает
VOICE_CUES_ENABLED: bool = True
# Через сколько секунд ожидания ответа ИИ начинать «тикать» и как часто
VOICE_THINKING_CUE_AFTER_SEC: float = 2.0
VOICE_THINKING_CUE_EVERY_SEC: float = 2.5

# Распознавание речи (микрофон и Whisper)
# Часть названия микрофона (например "USB"), None — микрофон Windows по умолчанию
VOICE_INPUT_DEVICE: str | None = None
# Подсказка Whisper: редкие слова, которые он должен узнавать. Без «Джарвис» в подсказке
# Whisper слышал «Джорвис», «Джавис» и т. п. и не откликался. Если на шуме Whisper «выдаёт»
# подсказку целиком или её кусок, voice.is_hallucination это отбрасывает.
STT_PROMPT: str = "Джарвис, Чадыр-Лунга, Гагаузия, Молдова."
# Сколько секунд после ответа Джарвис слушает без слова «Джарвис»
VOICE_FOLLOWUP_SEC: float = 15.0
# Перебивание: пока Джарвис говорит, микрофон слушает. «Джарвис, …» обрывает ответ и выполняет
# новую команду, «стоп» / «хватит» — просто обрывает. False — микрофон глушится, как раньше.
VOICE_BARGE_IN: bool = True
# Громкость Джарвиса (доля от обычной), пока поверх его ответа звучит чей-то голос
VOICE_BARGE_IN_DUCK_GAIN: float = 0.3
# Определение речи нейросетью Silero (vad.py): запись включает голос, а не любой громкий звук
# (вентилятор, клавиатура, музыка, хлопок двери). Модель около 0,6 МБ скачивается сама при
# первом запуске, пока она качается — слушаю по громкости. False — только по громкости, как раньше.
VOICE_VAD: bool = True
# 0..1: выше — строже (меньше ложных срабатываний на шум, но тихую речь издалека можно пропустить)
VAD_THRESHOLD: float = 0.5
VAD_MODELS_DIR: Path = Path(os.environ.get("LOCALAPPDATA") or BASE_DIR) / "Jarvis" / "vad"
# Очистка звука микрофона (mic_cleanup.py) модулем WebRTC из пакета livekit (pip install livekit).
# Эхоподавление вычитает из микрофона голос самого Джарвиса из колонок: перебивать его можно
# без наушников и обычным голосом, а его слова не попадают в распознавание. Шумоподавление
# убирает ровный шум (вентилятор, гул, шипение). Без пакета livekit звук идёт как раньше.
VOICE_ECHO_CANCELLATION: bool = True
VOICE_NOISE_SUPPRESSION: bool = True
# Писать в лог время распознавания, первого звука и пауз между фразами
VOICE_TIMING_LOGS: bool = True

# Параметры LLM / STT API (Groq)
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
LLM_MODEL_ID: str = "openai/gpt-oss-120b"
STT_MODEL_ID: str = "whisper-large-v3-turbo"
# Сколько модель «думает» перед ответом: "low" заметно уменьшает задержку до первого слова
LLM_REASONING_EFFORT: str | None = "low"

# Распознавание речи прямо на компьютере (local_stt.py): модель GigaAM v3, без интернета.
#   "fallback" — обычно распознаёт Groq, а без интернета, при сбое Groq или исчерпанном лимите — компьютер;
#   "always"   — всегда компьютер: голос не уходит в облако (в Groq идёт только текст команды);
#   "off"      — только Groq.
# Модель (около 163 МБ) скачивается сама при первом запуске, в памяти занимает около 300 МБ.
# Пока она качается и загружается, распознаёт Groq — даже в режиме "always".
# По умолчанию "always": на компьютере фраза в 2–4 с распознаётся за 0,1–0,2 с, а через Groq —
# за 0,3–0,5 с плюс скачки при плохой связи; GigaAM к тому же сильнее Whisper на русском.
STT_LOCAL_MODE: str = "always"
STT_LOCAL_MODEL: str = "sherpa-onnx-nemo-ctc-punct-giga-am-v3-russian-2025-12-16"
STT_LOCAL_MODELS_DIR: Path = Path(os.environ.get("LOCALAPPDATA") or BASE_DIR) / "Jarvis" / "asr"
# Потоки процессора для распознавания: 4 вдвое быстрее одного, дальше выигрыша почти нет
STT_LOCAL_THREADS: int = max(1, min(4, (os.cpu_count() or 2) // 2))

# Зрение (vision.py): снимок экрана или кадр с веб-камеры смотрит модель Groq, понимающая
# картинки (основная модель понимает только текст). Снимки на диск не сохраняются.
VISION_MODEL_ID: str = "qwen/qwen3.8-27b"
VISION_MAX_IMAGE_SIDE: int = 1920  # снимок уменьшается до этого размера по длинной стороне
VISION_JPEG_QUALITY: int = 80
VISION_MAX_ANSWER_TOKENS: int = 500
VISION_CAMERA_INDEX: int = 0  # 0 — встроенная камера ноутбука

# Погода: Open-Meteo (без API-ключа). Город по умолчанию — Чадыр-Лунга (Молдова)
OPEN_METEO_FORECAST_URL: str = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_GEOCODING_URL: str = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_DEFAULT_CITY: str = "Чадыр-Лунга"
WEATHER_DEFAULT_COUNTRY: str = "Молдова"
WEATHER_DEFAULT_LAT: float = 46.055
WEATHER_DEFAULT_LON: float = 28.830
WEATHER_HTTP_TIMEOUT_SEC: float = 8.0

# Идентификаторы хранилища секретов в Windows Credential Manager (keyring)
KEYRING_SERVICE_NAME: str = "JarvisAssistant"
KEYRING_GROQ_KEY_NAME: str = "groq_api_key"

# Ограничения буферов для стабильной работы в условиях ограниченной ОЗУ (8 ГБ)
VOICE_AUDIO_QUEUE_MAXSIZE: int = 256

# Таймеры и напоминания (timers.py): хранятся в файле и переживают перезапуск
TIMERS_FILE_PATH: Path = BASE_DIR / ("demo_timers.json" if DEMO_MODE else "jarvis_timers.json")
# Запасное уведомление без интерфейса: системное окно Windows и звуковой сигнал.
# Окно Джарвиса, когда появится, само показывает уведомления — тогда TIMER_SYSTEM_POPUP можно выключить.
TIMER_SYSTEM_POPUP: bool = True
TIMER_BEEP: bool = True

# Заметки и список дел (notes.py)
NOTES_FILE_PATH: Path = BASE_DIR / ("demo_notes.json" if DEMO_MODE else "jarvis_notes.json")

# Папки пользователя, в которых Джарвис ищет и открывает файлы (find_files / open_file).
# За их пределы инструменты с путями не выходят: это проверяет шлюз безопасности.
_HOME: Path = Path.home()
_ONEDRIVE: Path | None = Path(os.environ["OneDrive"]) if os.environ.get("OneDrive") else None
USER_FILE_DIRECTORIES: tuple[Path, ...] = tuple(
    dict.fromkeys(
        [_HOME / name for name in ("Desktop", "Documents", "Downloads", "Pictures", "Music", "Videos")]
        + ([_ONEDRIVE / "Desktop", _ONEDRIVE / "Documents", _ONEDRIVE / "Pictures"] if _ONEDRIVE else [])
    )
)
FILE_SEARCH_MAX_RESULTS: int = 10
FILE_SEARCH_TIME_BUDGET_SEC: float = 4.0

# Проверка связи (health.py): как часто проверять Groq, пока он недоступен, и когда всё в порядке
HEALTH_CHECK_FAILED_EVERY_SEC: float = 30.0
HEALTH_CHECK_OK_EVERY_SEC: float = 300.0

# Настройки шлюза безопасности (Security Gate) и голосового HITL
ALLOWED_DIRECTORIES: tuple[Path, ...] = (BASE_DIR, *USER_FILE_DIRECTORIES)
CONFIRM_APP_CLOSE: bool = False
HITL_TIMEOUT_SEC: float = 8.0
HITL_CONFIRM_WORDS: tuple[str, ...] = (
    "да",
    "подтверждаю",
    "выполняй",
    "разрешаю",
    "подтверди",
    "yes",
    "confirm",
)
HITL_DENY_WORDS: tuple[str, ...] = (
    "нет",
    "отмена",
    "отмени",
    "не надо",
    "стоп",
    "no",
    "cancel",
)

# Критические системные процессы Windows (чёрный список)
BLOCKED_SYSTEM_PROCESSES: frozenset[str] = frozenset({
    "csrss.exe",
    "wininit.exe",
    "lsass.exe",
    "svchost.exe",
    "explorer.exe",
    "winlogon.exe",
    "services.exe",
    "smss.exe",
    "dwm.exe",
    "python.exe",
    "pythonw.exe",
})
