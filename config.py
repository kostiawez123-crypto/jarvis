from __future__ import annotations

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


def get_default_user_name() -> str:
    """Возвращает имя профиля по умолчанию с учётом флага DEMO_MODE."""
    return "Гость" if DEMO_MODE else "Константин"


# Параметры логирования (RotatingFileHandler)
LOGS_DIR: Path = BASE_DIR / "logs"
LOG_FILE_PATH: Path = LOGS_DIR / "jarvis.log"
CRASH_LOG_PATH: Path = BASE_DIR / "crash.log"
LOG_MAX_BYTES: int = 5 * 1024 * 1024  # 5 МБ
LOG_BACKUP_COUNT: int = 2
LOG_ENCODING: str = "utf-8"
LOG_LEVEL: str = "INFO"

# Нейросетевой синтез речи edge-tts (чистый голос без фильтров и предзаписанных клипов)
EDGE_TTS_VOICE: str = "ru-RU-DmitryNeural"
EDGE_TTS_RATE: str = "+5%"
EDGE_TTS_PITCH: str = "-2Hz"
EDGE_TTS_SAMPLE_RATE: int = 24_000

# Параметры LLM / STT API (Groq)
GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
LLM_MODEL_ID: str = "openai/gpt-oss-120b"
STT_MODEL_ID: str = "whisper-large-v3-turbo"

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

# Настройки шлюза безопасности (Security Gate) и голосового HITL
ALLOWED_DIRECTORIES: tuple[Path, ...] = (BASE_DIR,)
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
