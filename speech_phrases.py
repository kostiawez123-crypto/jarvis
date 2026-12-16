"""Готовые фразы и «болтовня» голосового режима: приветствия, шутки, быстрые ответы.

Модуль не зависит от звука и сети, поэтому его можно импортировать и тестировать
без микрофона, sounddevice и ключей API.
"""

from __future__ import annotations

import datetime
import random
import re

TTS_TECH_ERROR_PHRASE: str = "Сэр, возникла техническая ошибка. Детали выведены в терминал."
ERROR_REPLY_PREFIXES: tuple[str, ...] = ("❌", "⚠️")


def filter_reply_for_tts(text: str) -> str:
    """Жёсткий фильтр: никогда не зачитывает сырой текст ошибок с префиксами ❌ или ⚠️."""
    if (text or "").lstrip().startswith(ERROR_REPLY_PREFIXES):
        return TTS_TECH_ERROR_PHRASE
    return text or ""


def normalize_phrase(text: str) -> str:
    """Нижний регистр, без знаков препинания и лишних пробелов: «Джарвис, пока!» -> «джарвис пока»."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (text or "").lower())).strip()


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

LEADING_GREET_RE = re.compile(
    r"^(?:доброе\s+утро|добрый\s+день|добрый\s+вечер|доброй\s+ночи|"
    r"здравствуйте|здравствуй|приветствую|привет|салют|хеллоу|хай|эй|хей|ну|слушай(?:те)?)"
    r"(?!\w)(?:[\s,]+(?:сэр|тебе|вам)(?!\w))?[\s.,!?—-]*",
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

# Команды, которые всегда выключают Джарвиса
EXIT_VOICE_COMMANDS: set[str] = {
    "выход",
    "exit",
    "quit",
    "отключись",
    "выключись",
    "выключайся",
    "полный выход",
}

# Прощания выключают Джарвиса, только если к нему обратились по имени («Джарвис, пока»).
# Иначе «пока», сказанное кому-то в комнате в течение окна после ответа, выключало бы ассистента.
SOFT_EXIT_VOICE_COMMANDS: set[str] = {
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

CANCELLED_PHRASE: str = "Операция отменена."

# Фразы, которые озвучиваются заранее при запуске и потом звучат мгновенно (см. tts_cache)
PRECACHE_PHRASES: tuple[str, ...] = (
    *WAKE_REPLIES,
    *HOW_ARE_YOU_REPLIES,
    *THANKS_REPLIES,
    *JARVIS_JOKES,
    *(greeting for options in STARTUP_TTS_GREETINGS.values() for greeting in options),
    TTS_TECH_ERROR_PHRASE,
    CANCELLED_PHRASE,
    "До связи.",
    "Хорошо, говорю быстрее.",
    "Хорошо, говорю медленнее.",
    "Хорошо, говорю громче.",
    "Хорошо, говорю тише.",
    "Вернул обычный голос.",
)


def current_time_bucket(hour: int | None = None) -> str:
    if hour is None:
        hour = datetime.datetime.now().hour
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 18:
        return "day"
    if 18 <= hour < 23:
        return "evening"
    return "night"


def choose_startup_greeting(recent: list[str]) -> str:
    """Выбирает приветствие по времени суток, не повторяя два последних."""
    options = list(STARTUP_TTS_GREETINGS.get(current_time_bucket(), STARTUP_TTS_GREETINGS["day"]))
    pool = [opt for opt in options if opt not in recent] or options
    return random.SystemRandom().choice(pool)


def strip_leading_greeting(raw_cmd: str) -> str:
    """Убирает «привет», «добрый день, сэр» и т. п. в начале команды. «Ты тут?» -> пустая строка."""
    cleaned = (raw_cmd or "").strip(" .,!?—-")
    if not cleaned or PRESENCE_ONLY_RE.match(cleaned):
        return ""
    match = LEADING_GREET_RE.match(cleaned)
    if not match:
        return cleaned
    return cleaned[match.end():].strip(" .,!?—-")


def quick_replies_for(command_norm: str) -> tuple[str, ...] | None:
    """Готовые ответы на «как дела», «спасибо» и «пошути» без обращения к ИИ."""
    if HOW_ARE_YOU_RE.match(command_norm):
        return HOW_ARE_YOU_REPLIES
    if command_norm in THANKS_ONLY_COMMANDS:
        return THANKS_REPLIES
    if command_norm in JOKE_COMMANDS:
        return JARVIS_JOKES
    return None
