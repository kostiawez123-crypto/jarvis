from __future__ import annotations

import asyncio
import inspect
import queue
import re
import socket
import threading
import time
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Callable

import aiohttp
import edge_tts
import miniaudio
import numpy as np
import sounddevice as sd

try:
    from num2words import num2words as _num2words
except ImportError:
    _num2words = None

import config
from logger import get_logger
from tts_cache import PhraseCache
from voice_cues import make_cue
from piper_tts import PiperSpeech
from roman_numerals import romans_to_words
from windows_tts import WindowsSpeech

logger = get_logger(__name__)

DEFAULT_SAMPLE_RATE: int = config.EDGE_TTS_SAMPLE_RATE
PLAYBACK_BLOCK_SEC: float = 0.02
INTER_SENTENCE_PAUSE_SEC: float = config.TTS_INTER_SENTENCE_PAUSE_SEC
END_TAIL_SEC: float = 0.06
MAX_SPOKEN_CHARS: int = 900
SYNTH_CONCURRENCY: int = config.TTS_SYNTH_CONCURRENCY
# Первое предложение ответа озвучивается сразу, остальные склеиваются в куски по 140–260 символов:
# каждый кусок — отдельное соединение с edge-tts, а частые соединения сервис Microsoft обрывает.
TARGET_SEGMENT_CHARS: int = 140
MAX_SEGMENT_CHARS: int = 260
# Таймауты и повторы внутри edge-tts. По умолчанию там до 60 с ожидания и 1+2 с пауз
# между повторами — отсюда паузы по 10–20 секунд посреди ответа.
EDGE_TTS_CONNECT_TIMEOUT_SEC: int = 5
EDGE_TTS_RECEIVE_TIMEOUT_SEC: int = 8
EDGE_TTS_MAX_RETRIES: int = 1
EDGE_TTS_RETRY_DELAY_SEC: float = 0.3
EDGE_TTS_FIRST_AUDIO_TIMEOUT_SEC: float = config.EDGE_TTS_FIRST_AUDIO_TIMEOUT_SEC
EDGE_TTS_RETRY_AFTER_SEC: float = config.EDGE_TTS_RETRY_AFTER_SEC
# Проверочная фраза каждый раз новая: готовые фразы edge-tts отдаёт из своего кэша даже тогда,
# когда новые тексты не озвучивает, и проверка ошибочно считала бы его рабочим.
EDGE_TTS_PROBE_TEMPLATE: str = "Проверка связи номер {}."
SILENCE_TRIM_THRESHOLD: float = 0.004
SILENCE_KEEP_SEC: float = 0.04
TIMING_LOGS: bool = config.VOICE_TIMING_LOGS

_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200d]")
_ARROWS_RE = re.compile("[\u2190-\u21FF]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")
_CODE_BLOCK_RE = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_LIST_NUMBER_RE = re.compile(r"^\s*\d{1,3}[.)]\s+", re.MULTILINE)
_LINE_START_NUMBER_RE = re.compile(r"(?:^|\n)[ \t]*\d{1,3}$")

# \u041A\u043E\u0434 \u0438\u0437 \u043E\u0442\u0432\u0435\u0442\u0430 \u0432\u0441\u043B\u0443\u0445 \u043D\u0435 \u0447\u0438\u0442\u0430\u0435\u043C: \u0432\u043C\u0435\u0441\u0442\u043E \u043D\u0435\u0433\u043E \u043E\u0434\u043D\u0430 \u0444\u0440\u0430\u0437\u0430 (\u0441\u0430\u043C \u043A\u043E\u0434 \u0418\u0418 \u0432\u0441\u0451 \u0440\u0430\u0432\u043D\u043E \u043F\u0435\u0447\u0430\u0442\u0430\u0435\u0442 \u043D\u0430 \u044D\u043A\u0440\u0430\u043D)
CODE_ON_SCREEN_PHRASE: str = "\u041A\u043E\u0434 \u0432\u044B\u0432\u0435\u0434\u0435\u043D \u043D\u0430 \u044D\u043A\u0440\u0430\u043D."

_PROTECTED_ABBREVS: set[str] = {
    "т.д",
    "т.п",
    "т.е",
    "т.к",
    "т.н",
    "н.э",
    "и.о",
    "p.s",
    "e.g",
    "i.e",
    "др",
    "пр",
    "см",
    "стр",
    "рис",
    "табл",
    "руб",
    "коп",
    "тыс",
    "млн",
    "млрд",
    "мин",
    "сек",
    "гг",
    "ул",
    "кв",
    "тел",
    "ок",
    "напр",
    "прим",
    "ст",
    "обл",
    "им",
    "св",
    "г",
    "д",
    "к",
    "с",
    "в",
    "ч",
    "м",
    "п",
    "т",
}

_SPEECH_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bJ\.?A\.?R\.?V\.?I\.?S(?:\.(?!\w)|\b)", re.IGNORECASE), "Джарвис"),
    (re.compile(r"\bChatGPT\b", re.IGNORECASE), "Чат Джи Пи Ти"),
    (re.compile(r"\bOpenAI\b", re.IGNORECASE), "Оупен Эй Ай"),
    (re.compile(r"\bTelegram\b", re.IGNORECASE), "Телеграм"),
    (re.compile(r"\bDiscord\b", re.IGNORECASE), "Дискорд"),
    (re.compile(r"\bSteam\b", re.IGNORECASE), "Стим"),
    (re.compile(r"\bPython\b", re.IGNORECASE), "Пайтон"),
    (re.compile(r"\bAPI\b", re.IGNORECASE), "эй пи ай"),
    (re.compile(r"\bMinecraft\b", re.IGNORECASE), "Майнкрафт"),
    (re.compile(r"\bBrowser\b", re.IGNORECASE), "браузер"),
    (re.compile(r"\bVS\s*Code\b", re.IGNORECASE), "Ви Эс Код"),
    (re.compile(r"\bvscode\b", re.IGNORECASE), "Ви Эс Код"),
    (re.compile(r"\bClaude\b", re.IGNORECASE), "Клод"),
    (re.compile(r"\bBrave\b", re.IGNORECASE), "Брейв"),
    (re.compile(r"\bChrome\b", re.IGNORECASE), "Хром"),
    (re.compile(r"\bGemini\b", re.IGNORECASE), "Джемини"),
    (re.compile(r"\bRoblox\b", re.IGNORECASE), "Роблокс"),
    (re.compile(r"\bSpotify\b", re.IGNORECASE), "Спотифай"),
    (re.compile(r"\bLiner\b", re.IGNORECASE), "Лайнер"),
    (re.compile(r"\bYouTube\b", re.IGNORECASE), "Ютуб"),
    (re.compile(r"\bGitHub\b", re.IGNORECASE), "Гитхаб"),
    (re.compile(r"\bGoogle\b", re.IGNORECASE), "Гугл"),
    (re.compile(r"(?<=\w)\.com\b", re.IGNORECASE), " точка ком"),
    (re.compile(r"(?<=\w)\.ru\b", re.IGNORECASE), " точка ру"),
    (re.compile(r"(?<=\w)\.org\b", re.IGNORECASE), " точка орг"),
    (re.compile(r"(?<=\w)\.md\b", re.IGNORECASE), " точка эм дэ"),
    (re.compile(r"\bWindows\b", re.IGNORECASE), "Виндоус"),
    (re.compile(r"\bGroq\b", re.IGNORECASE), "Грок"),
    (re.compile(r"\bOpen-Meteo\b", re.IGNORECASE), "Оупен Метео"),
    (re.compile(r"\bWi-?Fi\b", re.IGNORECASE), "Вай-Фай"),
    (re.compile(r"\bWhatsApp\b", re.IGNORECASE), "Ватсап"),
    (re.compile(r"\bInstagram\b", re.IGNORECASE), "Инстаграм"),
    (re.compile(r"\bTikTok\b", re.IGNORECASE), "Тикток"),
    (re.compile(r"\bViber\b", re.IGNORECASE), "Вайбер"),
    (re.compile(r"\bTwitch\b", re.IGNORECASE), "Твич"),
    (re.compile(r"\bZoom\b"), "Зум"),
    (re.compile(r"\bMicrosoft\b", re.IGNORECASE), "Майкрософт"),
    (re.compile(r"\bExcel\b"), "Эксель"),
    (re.compile(r"\bWord\b"), "Ворд"),
    (re.compile(r"\bPowerPoint\b", re.IGNORECASE), "Пауэрпоинт"),
    (re.compile(r"\bFirefox\b", re.IGNORECASE), "Файрфокс"),
    (re.compile(r"\bOpera\b"), "Опера"),
    (re.compile(r"\bEdge\b"), "Эдж"),
    (re.compile(r"\bWikipedia\b", re.IGNORECASE), "Википедия"),
    (re.compile(r"\bBluetooth\b", re.IGNORECASE), "блютуз"),
    (re.compile(r"\bUSB\b"), "ю эс би"),
    (re.compile(r"\bPDF\b"), "пэ дэ эф"),
    (re.compile(r"\be-?mail\b", re.IGNORECASE), "имейл"),
    (re.compile(r"\b(?:OK|Ok|ok|okay|Okay)\b"), "окей"),
    (re.compile(r"\bт\.\s*д\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "так далее"),
    (re.compile(r"\bт\.\s*п\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "тому подобное"),
    (re.compile(r"\bт\.\s*е\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "то есть"),
    (re.compile(r"\bт\.\s*к\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "так как"),
    (re.compile(r"\bт\.\s*н\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "так называемый"),
    (re.compile(r"\bи\s+др\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "и другие"),
    (re.compile(r"\bи\s+пр\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "и прочее"),
    (re.compile(r"\bнапр\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "например"),
    (re.compile(r"№\s*"), "номер "),
    (re.compile(r"\s&\s"), " и "),
    (re.compile(r"±\s*"), "плюс-минус "),
    (re.compile(r"Процессор\s*\(\s*CPU\s*\)", re.IGNORECASE), "Процессор"),
    (re.compile(r"Оперативная\s+память\s*\(\s*RAM\s*\)", re.IGNORECASE), "Оперативная память"),
    (re.compile(r"\bCPU\b", re.IGNORECASE), "процессор"),
    (re.compile(r"\bRAM\b", re.IGNORECASE), "оперативная память"),
    (re.compile(r"\bMute\b", re.IGNORECASE), "без звука"),
    (re.compile(r"\bПК\b"), "компьютера"),
    (re.compile(r"\bОЗУ\b"), "оперативной памяти"),
    (re.compile(r"≈"), " около "),
)

_MONTHS_GEN = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

_UNITS_M = ("", "один", "два", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
_UNITS_F = ("", "одна", "две", "три", "четыре", "пять", "шесть", "семь", "восемь", "девять")
_TEENS = (
    "десять",
    "одиннадцать",
    "двенадцать",
    "тринадцать",
    "четырнадцать",
    "пятнадцать",
    "шестнадцать",
    "семнадцать",
    "восемнадцать",
    "девятнадцать",
)
_TENS = ("", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_HUNDREDS = ("", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот")


def _plural_ru(n: int, form1: str, form2: str, form5: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return form5
    last = n_abs % 10
    if last == 1:
        return form1
    if 2 <= last <= 4:
        return form2
    return form5


def _triad_to_ru(n: int, feminine: bool = False) -> str:
    parts: list[str] = []
    h = n // 100
    t_and_u = n % 100
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= t_and_u <= 19:
        parts.append(_TEENS[t_and_u - 10])
    else:
        t = t_and_u // 10
        u = t_and_u % 10
        if t:
            parts.append(_TENS[t])
        if u:
            parts.append((_UNITS_F if feminine else _UNITS_M)[u])
    return " ".join(parts)


def _int_to_ru(n: int, feminine: bool = False) -> str:
    if not feminine and _num2words is not None and abs(n) <= 999_999_999:
        try:
            return str(_num2words(n, lang="ru"))
        except Exception:
            pass
    if n < 0:
        return "минус " + _int_to_ru(-n, feminine=feminine)
    if n == 0:
        return "ноль"
    if n > 999_999_999:
        return str(n)
    parts: list[str] = []
    millions = n // 1_000_000
    rem = n % 1_000_000
    if millions:
        parts.append(_triad_to_ru(millions, feminine=False))
        parts.append(_plural_ru(millions, "миллион", "миллиона", "миллионов"))
    thousands = rem // 1000
    rest = rem % 1000
    if thousands:
        parts.append(_triad_to_ru(thousands, feminine=True))
        parts.append(_plural_ru(thousands, "тысяча", "тысячи", "тысяч"))
    if rest:
        parts.append(_triad_to_ru(rest, feminine=feminine))
    return " ".join(parts)


def _signed_int_to_ru(sign: str, num_str: str, feminine: bool = False) -> str:
    val = int(num_str)
    prefix = "минус " if sign in ("-", "−") else ("плюс " if sign == "+" else "")
    return prefix + _int_to_ru(val, feminine=feminine)


def _decimal_to_ru(sign: str, whole_str: str, frac_str: str) -> str:
    whole = int(whole_str)
    prefix = "минус " if sign in ("-", "−") else ("плюс " if sign == "+" else "")
    if not frac_str or int(frac_str) == 0:
        return prefix + _int_to_ru(whole)
    frac_clean = frac_str.rstrip("0") or frac_str
    return f"{prefix}{_int_to_ru(whole)} и {_int_to_ru(int(frac_clean))}"


def normalize_numbers_and_units(text: str) -> str:
    text = re.sub(r"\b([A-Za-z]):\\+", r" \1 ", text)

    def _date_sub(m: re.Match[str]) -> str:
        day, month, year = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{_int_to_ru(day)} {_MONTHS_GEN[month - 1]} {_int_to_ru(year)} года"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2})\.(\d{2})\.(\d{4})\b", _date_sub, text)

    def _time_sub(m: re.Match[str]) -> str:
        hour, minute = int(m.group(1)), int(m.group(2))
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            h_word = _plural_ru(hour, "час", "часа", "часов")
            m_word = _plural_ru(minute, "минута", "минуты", "минут")
            return f"{_int_to_ru(hour)} {h_word} {_int_to_ru(minute, feminine=True)} {m_word}"
        return m.group(0)

    text = re.sub(r"\b(\d{1,2}):(\d{2})(?::(\d{2}))?\b", _time_sub, text)

    def _dur_unit_sub(f1: str, f2: str, f5: str, fem: bool):
        def _repl(m: re.Match[str]) -> str:
            val = int(m.group(1))
            return f"{_int_to_ru(val, feminine=fem)} {_plural_ru(val, f1, f2, f5)}"

        return _repl

    text = re.sub(r"\b(\d{1,4})\s*ч(?:\.(?!\w)|\b)", _dur_unit_sub("час", "часа", "часов", False), text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d{1,4})\s*мин(?:\.(?!\w)|\b)", _dur_unit_sub("минута", "минуты", "минут", True), text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d{1,4})\s*сек(?:\.(?!\w)|\b)", _dur_unit_sub("секунда", "секунды", "секунд", True), text, flags=re.IGNORECASE)

    def _pct_sub(m: re.Match[str]) -> str:
        sign, whole_str, frac_str = m.group(1) or "", m.group(2), m.group(3)
        if frac_str and int(frac_str) != 0:
            return f"{_decimal_to_ru(sign, whole_str, frac_str)} процента"
        val = int(whole_str)
        return f"{_signed_int_to_ru(sign, whole_str)} {_plural_ru(val, 'процент', 'процента', 'процентов')}"

    text = re.sub(r"([+\-−]?)\b(\d{1,6})(?:[.,](\d{1,3}))?\s*%", _pct_sub, text)

    def _deg_sub(m: re.Match[str]) -> str:
        sign, whole_str, frac_str = m.group(1) or "", m.group(2), m.group(3)
        if frac_str and int(frac_str) != 0:
            return f"{_decimal_to_ru(sign, whole_str, frac_str)} градуса"
        val = int(whole_str)
        return f"{_signed_int_to_ru(sign, whole_str)} {_plural_ru(val, 'градус', 'градуса', 'градусов')}"

    text = re.sub(r"([+\-−]?)\b(\d{1,4})(?:[.,](\d{1,2}))?\s*°\s*[CСсc]?", _deg_sub, text)

    def _unit_sub(pattern: str, f1: str, f2: str, f5: str, s: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            whole_str, frac_str = m.group(1), m.group(2)
            if frac_str and int(frac_str) != 0:
                return f"{_decimal_to_ru('', whole_str, frac_str)} {f2}"
            val = int(whole_str)
            return f"{_int_to_ru(val)} {_plural_ru(val, f1, f2, f5)}"

        return re.sub(pattern, _repl, s, flags=re.IGNORECASE)

    text = _unit_sub(
        r"\b(\d{1,4})(?:[.,](\d{1,2}))?\s*м/с(?=\s|$|[.,!?;:)])",
        "метр в секунду",
        "метра в секунду",
        "метров в секунду",
        text,
    )
    text = _unit_sub(
        r"\b(\d{1,4})(?:[.,](\d{1,2}))?\s*км/ч(?=\s|$|[.,!?;:)])",
        "километр в час",
        "километра в час",
        "километров в час",
        text,
    )
    text = text.replace("м/с", " метров в секунду").replace("км/ч", " километров в час")
    # Деньги: «$15» и «15 $» -> «пятнадцать долларов»; евро, рубли и молдавские леи
    text = re.sub(r"\$\s*(\d{1,9}(?:[.,]\d{1,2})?)", r"\1 $", text)
    text = re.sub(r"€\s*(\d{1,9}(?:[.,]\d{1,2})?)", r"\1 €", text)
    text = _unit_sub(r"\b(\d{1,9})(?:[.,](\d{1,2}))?\s*(?:\$|USD\b)", "доллар", "доллара", "долларов", text)
    text = _unit_sub(r"\b(\d{1,9})(?:[.,](\d{1,2}))?\s*(?:€|EUR\b)", "евро", "евро", "евро", text)
    text = _unit_sub(
        r"\b(\d{1,9})(?:[.,](\d{1,2}))?\s*(?:₽|RUB\b|руб\.?(?=\s|$|[,!?;:)]))", "рубль", "рубля", "рублей", text
    )
    text = _unit_sub(r"\b(\d{1,9})(?:[.,](\d{1,2}))?\s*(?:MDL\b)", "лей", "лея", "лей", text)
    text = _unit_sub(r"\b(\d{1,6})(?:[.,](\d{1,2}))?\s*(?:ГБ|GB)\b", "гигабайт", "гигабайта", "гигабайт", text)
    text = _unit_sub(r"\b(\d{1,6})(?:[.,](\d{1,2}))?\s*(?:МБ|MB)\b", "мегабайт", "мегабайта", "мегабайт", text)
    text = _unit_sub(r"\b(\d{1,6})(?:[.,](\d{1,2}))?\s*(?:ГГц|GHz)\b", "гигагерц", "гигагерца", "гигагерц", text)

    text = re.sub(
        r"(^|[\s(])([+\-−]?)(\d{1,6})[.,](\d{1,3})\b",
        lambda m: f"{m.group(1)}{_decimal_to_ru(m.group(2), m.group(3), m.group(4))}",
        text,
    )
    text = re.sub(
        r"(^|[\s(])([+\-−]?)(\d{1,9})\b",
        lambda m: f"{m.group(1)}{_signed_int_to_ru(m.group(2), m.group(3))}",
        text,
    )
    return text


def clean_for_speech(text: str) -> str:
    """Очищает сегмент текста перед подачей в TTS (вызывается строго 1 раз на сегмент)."""
    cleaned = (
        (text or "")
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2011", "-")
        .replace("\u2010", "-")
        .replace("…", "...")
    )
    # Блоки кода не читаем вслух (обычно их уже отсёк SentenceStreamBuffer, это страховка)
    cleaned = _CODE_BLOCK_RE.sub(f" {CODE_ON_SCREEN_PHRASE} ", cleaned)
    # Вырезаем Markdown-ссылки [текст](url), голые ссылки, HTML-теги, эмодзи и символы разметки (*, #, _, `, ~, >, |, [, ])
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = _ARROWS_RE.sub(", ", cleaned)
    cleaned = re.sub(r"~\s*(?=[+\-−]?\d)", " около ", cleaned)
    cleaned = re.sub(r"[*#_`~>|\[\]]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•–]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = _LIST_NUMBER_RE.sub("", cleaned)  # «1. Откройте…» -> «Откройте…»
    cleaned = re.sub(r"(?<![\w])[–—](?=\d)", "−", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)

    for pattern, replacement in _SPEECH_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = re.sub(r"([а-яёА-ЯЁa-zA-Z0-9])([.!?])([А-ЯЁA-Z])", r"\1\2 \3", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if len(cleaned) > MAX_SPOKEN_CHARS:
        cut = cleaned[:MAX_SPOKEN_CHARS].rsplit(" ", 1)[0].rstrip(" ,.;:-")
        cleaned = f"{cut}. Остальные данные выведены на экран, сэр."

    # Диапазон «1547–1559» или «10-15»: оба числа словами, между ними пауза
    cleaned = re.sub(r"(?<=\d)[ \t]*[-–—][ \t]*(?=\d)", " — ", cleaned)
    cleaned = romans_to_words(cleaned)  # «Пётр I», «XXI век» — словами, а не «ай», «экс-экс-ай»
    cleaned = normalize_numbers_and_units(cleaned)
    cleaned = cleaned.replace("(", ", ").replace(")", ", ")
    cleaned = re.sub(r"\.\s*,", ".", cleaned)
    cleaned = re.sub(r"([!?])\s*,", r"\1", cleaned)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    cleaned = re.sub(r"(?:,\s*)+,", ",", cleaned)
    cleaned = re.sub(r",\s*([.!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s+([.!?,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,")
    return cleaned


class SentenceStreamBuffer:
    """Потоковый буфер-накопитель токенов от LLM с нарезкой по целым предложениям.

    Гарантирует вызов clean_for_speech строго один раз на каждый отдаваемый сегмент.
    Первое предложение отдаётся сразу (чтобы Джарвис начал говорить как можно раньше),
    а следующие склеиваются в куски по TARGET_SEGMENT_CHARS–MAX_SEGMENT_CHARS символов:
    каждый кусок — отдельный запрос к edge-tts, и россыпь мелких запросов даёт паузы.
    """

    def __init__(self, on_sentence: Callable[[str], None]) -> None:
        self._on_sentence = on_sentence
        self._buf = ""
        self._held = ""
        self._emitted_count = 0
        self._suppressed_error_stream = False
        self._in_code = False
        self._code_announced = False

    @property
    def emitted_any(self) -> bool:
        return self._emitted_count > 0

    @staticmethod
    def _is_protected_period(buf: str, dot_idx: int) -> bool:
        if dot_idx + 1 >= len(buf):
            return True
        next_ch = buf[dot_idx + 1]
        if next_ch.isdigit() or next_ch.isalpha() or next_ch in ("_", "/"):
            return True
        prev_ch = buf[dot_idx - 1] if dot_idx > 0 else ""
        if prev_ch == ".":
            return True

        prefix = buf[:dot_idx]
        if _LINE_START_NUMBER_RE.search(prefix):
            return True  # «1. Откройте…» — номер пункта списка, а не конец предложения
        multi_match = re.search(r"([A-Za-zА-ЯЁа-яё]+(?:\.[A-Za-zА-ЯЁа-яё]+)*)$", prefix)
        if multi_match:
            token = multi_match.group(1).lower()
            if token in _PROTECTED_ABBREVS or len(token) == 1:
                return True
        return False

    def _deliver(self, cleaned: str) -> None:
        self._emitted_count += 1
        self._on_sentence(cleaned)

    def _emit_segment(self, raw_segment: str) -> None:
        cleaned = clean_for_speech(raw_segment)
        if not cleaned:
            return
        if not re.search(r"[A-Za-zА-ЯЁа-яё0-9]", cleaned):
            return
        if self._emitted_count == 0 and not self._held:
            self._deliver(cleaned)  # первое предложение — сразу, чтобы Джарвис начал говорить
            return
        if self._held and len(self._held) + 1 + len(cleaned) > MAX_SEGMENT_CHARS:
            self._deliver(self._held)
            self._held = ""
        self._held = f"{self._held} {cleaned}" if self._held else cleaned
        if len(self._held) >= TARGET_SEGMENT_CHARS:
            held, self._held = self._held, ""
            self._deliver(held)

    def _drain_complete(self) -> None:
        while self._buf:
            cut_idx = -1
            n = len(self._buf)
            i = 0
            while i < n:
                ch = self._buf[i]
                if ch == "\n":
                    cut_idx = i + 1
                    break

                if ch in ("!", "?"):
                    end = i + 1
                    while end < n and self._buf[end] in ("!", "?", ".", "»", '"', "'", ")"):
                        end += 1
                    if end >= n:
                        break
                    if self._buf[end].isspace():
                        cut_idx = end
                        break
                    i = end
                    continue

                if ch == ".":
                    end = i + 1
                    while end < n and self._buf[end] == ".":
                        end += 1
                    last_dot = end - 1
                    if self._is_protected_period(self._buf, last_dot):
                        i = end
                        continue
                    tail = end
                    while tail < n and self._buf[tail] in ("»", '"', "'", ")"):
                        tail += 1
                    if tail >= n:
                        break
                    if self._buf[tail].isspace():
                        cut_idx = tail
                        break
                    i = tail
                    continue

                i += 1

            if cut_idx <= 0:
                break

            segment = self._buf[:cut_idx]
            self._buf = self._buf[cut_idx:].lstrip()
            self._emit_segment(segment)

    def _skip_code_blocks(self) -> None:
        """Вырезает из потока блоки ```кода```: вместо них один раз звучит CODE_ON_SCREEN_PHRASE."""
        while True:
            if self._in_code:
                end = self._buf.find("```")
                if end < 0:
                    # Конец блока ещё не пришёл. Держим только хвостовые ` на случай,
                    # если закрывающие ``` разрезаны между токенами.
                    tail = re.search(r"`{1,2}$", self._buf)
                    self._buf = tail.group(0) if tail else ""
                    return
                self._buf = self._buf[end + 3 :]
                self._in_code = False
                continue

            start = self._buf.find("```")
            if start < 0:
                return
            before, after = self._buf[:start], self._buf[start + 3 :]
            self._buf = before
            self._drain_complete()
            if self._buf.strip():
                self._emit_segment(self._buf)
            self._buf = after
            self._in_code = True
            if not self._code_announced:
                self._code_announced = True
                self._emit_segment(CODE_ON_SCREEN_PHRASE)

    def push(self, token: str) -> None:
        if not token or self._suppressed_error_stream:
            return
        self._buf += token.replace("\r\n", "\n").replace("\r", "\n")
        stripped = self._buf.lstrip()
        if self._emitted_count == 0 and stripped.startswith(("❌", "⚠️")):
            # Никогда не озвучиваем потоковые технические ошибки — итоговую фразу скажет фильтр ошибок
            self._suppressed_error_stream = True
            self._buf = ""
            return
        self._skip_code_blocks()
        self._drain_complete()

    def flush(self) -> None:
        if self._suppressed_error_stream:
            self._buf = ""
            self._held = ""
            return
        self._skip_code_blocks()
        if self._in_code:
            self._buf = ""  # блок кода так и не закрылся — его остаток тоже не читаем
        self._drain_complete()
        if self._buf.strip():
            self._emit_segment(self._buf)
        self._buf = ""
        if self._held:
            held, self._held = self._held, ""
            self._deliver(held)


def split_sentences(raw_text: str) -> list[str]:
    """Разбивает сырой текст на предложения, вызывая clean_for_speech строго 1 раз на каждый сегмент."""
    segments: list[str] = []
    buf = SentenceStreamBuffer(segments.append)
    buf.push(raw_text or "")
    buf.flush()
    return segments


class _IPv4Communicate(edge_tts.Communicate):
    """edge-tts с принудительным IPv4 и новым соединением на каждую внутреннюю попытку.

    Раньше в edge-tts передавался один готовый коннектор. После ошибки 403 (edge-tts так
    подстраивается под сдвиг часов) или обрыва связи его внутренний повтор брал уже закрытый
    коннектор и падал с «Session is closed», теряя несколько секунд на каждую такую фразу.
    """

    @property
    def connector(self) -> aiohttp.TCPConnector:
        return aiohttp.TCPConnector(family=socket.AF_INET)

    @connector.setter
    def connector(self, _value: object) -> None:
        pass


def _supported_edge_tts_kwargs(max_retries: int = EDGE_TTS_MAX_RETRIES) -> dict[str, float]:
    """Таймауты и повторы есть только в новых версиях edge-tts — передаём то, что поддерживается."""
    wanted = {
        "connect_timeout": EDGE_TTS_CONNECT_TIMEOUT_SEC,
        "receive_timeout": EDGE_TTS_RECEIVE_TIMEOUT_SEC,
        "max_retries": max_retries,
        "retry_delay": EDGE_TTS_RETRY_DELAY_SEC,
    }
    try:
        params = inspect.signature(edge_tts.Communicate.__init__).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in wanted.items() if k in params}


_EDGE_TTS_NETWORK_KWARGS = _supported_edge_tts_kwargs()
# С запасным голосом не ждём внутренних повторов edge-tts: быстрее озвучить фразу локально
_EDGE_TTS_FAST_KWARGS = _supported_edge_tts_kwargs(max_retries=0)


class EdgeTTSUnavailable(RuntimeError):
    """edge-tts не прислал звук вовремя."""


def _rate_pct(rate: str) -> int:
    match = re.fullmatch(r"\s*([+-]?\d+)\s*%\s*", rate or "")
    return int(match.group(1)) if match else 0


def _trim_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Срезает тишину, которую edge-tts добавляет в начало и конец каждого фрагмента."""
    if samples.size == 0:
        return samples
    active = np.flatnonzero(np.abs(samples) > SILENCE_TRIM_THRESHOLD)
    if active.size == 0:
        return np.zeros(0, dtype=np.float32)
    keep = int(sample_rate * SILENCE_KEEP_SEC)
    start = max(0, int(active[0]) - keep)
    end = min(samples.size, int(active[-1]) + 1 + keep)
    return samples[start:end]


def _smooth_edges(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Лёгкое сглаживание краёв (2 мс) против щелчков ЦАП без изменения АЧХ и тембра."""
    if samples.size == 0:
        return np.zeros(0, dtype=np.float32)
    arr = np.ascontiguousarray(samples, dtype=np.float32).copy()
    fade = min(int(sample_rate * 0.002), arr.size // 8)
    if fade > 1:
        arr[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        arr[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return arr


class EdgeTTSVoiceEngine:
    """Потокобезопасный движок синтеза речи и FIFO-очереди воспроизведения на базе edge-tts.

    Несколько предложений синтезируются параллельно (до config.TTS_SYNTH_CONCURRENCY),
    а проигрываются строго по порядку через одно открытое аудиоустройство. Так следующее
    предложение обычно уже готово к моменту, когда заканчивается текущее, и паузы между
    фразами почти не слышны. interrupt() мгновенно обрывает и синтез, и воспроизведение.

    Короткие фразы берутся из PhraseCache (если он передан), а звуковые сигналы
    (play_cue) идут через ту же очередь, поэтому никогда не накладываются на речь.

    Если передан piper (локальная нейросеть), он и есть основной голос: онлайн-сервисы
    не нужны, а edge-tts не вызывается вовсе. edge-tts говорит, только пока Piper ещё
    не скачан (готовый голос подключается на ходу: attach_piper).

    Запасные голоса (piper, затем local_voice — голос Windows) подхватывают фразу при
    сбое онлайн-голоса; он пропускается EDGE_TTS_RETRY_AFTER_SEC секунд и потом
    проверяется в фоне. Так Джарвис не молчит десятки секунд, когда сервис недоступен.
    """

    def __init__(
        self,
        voice: str = config.EDGE_TTS_VOICE,
        rate: str = config.EDGE_TTS_RATE,
        pitch: str = config.EDGE_TTS_PITCH,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_playback_start: Callable[[], None] | None = None,
        on_playback_end: Callable[[], None] | None = None,
        cache: PhraseCache | None = None,
        volume: float = 1.0,
        local_voice: WindowsSpeech | None = None,
        piper: PiperSpeech | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.sample_rate = int(sample_rate)
        self._on_playback_start = on_playback_start
        self._on_playback_end = on_playback_end
        self._cache = cache
        self._volume = float(volume)
        # Приглушение на время, пока пользователь говорит поверх ответа (перебивание)
        self._duck_gain = 1.0
        self._duck_applied = 1.0
        self._cues: dict[str, np.ndarray] = {}

        self._executor = ThreadPoolExecutor(
            max_workers=max(1, SYNTH_CONCURRENCY),
            thread_name_prefix="jarvis-edgetts-synth",
        )
        # Элемент очереди: (поколение, будущий PCM, это звуковой сигнал)
        self._play_queue: queue.Queue[tuple[int, Future[np.ndarray], bool] | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._idle_cond = threading.Condition(self._state_lock)
        self._generation = 0
        self._unfinished_segments = 0
        self._batch_notified = False
        self._speech_started_at: float | None = None
        self._first_sound_logged = False
        self._abort_playback = threading.Event()
        self._closed = threading.Event()
        self._out_stream: sd.OutputStream | None = None
        self._precache_token = 0
        self._precache_texts: tuple[str, ...] = ()
        self._local = local_voice
        self._piper = piper
        self._edge_lock = threading.Lock()
        self._edge_down_until = 0.0
        self._edge_probe_running = False

        self._play_worker = threading.Thread(
            target=self._play_worker_loop,
            name="jarvis-edgetts-play",
            daemon=True,
        )
        self._play_worker.start()

        if self._use_online and self._has_fallback:
            # Пока не известно, отвечает ли онлайн-голос, новые фразы говорит запасной
            # (готовые фразы всё равно звучат из кэша). Проверка идёт в фоне около секунды.
            self._edge_down_until = time.monotonic() + EDGE_TTS_RETRY_AFTER_SEC
            self._edge_probe_running = True
            threading.Thread(target=self._probe_edge, name="jarvis-edgetts-probe", daemon=True).start()

    @property
    def _use_online(self) -> bool:
        """Онлайн-голос (edge-tts) нужен, только пока нет локального Piper."""
        return self._piper is None

    @property
    def _has_fallback(self) -> bool:
        return self._piper is not None or self._local is not None

    @property
    def _fallback_name(self) -> str:
        if self._piper is not None:
            return self._piper.name
        return f"голос Windows ({self._local.voice_name})" if self._local is not None else "нет"

    @property
    def backend_name(self) -> str:
        names: list[str] = []
        if self._use_online:
            names.append(f"edge-tts ({self.voice})")
        if self._piper is not None:
            names.append(self._piper.name)
        if self._local is not None:
            names.append(f"голос Windows ({self._local.voice_name})")
        main, *spare = names or ["нет голоса"]
        return main + (f", запасной: {', '.join(spare)}" if spare else "")

    def attach_piper(self, piper: PiperSpeech) -> None:
        """Подключает голос Piper, скачанный уже во время работы: дальше новые фразы говорит он."""
        if self._closed.is_set():
            piper.close()
            return
        self._piper = piper
        logger.info("Голос %s готов. Синтезатор: %s.", piper.name, self.backend_name)
        if self._precache_texts:
            self.precache(self._precache_texts)

    @property
    def is_speaking(self) -> bool:
        with self._state_lock:
            return self._unfinished_segments > 0 and not self._abort_playback.is_set()

    @property
    def has_pending(self) -> bool:
        with self._state_lock:
            return self._unfinished_segments > 0

    @property
    def volume(self) -> float:
        return self._volume

    def set_rate(self, rate: str) -> None:
        """Новая скорость действует для фраз, которые ещё не синтезированы."""
        self.rate = rate

    def set_volume(self, gain: float) -> None:
        """Громкость применяется при воспроизведении, поэтому меняется сразу и не портит кэш."""
        self._volume = max(0.05, float(gain))

    def duck(self, gain: float = 1.0) -> None:
        """Временно приглушает речь (gain < 1) или возвращает обычную громкость (1.0).

        Действует на ходу, плавно, со следующего кусочка звука. Сбрасывается сам,
        когда ответ закончился или оборван через interrupt().
        """
        self._duck_gain = min(1.0, max(0.0, float(gain)))

    @property
    def ducked(self) -> bool:
        return self._duck_gain < 0.999

    def wait_until_done(self, timeout: float | None = None) -> bool:
        deadline = None if timeout is None else (time.monotonic() + max(0.0, timeout))
        with self._idle_cond:
            while self._unfinished_segments > 0:
                if self._closed.is_set():
                    return True
                rem = None if deadline is None else (deadline - time.monotonic())
                if rem is not None and rem <= 0:
                    return False
                self._idle_cond.wait(timeout=rem)
        return True

    def _enqueue(self, make_future: Callable[[int], Future[np.ndarray]], is_cue: bool) -> None:
        notify_start = False
        with self._state_lock:
            if self._closed.is_set():
                return
            if self._unfinished_segments == 0:
                self._abort_playback.clear()
                if not self._batch_notified:
                    self._batch_notified = True
                    self._speech_started_at = None
                    self._first_sound_logged = False
                    notify_start = True
            if not is_cue and self._speech_started_at is None:
                self._speech_started_at = time.monotonic()
            self._unfinished_segments += 1
            gen = self._generation
            self._play_queue.put((gen, make_future(gen), is_cue))
            self._idle_cond.notify_all()
        if notify_start and self._on_playback_start is not None:
            try:
                self._on_playback_start()
            except Exception:
                pass

    def enqueue_segment(self, cleaned_segment: str) -> None:
        """Ставит в очередь уже очищенный через clean_for_speech сегмент и сразу запускает его синтез."""
        if self._closed.is_set():
            return
        seg = (cleaned_segment or "").strip()
        if not seg:
            return
        self._enqueue(lambda gen: self._executor.submit(self._synthesize_pcm, seg, gen), is_cue=False)

    def play_cue(self, name: str) -> None:
        """Ставит в очередь короткий звуковой сигнал (см. voice_cues)."""
        if self._closed.is_set():
            return
        pcm = self._cues.get(name)
        if pcm is None:
            pcm = make_cue(name, self.sample_rate)
            self._cues[name] = pcm

        def ready(_gen: int) -> Future[np.ndarray]:
            future: Future[np.ndarray] = Future()
            future.set_result(pcm)
            return future

        self._enqueue(ready, is_cue=True)

    def speak(self, text: str) -> None:
        """Разбивает сырой текст на предложения (1x clean_for_speech на сегмент) и ставит в очередь."""
        if self._closed.is_set():
            return
        for sentence in split_sentences(text):
            self.enqueue_segment(sentence)

    def precache(self, texts: list[str] | tuple[str, ...]) -> None:
        """В фоне заранее озвучивает готовые фразы, чтобы потом они звучали мгновенно.

        Работает по одной фразе и уступает дорогу настоящим ответам. Повторный вызов
        (например, после смены скорости) останавливает предыдущую подготовку.
        """
        if self._cache is None or self._closed.is_set():
            return
        self._precache_texts = tuple(texts)
        segments: list[str] = []
        for text in texts:
            for seg in split_sentences(text):
                if self._cache.accepts(seg) and seg not in segments:
                    segments.append(seg)
        with self._state_lock:
            self._precache_token += 1
            token = self._precache_token
        threading.Thread(
            target=self._precache_worker,
            args=(segments, token),
            name="jarvis-edgetts-precache",
            daemon=True,
        ).start()

    def _precache_worker(self, segments: list[str], token: int) -> None:
        done = 0
        for seg in segments:
            if self._closed.is_set() or token != self._precache_token:
                return
            if self._cache is None or self._cache.get(self._cache_key(seg)) is not None:
                continue
            # Не занимаем соединения с edge-tts, пока Джарвис отвечает
            while self.has_pending and not self._closed.is_set():
                self._closed.wait(0.2)
            if self._use_online and self._has_fallback and not self._edge_usable():
                logger.info("Подготовка фраз отложена: %s недоступен, продолжу, когда он вернётся.", self._online_name)
                return
            try:
                self._synthesize_pcm(seg, None)
                done += 1
            except Exception as exc:
                logger.info("Подготовка фраз остановлена (%s: %s).", type(exc).__name__, exc)
                return
            if not self._use_online:
                continue
            self._closed.wait(0.3)
        if done:
            logger.info("Заранее озвучено готовых фраз: %d.", done)

    def _is_stale(self, gen: int | None) -> bool:
        return self._closed.is_set() or (gen is not None and gen != self._generation)

    def _finish_one_segment(self) -> None:
        notify_end = False
        with self._state_lock:
            if self._unfinished_segments > 0:
                self._unfinished_segments -= 1
            if self._unfinished_segments == 0:
                if self._batch_notified:
                    self._batch_notified = False
                    notify_end = True
                self._duck_gain = 1.0
                self._idle_cond.notify_all()
        if notify_end and self._on_playback_end is not None:
            try:
                self._on_playback_end()
            except Exception:
                pass

    def interrupt(self) -> None:
        notify_end = False
        with self._state_lock:
            self._generation += 1
            self._abort_playback.set()
            self._duck_gain = 1.0

            drained = 0
            while True:
                try:
                    item = self._play_queue.get_nowait()
                except queue.Empty:
                    break
                if item is not None:
                    item[1].cancel()
                    drained += 1

            if drained > 0:
                self._unfinished_segments = max(0, self._unfinished_segments - drained)

            if self._unfinished_segments == 0 and self._batch_notified:
                self._batch_notified = False
                notify_end = True

            stream = self._out_stream
            self._idle_cond.notify_all()

        if stream is not None:
            try:
                stream.abort()
            except Exception:
                pass

        if notify_end and self._on_playback_end is not None:
            try:
                self._on_playback_end()
            except Exception:
                pass

    def stop(self) -> None:
        self._closed.set()
        self.interrupt()
        self._play_queue.put(None)
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self._local is not None:
            self._local.close()
        if self._piper is not None:
            self._piper.close()
        if self._play_worker.is_alive():
            self._play_worker.join(timeout=2.0)

    async def _fetch_mp3_async(self, text: str, rate: str, expected_gen: int | None = None) -> tuple[bytes, bool]:
        """Скачивает MP3. Второй элемент — True, если звук получен с нужной скоростью и высотой."""
        if self._has_fallback:
            # Есть запасной голос: одна быстрая попытка, без ожидания повторов
            attempts: tuple[dict[str, str], ...] = ({"rate": rate, "pitch": self.pitch},)
            network_kwargs = _EDGE_TTS_FAST_KWARGS
            first_audio_timeout: float | None = EDGE_TTS_FIRST_AUDIO_TIMEOUT_SEC
        else:
            attempts = ({"rate": rate, "pitch": self.pitch}, {"rate": rate, "pitch": self.pitch}, {})
            network_kwargs = _EDGE_TTS_NETWORK_KWARGS
            first_audio_timeout = None
        last_exc: Exception | None = None
        for idx, extra_kwargs in enumerate(attempts):
            if self._is_stale(expected_gen):
                return b"", False

            try:
                comm = _IPv4Communicate(text, voice=self.voice, **network_kwargs, **extra_kwargs)
                mp3_buf = bytearray()
                stream = comm.stream()
                deadline = None if first_audio_timeout is None else time.monotonic() + first_audio_timeout
                try:
                    while True:
                        if self._is_stale(expected_gen):
                            return b"", False
                        if deadline is not None and not mp3_buf:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise EdgeTTSUnavailable(f"нет звука за {first_audio_timeout:.0f} с")
                            try:
                                chunk = await asyncio.wait_for(stream.__anext__(), remaining)
                            except asyncio.TimeoutError:
                                raise EdgeTTSUnavailable(f"нет звука за {first_audio_timeout:.0f} с") from None
                        else:
                            chunk = await stream.__anext__()
                        if chunk.get("type") == "audio":
                            data = chunk.get("data")
                            if data:
                                mp3_buf.extend(data)
                except StopAsyncIteration:
                    pass
                finally:
                    try:
                        await stream.aclose()
                    except Exception:
                        pass
                if mp3_buf:
                    return bytes(mp3_buf), bool(extra_kwargs)
            except asyncio.CancelledError:
                return b"", False
            except Exception as exc:
                last_exc = exc
                logger.warning("edge-tts: попытка %d не удалась (%s: %s)", idx + 1, type(exc).__name__, exc)
                if idx < len(attempts) - 1:
                    await asyncio.sleep(0.15)

        if last_exc is not None:
            raise last_exc
        return b"", False

    def _decode_mp3_to_pcm(self, mp3_bytes: bytes) -> np.ndarray:
        if not mp3_bytes:
            return np.zeros(0, dtype=np.float32)
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.FLOAT32,
            nchannels=1,
            sample_rate=self.sample_rate,
        )
        raw = np.frombuffer(decoded.samples, dtype=np.float32)
        return _smooth_edges(_trim_silence(raw, self.sample_rate), self.sample_rate)

    @property
    def _online_name(self) -> str:
        return "edge-tts"

    def _cache_key(self, text: str, rate: str | None = None) -> str:
        voice = f"piper:{self._piper.voice}" if self._piper is not None else self.voice
        return PhraseCache.make_key(text, voice, rate or self.rate, self.pitch, self.sample_rate)

    def _fetch_online_pcm(self, text: str, rate: str, gen: int | None) -> tuple[np.ndarray, bool]:
        """Звук от edge-tts. Второй элемент — True, если скорость и высота точные."""
        mp3_bytes, exact = asyncio.run(self._fetch_mp3_async(text, rate, expected_gen=gen))
        if not mp3_bytes:
            return np.zeros(0, dtype=np.float32), False
        return self._decode_mp3_to_pcm(mp3_bytes), exact

    def _synthesize_pcm(self, text: str, gen: int | None) -> np.ndarray:
        """Выполняется в пуле потоков: берёт фразу из кэша или озвучивает основным голосом
        (Piper; пока он не скачан — edge-tts), при сбое — запасным."""
        if self._is_stale(gen):
            return np.zeros(0, dtype=np.float32)
        rate = self.rate
        cache = self._cache if self._cache is not None and self._cache.accepts(text) else None
        key = self._cache_key(text, rate) if cache is not None else ""
        if cache is not None:
            cached = cache.get(key)
            if cached is not None:
                return cached
        if not self._use_online:
            pcm, exact = self._offline_pcm(text, rate, gen)
        elif self._has_fallback and not self._edge_usable():
            return self._offline_pcm(text, rate, gen)[0]
        else:
            try:
                pcm, exact = self._fetch_online_pcm(text, rate, gen)
            except Exception as exc:
                if not self._has_fallback:
                    raise
                self._mark_edge_down(exc)
                return self._offline_pcm(text, rate, gen)[0]
            if self._is_stale(gen):
                return np.zeros(0, dtype=np.float32)
            if pcm.size == 0:
                if not self._has_fallback:
                    return pcm
                self._mark_edge_down(EdgeTTSUnavailable("пустой ответ"))
                return self._offline_pcm(text, rate, gen)[0]
        if cache is not None and exact and pcm.size > 0:
            cache.put(key, pcm)
        return pcm

    # --- Голоса без интернета и проверка онлайн-голоса ------------------------

    def _offline_pcm(self, text: str, rate: str, gen: int | None) -> tuple[np.ndarray, bool]:
        """Piper, а если он не справился — голос Windows. Второй элемент — True, если говорил Piper."""
        if self._is_stale(gen):
            return np.zeros(0, dtype=np.float32), False
        piper = self._piper
        if piper is not None:
            try:
                pcm = piper.synthesize(text, _rate_pct(rate))
                return _smooth_edges(_trim_silence(pcm, self.sample_rate), self.sample_rate), True
            except Exception as exc:
                logger.warning("%s не озвучил фразу (%s: %s).", piper.name, type(exc).__name__, exc)
        return self._local_pcm(text, rate, gen), False

    def _local_pcm(self, text: str, rate: str, gen: int | None) -> np.ndarray:
        if self._local is None or self._is_stale(gen):
            return np.zeros(0, dtype=np.float32)
        pcm = self._local.synthesize(text, _rate_pct(rate))
        return _smooth_edges(_trim_silence(pcm, self.sample_rate), self.sample_rate)

    def _mark_edge_down(self, exc: Exception) -> None:
        retry_after = EDGE_TTS_RETRY_AFTER_SEC
        with self._edge_lock:
            was_up = self._edge_down_until == 0.0
            self._edge_down_until = time.monotonic() + retry_after
        if was_up:
            logger.warning(
                "%s не отвечает (%s: %s). Говорю запасным голосом: %s. Проверю снова через %d с.",
                self._online_name, type(exc).__name__, exc, self._fallback_name, retry_after,
            )

    def _edge_usable(self) -> bool:
        """True — edge-tts можно звать прямо сейчас. Если пора проверить его снова, запускает проверку в фоне."""
        with self._edge_lock:
            if self._edge_down_until == 0.0:
                return True
            if time.monotonic() < self._edge_down_until or self._edge_probe_running or self._closed.is_set():
                return False
            self._edge_probe_running = True
        threading.Thread(target=self._probe_edge, name="jarvis-edgetts-probe", daemon=True).start()
        return False

    def _probe_edge(self) -> None:
        retry_after = EDGE_TTS_RETRY_AFTER_SEC
        try:
            probe = EDGE_TTS_PROBE_TEMPLATE.format(int(time.time() * 1000) % 100_000)
            pcm, _exact = self._fetch_online_pcm(probe, self.rate, None)
            ok = pcm.size > 0
        except Exception as exc:
            logger.warning(
                "%s не отвечает (%s: %s), говорю запасным голосом: %s. Снова проверю через %d с.",
                self._online_name, type(exc).__name__, exc, self._fallback_name, retry_after,
            )
            ok = False
        with self._edge_lock:
            self._edge_probe_running = False
            self._edge_down_until = 0.0 if ok else time.monotonic() + retry_after
        if ok:
            logger.info("%s отвечает, говорю основным голосом %s.", self._online_name, self.voice)
            if self._precache_texts:
                self.precache(self._precache_texts)

    def _wait_for_pcm(self, gen: int, future: Future[np.ndarray]) -> np.ndarray | None:
        waited_from = time.monotonic()
        was_ready = future.done()
        while True:
            if self._is_stale(gen):
                future.cancel()
                return None
            try:
                pcm = future.result(timeout=0.05)
                break
            except FutureTimeoutError:
                continue
            except CancelledError:
                return None
        if TIMING_LOGS and not was_ready and self._out_stream is not None:
            waited_ms = (time.monotonic() - waited_from) * 1000
            logger.info("[тайминг] пауза между фразами из-за синтеза: %d мс", waited_ms)
        return pcm

    def _ensure_stream(self) -> sd.OutputStream:
        with self._state_lock:
            stream = self._out_stream
        if stream is not None:
            return stream
        stream = sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32")
        stream.start()
        with self._state_lock:
            self._out_stream = stream
        return stream

    def _close_stream(self, abort: bool = False) -> None:
        with self._state_lock:
            stream = self._out_stream
            self._out_stream = None
        if stream is None:
            return
        try:
            if abort:
                stream.abort()
            else:
                stream.stop()  # stop() дожидается, пока доиграет буфер
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def _apply_volume(self, pcm: np.ndarray) -> np.ndarray:
        gain = self._volume
        if abs(gain - 1.0) < 1e-3 or pcm.size == 0:
            return pcm
        out = pcm * np.float32(gain)
        peak = float(np.max(np.abs(out)))
        if peak > 0.98:
            out *= np.float32(0.98 / peak)  # громче, но без хрипа от перегруза
        return out

    def _apply_duck(self, block: np.ndarray) -> np.ndarray:
        """Приглушение с плавным переходом внутри блока — без щелчков."""
        target, current = self._duck_gain, self._duck_applied
        block = np.ascontiguousarray(block, dtype=np.float32)
        if abs(target - current) > 1e-3:
            self._duck_applied = target
            return block * np.linspace(current, target, block.size, dtype=np.float32)
        if target < 0.999:
            return block * np.float32(target)
        return block

    def _play_pcm(self, pcm: np.ndarray, gen: int, is_cue: bool = False) -> None:
        block_samples = max(256, int(self.sample_rate * PLAYBACK_BLOCK_SEC))
        stream = self._ensure_stream()
        if TIMING_LOGS and not is_cue and not self._first_sound_logged and self._speech_started_at is not None:
            self._first_sound_logged = True
            first_ms = (time.monotonic() - self._speech_started_at) * 1000
            logger.info("[тайминг] первый звук через %d мс после первой фразы ответа", first_ms)

        pcm = self._apply_volume(pcm)
        for start in range(0, pcm.size, block_samples):
            if self._abort_playback.is_set() or self._is_stale(gen):
                return
            stream.write(self._apply_duck(pcm[start : start + block_samples]))

        with self._state_lock:
            more_coming = self._unfinished_segments > 1
        tail_sec = INTER_SENTENCE_PAUSE_SEC if more_coming else END_TAIL_SEC
        if tail_sec > 0:
            stream.write(np.zeros(int(self.sample_rate * tail_sec), dtype=np.float32))

    def _play_worker_loop(self) -> None:
        while True:
            item = self._play_queue.get()
            if item is None:
                break

            gen, future, is_cue = item
            try:
                if self._is_stale(gen):
                    future.cancel()
                    continue
                with self._state_lock:
                    if gen == self._generation:
                        self._abort_playback.clear()
                pcm = self._wait_for_pcm(gen, future)
                if pcm is not None and pcm.size > 0:
                    self._play_pcm(pcm, gen, is_cue)
            except Exception:
                if not self._abort_playback.is_set() and not self._closed.is_set():
                    logger.exception("Ошибка синтеза или вывода речи edge-tts")
            finally:
                if self._abort_playback.is_set() or self._closed.is_set():
                    self._close_stream(abort=True)
                else:
                    with self._state_lock:
                        nothing_left = self._unfinished_segments <= 1
                    if nothing_left:
                        # Ответ закончился: закрываем устройство с дожиданием буфера, чтобы
                        # on_playback_end сработал, когда звук действительно доиграл.
                        self._close_stream()
                self._finish_one_segment()
        self._close_stream(abort=True)
