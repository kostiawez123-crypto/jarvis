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
SILENCE_TRIM_THRESHOLD: float = 0.004
SILENCE_KEEP_SEC: float = 0.04
TIMING_LOGS: bool = config.VOICE_TIMING_LOGS

_EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200d]")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")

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
    (re.compile(r"\bWindows\b", re.IGNORECASE), "Виндоус"),
    (re.compile(r"\bGroq\b", re.IGNORECASE), "Грок"),
    (re.compile(r"\bOpen-Meteo\b", re.IGNORECASE), "Оупен Метео"),
    (re.compile(r"\bWi-?Fi\b", re.IGNORECASE), "Вай-Фай"),
    (re.compile(r"\bт\.\s*д\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "так далее"),
    (re.compile(r"\bт\.\s*п\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "тому подобное"),
    (re.compile(r"\bт\.\s*е\.?(?=\s|$|[,!?;:)])", re.IGNORECASE), "то есть"),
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
    # Вырезаем Markdown-ссылки [текст](url), голые ссылки, HTML-теги, эмодзи и символы разметки (*, #, _, `, ~, >, |, [, ])
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _EMOJI_RE.sub("", cleaned)
    cleaned = re.sub(r"[*#_`~>|\[\]]+", " ", cleaned)
    cleaned = re.sub(r"^\s*[-•–]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"(?<![\w])[–—](?=\d)", "−", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)

    for pattern, replacement in _SPEECH_REPLACEMENTS:
        cleaned = pattern.sub(replacement, cleaned)

    cleaned = re.sub(r"([а-яёА-ЯЁa-zA-Z0-9])([.!?])([А-ЯЁA-Z])", r"\1\2 \3", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if len(cleaned) > MAX_SPOKEN_CHARS:
        cut = cleaned[:MAX_SPOKEN_CHARS].rsplit(" ", 1)[0].rstrip(" ,.;:-")
        cleaned = f"{cut}. Остальные данные выведены на экран, сэр."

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
        self._drain_complete()

    def flush(self) -> None:
        if self._suppressed_error_stream:
            self._buf = ""
            self._held = ""
            return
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


def _supported_edge_tts_kwargs() -> dict[str, float]:
    """Таймауты и повторы есть только в новых версиях edge-tts — передаём то, что поддерживается."""
    wanted = {
        "connect_timeout": EDGE_TTS_CONNECT_TIMEOUT_SEC,
        "receive_timeout": EDGE_TTS_RECEIVE_TIMEOUT_SEC,
        "max_retries": EDGE_TTS_MAX_RETRIES,
        "retry_delay": EDGE_TTS_RETRY_DELAY_SEC,
    }
    try:
        params = inspect.signature(edge_tts.Communicate.__init__).parameters
    except (TypeError, ValueError):
        return {}
    return {k: v for k, v in wanted.items() if k in params}


_EDGE_TTS_NETWORK_KWARGS = _supported_edge_tts_kwargs()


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
    """

    def __init__(
        self,
        voice: str = config.EDGE_TTS_VOICE,
        rate: str = config.EDGE_TTS_RATE,
        pitch: str = config.EDGE_TTS_PITCH,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        on_playback_start: Callable[[], None] | None = None,
        on_playback_end: Callable[[], None] | None = None,
    ) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.sample_rate = int(sample_rate)
        self._on_playback_start = on_playback_start
        self._on_playback_end = on_playback_end

        self._executor = ThreadPoolExecutor(
            max_workers=max(1, SYNTH_CONCURRENCY),
            thread_name_prefix="jarvis-edgetts-synth",
        )
        self._play_queue: queue.Queue[tuple[int, Future[np.ndarray]] | None] = queue.Queue()
        self._state_lock = threading.Lock()
        self._idle_cond = threading.Condition(self._state_lock)
        self._generation = 0
        self._unfinished_segments = 0
        self._batch_notified = False
        self._batch_started_at = 0.0
        self._batch_first_sound_logged = False
        self._abort_playback = threading.Event()
        self._closed = threading.Event()
        self._out_stream: sd.OutputStream | None = None

        self._play_worker = threading.Thread(
            target=self._play_worker_loop,
            name="jarvis-edgetts-play",
            daemon=True,
        )
        self._play_worker.start()

    @property
    def backend_name(self) -> str:
        return f"edge-tts ({self.voice})"

    @property
    def is_speaking(self) -> bool:
        with self._state_lock:
            return self._unfinished_segments > 0 and not self._abort_playback.is_set()

    @property
    def has_pending(self) -> bool:
        with self._state_lock:
            return self._unfinished_segments > 0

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

    def enqueue_segment(self, cleaned_segment: str) -> None:
        """Ставит в очередь уже очищенный через clean_for_speech сегмент и сразу запускает его синтез."""
        if self._closed.is_set():
            return
        seg = (cleaned_segment or "").strip()
        if not seg:
            return
        notify_start = False
        with self._state_lock:
            if self._closed.is_set():
                return
            if self._unfinished_segments == 0:
                self._abort_playback.clear()
                if not self._batch_notified:
                    self._batch_notified = True
                    self._batch_started_at = time.monotonic()
                    self._batch_first_sound_logged = False
                    notify_start = True
            self._unfinished_segments += 1
            gen = self._generation
            future = self._executor.submit(self._synthesize_pcm, seg, gen)
            self._play_queue.put((gen, future))
            self._idle_cond.notify_all()
        if notify_start and self._on_playback_start is not None:
            try:
                self._on_playback_start()
            except Exception:
                pass

    def speak(self, text: str) -> None:
        """Разбивает сырой текст на предложения (1x clean_for_speech на сегмент) и ставит в очередь."""
        if self._closed.is_set():
            return
        for sentence in split_sentences(text):
            self.enqueue_segment(sentence)

    def _is_stale(self, gen: int) -> bool:
        return self._closed.is_set() or gen != self._generation

    def _finish_one_segment(self) -> None:
        notify_end = False
        with self._state_lock:
            if self._unfinished_segments > 0:
                self._unfinished_segments -= 1
            if self._unfinished_segments == 0:
                if self._batch_notified:
                    self._batch_notified = False
                    notify_end = True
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
        if self._play_worker.is_alive():
            self._play_worker.join(timeout=2.0)

    async def _fetch_mp3_async(self, text: str, expected_gen: int | None = None) -> bytes:
        attempts = (
            {"rate": self.rate, "pitch": self.pitch},
            {"rate": self.rate, "pitch": self.pitch},
            {},
        )
        last_exc: Exception | None = None
        for idx, extra_kwargs in enumerate(attempts):
            if self._closed.is_set():
                return b""
            if expected_gen is not None and expected_gen != self._generation:
                return b""

            try:
                comm = _IPv4Communicate(text, voice=self.voice, **_EDGE_TTS_NETWORK_KWARGS, **extra_kwargs)
                mp3_buf = bytearray()
                async for chunk in comm.stream():
                    if self._closed.is_set() or (expected_gen is not None and expected_gen != self._generation):
                        return b""
                    if chunk.get("type") == "audio":
                        data = chunk.get("data")
                        if data:
                            mp3_buf.extend(data)
                if mp3_buf:
                    return bytes(mp3_buf)
            except asyncio.CancelledError:
                return b""
            except Exception as exc:
                last_exc = exc
                logger.warning("edge-tts: попытка %d не удалась (%s: %s)", idx + 1, type(exc).__name__, exc)
                if idx < len(attempts) - 1:
                    await asyncio.sleep(0.15)

        if last_exc is not None:
            raise last_exc
        return b""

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

    def _synthesize_pcm(self, text: str, gen: int) -> np.ndarray:
        """Выполняется в пуле потоков: скачивает MP3 у edge-tts и декодирует его в PCM."""
        if self._is_stale(gen):
            return np.zeros(0, dtype=np.float32)
        mp3_bytes = asyncio.run(self._fetch_mp3_async(text, expected_gen=gen))
        if not mp3_bytes or self._is_stale(gen):
            return np.zeros(0, dtype=np.float32)
        return self._decode_mp3_to_pcm(mp3_bytes)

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

    def _play_pcm(self, pcm: np.ndarray, gen: int) -> None:
        block_samples = max(256, int(self.sample_rate * PLAYBACK_BLOCK_SEC))
        stream = self._ensure_stream()
        if TIMING_LOGS and not self._batch_first_sound_logged:
            self._batch_first_sound_logged = True
            first_ms = (time.monotonic() - self._batch_started_at) * 1000
            logger.info("[тайминг] первый звук через %d мс после первой фразы ответа", first_ms)

        for start in range(0, pcm.size, block_samples):
            if self._abort_playback.is_set() or self._is_stale(gen):
                return
            stream.write(np.ascontiguousarray(pcm[start : start + block_samples], dtype=np.float32))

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

            gen, future = item
            try:
                if self._is_stale(gen):
                    future.cancel()
                    continue
                with self._state_lock:
                    if gen == self._generation:
                        self._abort_playback.clear()
                pcm = self._wait_for_pcm(gen, future)
                if pcm is not None and pcm.size > 0:
                    self._play_pcm(pcm, gen)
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
