"""Перебивание Джарвиса голосом (barge-in): решаем, что делать с фразой, сказанной поверх его речи.

Пока Джарвис говорит, микрофон не глушится. Фраза, услышанная поверх ответа:
  • «Джарвис, …» — ответ обрывается, и выполняется новая команда;
  • «стоп», «хватит», «Джарвис, замолчи» и т. п. — ответ просто обрывается, в том числе
    когда просьба длиннее: «да молчи уже, пожалуйста, закрой сеанс»;
  • всё остальное (разговор в комнате, телевизор) ответ не прерывает.

Если в микрофон всё же попадает голос самого Джарвиса (колонки без эхоподавления),
Whisper распознает его же слова. Такие слова отбрасываются: сверяем распознанное
с тем, что Джарвис только что произнёс.
"""

from __future__ import annotations

import collections
import re
import time
from dataclasses import dataclass

import numpy as np

from speech_phrases import normalize_phrase

STOP_WORDS: frozenset[str] = frozenset({
    "стоп",
    "хватит",
    "замолчи",
    "замолкни",
    "помолчи",
    "молчи",
    "тихо",
    "достаточно",
    "довольно",
    "подожди",
    "погоди",
    "стой",
    "остановись",
    "прекрати",
    "перестань",
    "отмена",
    "отставить",
    "заткнись",
    "stop",
})
# Слова, которые не меняют смысла: «ну всё, хватит», «стоп, пожалуйста»
STOP_FILLERS: frozenset[str] = frozenset({
    "ну", "все", "всё", "ладно", "так", "давай", "пожалуйста", "окей", "ок", "ok", "спасибо", "уже",
})
MAX_STOP_PHRASE_WORDS = 4
# Слова, с которых может начинаться просьба замолчать: «да молчи уже», «эй, хватит»
LEAD_FILLERS: frozenset[str] = STOP_FILLERS | {"да", "эй", "ой", "слушай", "блин", "же"}
# Фраза, которая начинается со «стоп»-слова, длиннее этого — уже не просьба замолчать, а рассказ
MAX_STOP_REQUEST_WORDS = 10
_TOKEN_RE = re.compile(r"[а-яёa-z]+(?:-[а-яёa-z]+)*")

# Слова, услышанные от самого Джарвиса за это время, считаются эхом
ECHO_MEMORY_SEC = 25.0
# Если новых (не сказанных Джарвисом) слов меньше этой доли — фраза считается эхом
ECHO_NEW_WORDS_MIN_SHARE = 0.4

# Пороги громкости, пока Джарвис говорит: выше обычных, чтобы остатки эха не включали запись
LEVEL_WINDOW_BLOCKS = 100  # ~3 с по 30 мс
LEVEL_MIN_START = 0.0068
LEVEL_ECHO_FACTOR = 3.0


def _words(text: str) -> list[str]:
    return normalize_phrase(text).replace("ё", "е").split()


def is_stop_phrase(text: str) -> bool:
    """«Стоп», «ну всё, хватит», «помолчи, пожалуйста» — да; «стоп-кран это что?» — нет."""
    words = _words(text)
    if not words or len(words) > MAX_STOP_PHRASE_WORDS:
        return False
    stop = {w.replace("ё", "е") for w in STOP_WORDS}
    fillers = {w.replace("ё", "е") for w in STOP_FILLERS}
    return any(w in stop for w in words) and all(w in stop or w in fillers for w in words)


def is_stop_request(text: str) -> bool:
    """Просьба замолчать: короткая фраза из одних «стоп»-слов (is_stop_phrase) или фраза,
    которая с такого слова начинается: «да молчи уже, пожалуйста, закрой сеанс, я тебя прошу».

    Не просьба: вопрос («стой, а где ключи?», «хватит ли денег»), «стоп-кран», длинный рассказ.
    """
    if is_stop_phrase(text):
        return True
    raw = (text or "").strip().lower()
    if not raw or raw.endswith("?"):
        return False
    tokens = [t.replace("ё", "е") for t in _TOKEN_RE.findall(raw)]
    if not tokens or len(tokens) > MAX_STOP_REQUEST_WORDS:
        return False
    stop = {w.replace("ё", "е") for w in STOP_WORDS}
    lead = {w.replace("ё", "е") for w in LEAD_FILLERS}
    i = 0
    while i < len(tokens) and tokens[i] in lead:
        i += 1
    if i >= len(tokens) or tokens[i] not in stop:
        return False
    return i + 1 >= len(tokens) or tokens[i + 1] != "ли"


class SpokenMemory:
    """Что Джарвис произнёс за последние ECHO_MEMORY_SEC секунд — чтобы узнавать своё эхо."""

    def __init__(self, memory_sec: float = ECHO_MEMORY_SEC) -> None:
        self._memory_sec = memory_sec
        self._items: collections.deque[tuple[float, str]] = collections.deque(maxlen=200)

    def add(self, text: str, now: float | None = None) -> None:
        if text and text.strip():
            self._items.append((time.monotonic() if now is None else now, text))

    def words(self, now: float | None = None) -> set[str]:
        now = time.monotonic() if now is None else now
        result: set[str] = set()
        for ts, text in self._items:
            if now - ts <= self._memory_sec:
                result.update(_words(text))
        return result


def new_words_text(text: str, spoken_words: set[str]) -> str:
    """Оставляет только слова, которых Джарвис сам не говорил (то есть не эхо)."""
    return " ".join(w for w in _words(text) if w not in spoken_words)


def looks_like_echo(text: str, spoken_words: set[str]) -> bool:
    words = _words(text)
    if not words:
        return True
    fresh = sum(1 for w in words if w not in spoken_words)
    return fresh == 0 or fresh / len(words) < ECHO_NEW_WORDS_MIN_SHARE


@dataclass(frozen=True)
class BargeInDecision:
    action: str  # "command" — выполнить команду, "stop" — замолчать, "ignore" — говорить дальше
    reason: str


def decide(text: str, spoken_words: set[str], wake_word_in) -> BargeInDecision:
    """Что делать с фразой, сказанной, пока Джарвис ещё говорит.

    wake_word_in(text) -> (было_обращение, команда) — разбор слова «Джарвис» из voice.py.
    """
    fresh = new_words_text(text, spoken_words)
    if not fresh:
        return BargeInDecision("ignore", "эхо собственного голоса")
    question = (text or "").strip().endswith("?")
    addressed, command = wake_word_in(fresh)
    if addressed:
        if not question and is_stop_request(command):
            return BargeInDecision("stop", "обращение по имени и просьба замолчать")
        return BargeInDecision("command", "обращение по имени")
    if not question and is_stop_request(fresh):
        return BargeInDecision("stop", "просьба замолчать")
    if looks_like_echo(text, spoken_words):
        return BargeInDecision("ignore", "эхо собственного голоса")
    return BargeInDecision("ignore", "фоновая речь без обращения по имени")


class SpeechLevelGate:
    """Порог начала фразы, пока Джарвис говорит.

    Запоминает уровень микрофона во время речи Джарвиса (остатки эха) и требует,
    чтобы голос пользователя был заметно громче. На ноутбуках с эхоподавлением
    остаётся почти обычный порог, на колонках без него — порог поднимается сам.
    """

    def __init__(self, window_blocks: int = LEVEL_WINDOW_BLOCKS) -> None:
        self._levels: collections.deque[float] = collections.deque(maxlen=window_blocks)
        # Для отчёта в журнале: самый громкий блок микрофона за текущий ответ Джарвиса
        self._loudest = 0.0
        self._noted = False

    def note(self, rms: float) -> None:
        """Блок микрофона, записанный, пока Джарвис говорит (и эхо, и голос пользователя)."""
        self._loudest = max(self._loudest, float(rms))
        self._noted = True

    def take_report(self, base: float) -> tuple[float, float, float] | None:
        """После ответа: (уровень эха, порог начала фразы, самый громкий блок); None — отчёт уже отдан."""
        if not self._noted:
            return None
        report = (self.echo_level(), self.start_threshold(base), self._loudest)
        self._loudest = 0.0
        self._noted = False
        return report

    def observe(self, rms: float) -> None:
        self._levels.append(float(rms))

    def echo_level(self) -> float:
        if len(self._levels) < 5:
            return 0.0
        return float(np.percentile(np.fromiter(self._levels, dtype=np.float64), 95))

    def start_threshold(self, base: float) -> float:
        return max(base, LEVEL_MIN_START, self.echo_level() * LEVEL_ECHO_FACTOR)

    def keep_threshold(self, base: float) -> float:
        return max(base, self.echo_level() * 1.3)
