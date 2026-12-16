"""Римские цифры вслух: «Пётр I» -> «Пётр первый», «в XXI веке» -> «в двадцать первом веке».

Без этого синтезатор читает «III» как английские буквы («ай-ай-ай»). Римскими цифрами
почти всегда пишут порядковые числа (века, монархи, главы, съезды, олимпиады), поэтому
число читается порядковым, а его падеж и род берутся из соседнего слова:
  * существительное из словаря рядом («XXI веке», «главе III», «II половины»);
  * имя перед числом («Петра I», «Екатерине II»);
  * прилагательное после числа («II мировой войны», «XXXIII Олимпийские игры»);
  * окончание через дефис («XX-го века»);
  * иначе мужской род, именительный падеж («Генрих III», «акт III»).

Чтобы не трогать английские слова и сокращения («I love», «XL», «CV»), число меняется
только в русском тексте, а однобуквенное (I, V, X) — только рядом с русским словом. Поддерживаются числа от 1 до 399 (буквы I, V, X, L, C).
"""

from __future__ import annotations

import re

__all__ = ["ordinal_ru", "roman_to_int", "romans_to_words"]

# --- Порядковые числительные ----------------------------------------------------

# Формы: m — мужской, f — женский, n — средний род, pl — множественное число;
# падежи: nom, gen, dat, ins, prep, acc; f_obl — косвенные падежи женского рода (одна форма).
_HARD_ENDINGS = {
    "m_gen": "ого", "m_dat": "ому", "m_ins": "ым", "m_prep": "ом",
    "f_nom": "ая", "f_acc": "ую", "f_obl": "ой", "n_nom": "ое",
    "pl_nom": "ые", "pl_gen": "ых", "pl_dat": "ым", "pl_ins": "ыми",
}
_THIRD = {
    "m_nom": "третий", "m_gen": "третьего", "m_dat": "третьему", "m_ins": "третьим", "m_prep": "третьем",
    "f_nom": "третья", "f_acc": "третью", "f_obl": "третьей", "n_nom": "третье",
    "pl_nom": "третьи", "pl_gen": "третьих", "pl_dat": "третьим", "pl_ins": "третьими",
}
# Основа и окончание мужского рода в именительном падеже
_ORDINAL_STEMS: dict[int, tuple[str, str]] = {
    1: ("перв", "ый"), 2: ("втор", "ой"), 4: ("четвёрт", "ый"), 5: ("пят", "ый"),
    6: ("шест", "ой"), 7: ("седьм", "ой"), 8: ("восьм", "ой"), 9: ("девят", "ый"),
    10: ("десят", "ый"), 11: ("одиннадцат", "ый"), 12: ("двенадцат", "ый"), 13: ("тринадцат", "ый"),
    14: ("четырнадцат", "ый"), 15: ("пятнадцат", "ый"), 16: ("шестнадцат", "ый"),
    17: ("семнадцат", "ый"), 18: ("восемнадцат", "ый"), 19: ("девятнадцат", "ый"),
    20: ("двадцат", "ый"), 30: ("тридцат", "ый"), 40: ("сороков", "ой"), 50: ("пятидесят", "ый"),
    60: ("шестидесят", "ый"), 70: ("семидесят", "ый"), 80: ("восьмидесят", "ый"),
    90: ("девяност", "ый"), 100: ("сот", "ый"), 200: ("двухсот", "ый"), 300: ("трёхсот", "ый"),
}
_CARD_TENS = {20: "двадцать", 30: "тридцать", 40: "сорок", 50: "пятьдесят", 60: "шестьдесят",
              70: "семьдесят", 80: "восемьдесят", 90: "девяносто"}
_CARD_HUNDREDS = {100: "сто", 200: "двести", 300: "триста"}


def _ordinal_word(n: int, form: str) -> str:
    if n == 3:
        return _THIRD[form]
    stem, m_nom = _ORDINAL_STEMS[n]
    return stem + (m_nom if form == "m_nom" else _HARD_ENDINGS[form])


def ordinal_ru(n: int, form: str = "m_nom") -> str:
    """Порядковое числительное 1–399 словами: ordinal_ru(21, "m_prep") -> «двадцать первом»."""
    if not 1 <= n <= 399:
        raise ValueError(f"поддерживаются числа 1–399, получено {n}")
    hundreds, rest = n // 100 * 100, n % 100
    if rest == 0:
        return _ordinal_word(hundreds, form)
    words = [_CARD_HUNDREDS[hundreds]] if hundreds else []
    if rest < 20 or rest % 10 == 0:
        words.append(_ordinal_word(rest, form))
    else:
        words += [_CARD_TENS[rest // 10 * 10], _ordinal_word(rest % 10, form)]
    return " ".join(words)


# --- Римские цифры ----------------------------------------------------------------

_STRICT_ROMAN_RE = re.compile(r"C{0,3}(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})")
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
# Сокращения, которые выглядят как римские числа, но обычно ими не являются
# и одиночные C и L («витамин C», «размер L»)
_NOT_NUMBERS = frozenset({"C", "L", "XL", "CV", "CC", "LV", "CI", "LI", "CL"})


def roman_to_int(token: str) -> int | None:
    """«XIV» -> 14; None, если это не правильно записанное римское число 1–399."""
    if not token or not _STRICT_ROMAN_RE.fullmatch(token):
        return None
    total = 0
    for i, ch in enumerate(token):
        value = _ROMAN_VALUES[ch]
        if i + 1 < len(token) and _ROMAN_VALUES[token[i + 1]] > value:
            total -= value
        else:
            total += value
    return total


# --- Падеж и род по соседним словам -------------------------------------------------

def _decline_masc(lemma: str, soft: bool = False) -> dict[str, str]:
    """Неодушевлённое существительное мужского рода: век, съезд; soft — на -ь (уровень)."""
    if soft:
        base = lemma[:-1]
        if base.endswith("ен"):  # уровень -> уровня
            base = base[:-2] + "н"
        sg = {lemma: "m_nom", base + "я": "m_gen", base + "ю": "m_dat", base + "ем": "m_ins", base + "е": "m_prep"}
        pl = {base + "ей": "m_gen", base + "ям": "m_dat", base + "ями": "m_ins", base + "ях": "m_prep"}
    else:
        sg = {lemma: "m_nom", lemma + "а": "m_gen", lemma + "у": "m_dat", lemma + "ом": "m_ins", lemma + "е": "m_prep"}
        pl = {lemma + "ов": "m_gen", lemma + "ам": "m_dat", lemma + "ами": "m_ins", lemma + "ах": "m_prep"}
    return {**pl, **sg}


def _decline_fem(lemma: str) -> dict[str, str]:
    """Существительное женского рода на -а, -я, -ия или -ь."""
    if lemma.endswith("ь"):
        base = lemma[:-1]
        forms = {lemma: "f_nom", base + "и": "f_obl", base + "ью": "f_obl"}
        pl = {base + "ей": "f_obl", base + "ям": "f_obl", base + "ями": "f_obl", base + "ях": "f_obl"}
    else:
        base = lemma[:-1]
        soft = lemma.endswith("я")
        forms = {
            lemma: "f_nom",
            base + ("ю" if soft else "у"): "f_acc",
            base + ("и" if soft or base[-1] in "гкхжшчщ" else "ы"): "f_obl",
            base + ("и" if lemma.endswith("ия") else "е"): "f_obl",
            base + ("ей" if soft else "ой"): "f_obl",
        }
        pl = {base + ("ям" if soft else "ам"): "f_obl", base + ("ями" if soft else "ами"): "f_obl",
              base + ("ях" if soft else "ах"): "f_obl"}
    return {**pl, **forms}


def _decline_neut(lemma: str) -> dict[str, str]:
    """Существительное среднего рода на -ие: тысячелетие."""
    base = lemma[:-1]
    return {lemma: "n_nom", base + "я": "m_gen", base + "ю": "m_dat", base + "ем": "m_ins", base + "и": "m_prep",
            base + "й": "m_gen", base + "ям": "m_dat", base + "ями": "m_ins", base + "ях": "m_prep"}


_MASC_NOUNS = ("век", "съезд", "созыв", "том", "раздел", "класс", "квартал", "чемпионат", "турнир", "форум",
               "конгресс", "этап", "сезон", "пленум", "собор", "акт", "пункт", "параграф", "курс", "тур",
               "фестиваль", "легион", "полк", "батальон", "интернационал", "рейх", "конкурс", "выпуск")
_FEM_NOUNS = ("глава", "часть", "половина", "олимпиада", "сессия", "династия", "конференция", "четверть",
              "степень", "категория", "группа", "дума", "республика", "империя", "редакция", "симфония",
              "книга", "серия", "лига", "сцена", "палата", "армия", "спартакиада", "партия")
_NEUT_NOUNS = ("тысячелетие", "столетие", "полугодие", "издание", "собрание", "отделение")


def _build_noun_forms() -> dict[str, str]:
    forms: dict[str, str] = {}
    for lemma in _NEUT_NOUNS:
        forms.update(_decline_neut(lemma))
    for lemma in _FEM_NOUNS:
        forms.update(_decline_fem(lemma))
    for lemma in _MASC_NOUNS:
        forms.update(_decline_masc(lemma, soft=lemma.endswith("ь")))
    forms.update({"века": "m_gen", "веков": "m_gen", "векам": "m_dat", "веками": "m_ins", "веках": "m_prep"})
    return forms


_NOUN_FORMS = _build_noun_forms()

# Окончания прилагательных после числа: «II мировой войны», «III Всероссийский съезд»
_ADJ_ENDINGS = (
    ("ыми", "pl_ins"), ("ими", "pl_ins"), ("ого", "m_gen"), ("его", "m_gen"), ("ому", "m_dat"), ("ему", "m_dat"),
    ("ых", "pl_gen"), ("их", "pl_gen"), ("ые", "pl_nom"), ("ие", "pl_nom"), ("ая", "f_nom"), ("яя", "f_nom"),
    ("ую", "f_acc"), ("юю", "f_acc"), ("ое", "n_nom"), ("ее", "n_nom"), ("ой", "f_obl"), ("ей", "f_obl"),
    ("ый", "m_nom"), ("ий", "m_nom"), ("ым", "m_ins"), ("им", "m_ins"), ("ом", "m_prep"), ("ем", "m_prep"),
)
# Окончание через дефис: «XX-го», «XXI-м», «II-я»
_SUFFIX_FORMS = {"й": "m_nom", "ый": "m_nom", "ой": "m_nom", "ий": "m_nom", "го": "m_gen", "ого": "m_gen",
                 "его": "m_gen", "му": "m_dat", "ому": "m_dat", "ему": "m_dat", "м": "m_prep", "ом": "m_prep",
                 "ем": "m_prep", "ым": "m_ins", "им": "m_ins", "я": "f_nom", "ая": "f_nom", "ю": "f_acc",
                 "ую": "f_acc", "е": "n_nom", "ое": "n_nom", "х": "pl_gen", "ых": "pl_gen", "ми": "pl_ins"}

_FEM_NAMES = ("Екатерина", "Елизавета", "Анна", "Мария", "Виктория", "Изабелла", "Маргарита", "Кристина",
              "Елена", "Ольга", "Софья", "Жанна", "Иоанна", "Беатрикс", "Луиза", "Христина")
_FEM_STEMS = frozenset(name[:-1] for name in _FEM_NAMES)
_NAME_CASE_ENDINGS = ("ой", "ей", "ою", "а", "я", "ы", "и", "е", "у", "ю")
# Слова с заглавной буквы, которые не являются именами
_NOT_NAMES = frozenset({
    "После", "Перед", "Около", "Через", "Для", "Среди", "Кроме", "Возле", "Против", "Между", "Под", "Над",
    "При", "Про", "Без", "Это", "Эти", "Этот", "Эта", "Все", "Весь", "Вся", "Как", "Так", "Уже", "Ещё",
    "Еще", "Также", "Тоже", "Даже", "Только", "Почти", "Где", "Когда", "Где-то", "Сейчас", "Сегодня",
    "Затем", "Потом", "Тогда", "Или", "Либо", "Начиная", "Именно", "Вот",
})
_VERB_LIKE = ("те", "ть", "ся", "сь")


def _name_form(word: str) -> str | None:
    """Падеж и род по имени перед числом: «Петра» -> m_gen, «Екатерине» -> f_obl."""
    if len(word) < 3 or not word[0].isupper() or word in _NOT_NAMES or word.lower().endswith(_VERB_LIKE):
        return None
    if word in _FEM_NAMES or any(word.endswith(e) and word[: -len(e)] in _FEM_STEMS for e in _NAME_CASE_ENDINGS):
        if word.endswith(("а", "я")):
            return "f_nom"
        return "f_acc" if word.endswith(("у", "ю")) else "f_obl"
    if word.endswith(("ом", "ем", "ём")):
        return "m_ins"
    if word.endswith(("а", "я")):
        return "m_gen"
    if word.endswith(("у", "ю")):
        return "m_dat"
    return "m_prep" if word.endswith("е") else "m_nom"


def _adjective_form(word: str) -> str | None:
    if len(word) < 4:
        return None
    low = word.lower()
    return next((form for ending, form in _ADJ_ENDINGS if low.endswith(ending)), None)


_CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
_PREV_WORD_RE = re.compile(r"([А-Яа-яЁё][А-Яа-яЁё-]*)[ \t]+$")
_NEXT_WORD_RE = re.compile(r"[ \t]+([А-Яа-яЁё][А-Яа-яЁё-]*)")
_NUMERAL_RE = re.compile(
    r"(?<![\w-])([IVXLC]+)(?:[ \t]*[-–—][ \t]*([IVXLC]+))?(?:-([а-яё]{1,3}))?(?![\w])"
)


def _choose_form(prev: str | None, nxt: str | None, suffix: str | None) -> str:
    if nxt and nxt.lower() in _NOUN_FORMS:  # «XXI веке», «II половины»
        return _NOUN_FORMS[nxt.lower()]
    if prev and prev.lower() in _NOUN_FORMS:  # «главе III», «том II»
        return _NOUN_FORMS[prev.lower()]
    if suffix and suffix in _SUFFIX_FORMS:
        return _SUFFIX_FORMS[suffix]
    if prev and (form := _name_form(prev)):  # «Петра I», «Екатерине II»
        return form
    if nxt and (form := _adjective_form(nxt)):  # «II мировой войны»
        return form
    return "m_nom"


def romans_to_words(text: str) -> str:
    """Заменяет римские числа рядом с русскими словами на порядковые числительные."""

    def repl(m: re.Match[str]) -> str:
        first, second, suffix = m.group(1), m.group(2), m.group(3)
        values = [roman_to_int(first)] + ([roman_to_int(second)] if second else [])
        if any(v is None for v in values) or first in _NOT_NUMBERS or (second in _NOT_NUMBERS):
            return m.group(0)
        prev_m = _PREV_WORD_RE.search(text, 0, m.start())
        next_m = _NEXT_WORD_RE.match(text, m.end())
        prev = prev_m.group(1) if prev_m and prev_m.end() == m.start() else None
        nxt = next_m.group(1) if next_m else None
        if prev is None and nxt is None and (len(first) < 2 or not _CYRILLIC_RE.search(text)):
            return m.group(0)  # «I» без русских слов рядом или английский текст
        form = _choose_form(prev, nxt, suffix)
        return " — ".join(ordinal_ru(v, form) for v in values)  # type: ignore[arg-type]

    return _NUMERAL_RE.sub(repl, text)
