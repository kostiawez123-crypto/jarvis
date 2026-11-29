"""Скорость и громкость голоса, которые меняются командами «говори быстрее», «тише» и т. п.

Настройки сохраняются в файл (config.VOICE_SETTINGS_PATH) и переживают перезапуск.
Модуль не зависит от звука и сети.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

RATE_STEP_PCT = 10
RATE_MIN_PCT = -30
RATE_MAX_PCT = 45
VOLUME_STEP = 1.25  # «громче» = ×1.25
VOLUME_MIN_LEVEL = -4  # 1.25 ** -4 ≈ 0.41
VOLUME_MAX_LEVEL = 2  # 1.25 ** 2 ≈ 1.56

VOICE_ACTIONS: tuple[str, ...] = ("faster", "slower", "louder", "quieter", "reset")


def parse_rate_pct(rate: str) -> int:
    """'+5%' -> 5, '-10%' -> -10. Нераспознанное значение — 0."""
    match = re.fullmatch(r"\s*([+-]?\d{1,3})\s*%\s*", rate or "")
    return int(match.group(1)) if match else 0


def format_rate(pct: int) -> str:
    return f"{int(pct):+d}%"


@dataclass
class VoiceSettings:
    rate_pct: int
    volume_level: int = 0
    default_rate_pct: int = 0

    @property
    def rate(self) -> str:
        return format_rate(self.rate_pct)

    @property
    def volume_gain(self) -> float:
        return VOLUME_STEP ** self.volume_level

    @classmethod
    def load(cls, path: Path, default_rate: str) -> "VoiceSettings":
        default_pct = parse_rate_pct(default_rate)
        settings = cls(rate_pct=default_pct, volume_level=0, default_rate_pct=default_pct)
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return settings
        if isinstance(data, dict):
            rate = data.get("rate_pct")
            level = data.get("volume_level")
            if isinstance(rate, int) and not isinstance(rate, bool):
                settings.rate_pct = max(RATE_MIN_PCT, min(RATE_MAX_PCT, rate))
            if isinstance(level, int) and not isinstance(level, bool):
                settings.volume_level = max(VOLUME_MIN_LEVEL, min(VOLUME_MAX_LEVEL, level))
        return settings

    def save(self, path: Path) -> bool:
        path = Path(path)
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps({"rate_pct": self.rate_pct, "volume_level": self.volume_level}, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp, path)
            return True
        except OSError:
            return False

    def apply(self, action: str) -> tuple[bool, str]:
        """Меняет настройку. Возвращает (изменилось_ли, фразу_для_ответа)."""
        if action == "faster":
            if self.rate_pct >= RATE_MAX_PCT:
                return False, "Быстрее уже некуда, сэр."
            self.rate_pct = min(RATE_MAX_PCT, self.rate_pct + RATE_STEP_PCT)
            return True, "Хорошо, говорю быстрее."
        if action == "slower":
            if self.rate_pct <= RATE_MIN_PCT:
                return False, "Медленнее уже некуда, сэр."
            self.rate_pct = max(RATE_MIN_PCT, self.rate_pct - RATE_STEP_PCT)
            return True, "Хорошо, говорю медленнее."
        if action == "louder":
            if self.volume_level >= VOLUME_MAX_LEVEL:
                return False, "Это максимальная громкость, сэр."
            self.volume_level += 1
            return True, "Хорошо, говорю громче."
        if action == "quieter":
            if self.volume_level <= VOLUME_MIN_LEVEL:
                return False, "Тише уже некуда, сэр."
            self.volume_level -= 1
            return True, "Хорошо, говорю тише."
        if action == "reset":
            changed = self.rate_pct != self.default_rate_pct or self.volume_level != 0
            self.rate_pct = self.default_rate_pct
            self.volume_level = 0
            return changed, "Вернул обычный голос."
        raise ValueError(f"Неизвестное действие с голосом: {action}")


# Фразы для голосовых команд: сравниваются с нормализованной командой целиком,
# чтобы «расскажи медленнее про погоду» ушло к ИИ, а не меняло скорость.
_VOICE_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("faster", re.compile(r"(?:говори\s+|давай\s+|можно\s+)?(?:по)?быстрее(?:\s+говори)?(?:\s+пожалуйста)?")),
    ("slower", re.compile(r"(?:говори\s+|давай\s+|можно\s+)?(?:по)?медленнее(?:\s+говори)?(?:\s+пожалуйста)?")),
    ("louder", re.compile(r"(?:говори\s+|давай\s+|можно\s+|сделай\s+)?(?:по)?громче(?:\s+говори)?(?:\s+пожалуйста)?")),
    ("quieter", re.compile(r"(?:говори\s+|давай\s+|можно\s+|сделай\s+)?(?:по)?тише(?:\s+говори)?(?:\s+пожалуйста)?")),
    (
        "reset",
        re.compile(
            r"(?:говори\s+(?:нормально|как\s+обычно)|обычный\s+голос|верни\s+(?:обычный\s+)?голос|"
            r"сбрось\s+(?:настройки\s+)?голос\w*|обычная\s+(?:скорость|громкость))(?:\s+пожалуйста)?"
        ),
    ),
)


def parse_voice_command(command_norm: str) -> str | None:
    """«говори быстрее» -> 'faster', «потише» -> 'quieter'. Иначе None."""
    for action, pattern in _VOICE_COMMAND_PATTERNS:
        if pattern.fullmatch(command_norm or ""):
            return action
    return None
