"""Короткие звуковые сигналы голосового режима. Генерируются кодом, без файлов и сети.

- ``ack``      — «услышал, думаю»: команда принята и ушла к ИИ;
- ``thinking`` — тихий «тик», пока ИИ долго готовит ответ;
- ``cancel``   — нисходящий сигнал отмены.
"""

from __future__ import annotations

import numpy as np

# (частота, Гц; длительность, с; пауза после, с)
_CUE_NOTES: dict[str, tuple[tuple[float, float, float], ...]] = {
    "ack": ((880.0, 0.07, 0.03), (1320.0, 0.09, 0.0)),
    "thinking": ((660.0, 0.05, 0.0),),
    "cancel": ((660.0, 0.08, 0.03), (440.0, 0.11, 0.0)),
}

# Громкость относительно речи: сигнал должен быть заметным, но не резким
_CUE_LEVEL: dict[str, float] = {
    "ack": 0.22,
    "thinking": 0.10,
    "cancel": 0.20,
}

CUE_NAMES: tuple[str, ...] = tuple(_CUE_NOTES)


def _tone(freq: float, duration: float, sample_rate: int) -> np.ndarray:
    n = max(1, int(sample_rate * duration))
    t = np.arange(n, dtype=np.float32) / sample_rate
    # Основной тон и тихая октава выше: звучит мягче «чистого» синуса
    wave = np.sin(2 * np.pi * freq * t) + 0.25 * np.sin(4 * np.pi * freq * t)
    # Быстрая атака и плавное затухание — без щелчков на краях
    attack = max(1, int(sample_rate * 0.006))
    env = np.exp(-t * (5.0 / duration)).astype(np.float32)
    env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    env[-attack:] *= np.linspace(1.0, 0.0, attack, dtype=np.float32)
    return (wave * env).astype(np.float32)


def make_cue(name: str, sample_rate: int) -> np.ndarray:
    """Возвращает PCM сигнала (float32, моно). Неизвестное имя — ValueError."""
    if name not in _CUE_NOTES:
        raise ValueError(f"Неизвестный звуковой сигнал: {name}")
    parts: list[np.ndarray] = []
    for freq, duration, gap in _CUE_NOTES[name]:
        parts.append(_tone(freq, duration, sample_rate))
        if gap > 0:
            parts.append(np.zeros(int(sample_rate * gap), dtype=np.float32))
    pcm = np.concatenate(parts)
    peak = float(np.max(np.abs(pcm))) or 1.0
    return (pcm / peak * _CUE_LEVEL[name]).astype(np.float32)
