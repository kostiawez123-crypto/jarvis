"""Кэш озвученных фраз на диске.

Короткие фразы («Слушаю вас.», приветствия, «Операция отменена.») синтезируются один раз,
а потом звучат мгновенно и даже без интернета. Ключ кэша включает голос, скорость и высоту,
поэтому после «говори быстрее» фразы перезаписываются уже с новой скоростью.
"""

from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

from logger import get_logger

logger = get_logger(__name__)

_MEMORY_ITEMS = 64


class PhraseCache:
    """Потокобезопасный кэш PCM: последние фразы в памяти, остальные — в .npy (int16) на диске."""

    def __init__(self, directory: Path, max_files: int = 300, max_chars: int = 120) -> None:
        self.directory = Path(directory)
        self.max_files = max(1, int(max_files))
        self.max_chars = int(max_chars)
        self._memory: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()
        self._writes_since_prune = 0
        self._disabled = False

    def accepts(self, text: str) -> bool:
        return not self._disabled and 0 < len(text.strip()) <= self.max_chars

    @staticmethod
    def make_key(text: str, voice: str, rate: str, pitch: str, sample_rate: int) -> str:
        raw = f"{voice}|{rate}|{pitch}|{int(sample_rate)}|{text.strip()}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.directory / f"{key}.npy"

    def _remember(self, key: str, pcm: np.ndarray) -> None:
        self._memory[key] = pcm
        self._memory.move_to_end(key)
        while len(self._memory) > _MEMORY_ITEMS:
            self._memory.popitem(last=False)

    def get(self, key: str) -> np.ndarray | None:
        with self._lock:
            pcm = self._memory.get(key)
            if pcm is not None:
                self._memory.move_to_end(key)
                return pcm
        if self._disabled:
            return None
        path = self._path(key)
        try:
            data = np.load(path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        pcm = (data.astype(np.float32) / 32767.0) if data.dtype == np.int16 else data.astype(np.float32)
        try:
            os.utime(path)  # свежие фразы не попадают под очистку старых
        except OSError:
            pass
        with self._lock:
            self._remember(key, pcm)
        return pcm

    def put(self, key: str, pcm: np.ndarray) -> None:
        if pcm.size == 0:
            return
        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        with self._lock:
            self._remember(key, pcm)
        if self._disabled:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            tmp = self.directory / f"{key}.tmp.npy"
            np.save(tmp, (np.clip(pcm, -1.0, 1.0) * 32767).astype(np.int16), allow_pickle=False)
            os.replace(tmp, self._path(key))
        except OSError as exc:
            # Нет прав на запись или диск заполнен: работаем дальше только с памятью
            self._disabled = True
            logger.warning("Кэш фраз отключён: не удалось записать в %s (%s).", self.directory, exc)
            return
        with self._lock:
            self._writes_since_prune += 1
            need_prune = self._writes_since_prune >= 20
            if need_prune:
                self._writes_since_prune = 0
        if need_prune:
            self.prune()

    def prune(self) -> int:
        """Удаляет самые давно использованные файлы сверх max_files. Возвращает число удалённых."""
        try:
            files = sorted(self.directory.glob("*.npy"), key=lambda p: p.stat().st_mtime)
        except OSError:
            return 0
        extra = files[: max(0, len(files) - self.max_files)]
        removed = 0
        for path in extra:
            try:
                path.unlink()
                removed += 1
            except OSError:
                pass
        return removed
