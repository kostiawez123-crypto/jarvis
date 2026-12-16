"""Запасной голос без интернета: встроенный синтез речи Windows (SAPI, голоса OneCore).

Используется, когда edge-tts не отвечает. Фраза готовится за 50–300 мс прямо на
компьютере, поэтому Джарвис не молчит десятки секунд в ожидании сервиса Microsoft.

Голоса OneCore («Microsoft Pavel», «Microsoft Irina») есть в русской Windows 10/11.
Все обращения к COM идут из одного выделенного потока: объекты SAPI нельзя
передавать между потоками.
"""

from __future__ import annotations

import math
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from logger import get_logger

logger = get_logger(__name__)

ONECORE_VOICES_KEY = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices"
SAPI_VOICES_KEY = r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices"
# SpeechAudioFormatType: на каждую частоту 4 формата (8 бит моно/стерео, 16 бит моно/стерео)
_SAPI_FORMAT_16BIT_MONO = {8_000: 6, 11_025: 10, 12_000: 14, 16_000: 18, 22_050: 22, 24_000: 26, 44_100: 34, 48_000: 38}
_SAPI_RATE_STEP = 3 ** 0.1  # шаг SAPI Rate: +10 — втрое быстрее, -10 — втрое медленнее
_SAPI_BASE_RATE = 1  # голоса Windows по умолчанию говорят медленнее голосов edge-tts
_TARGET_PEAK = 0.9


def sapi_rate_for(rate_pct: int) -> int:
    """Переводит скорость edge-tts в процентах (+5, -20, ...) в шкалу SAPI от -10 до 10."""
    factor = max(0.34, 1.0 + rate_pct / 100.0)
    return max(-10, min(10, _SAPI_BASE_RATE + round(math.log(factor) / math.log(_SAPI_RATE_STEP))))


class WindowsSpeech:
    """Синтез речи через SAPI в массив float32. Создавайте через WindowsSpeech.create()."""

    def __init__(self, preferred_voice: str, sample_rate: int) -> None:
        self.sample_rate = int(sample_rate)
        self._preferred = preferred_voice.lower()
        self._format = _SAPI_FORMAT_16BIT_MONO[self.sample_rate]
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jarvis-windows-tts")
        self._local = threading.local()
        self.voice_name = self._executor.submit(self._init_voice).result(timeout=15)

    @classmethod
    def create(cls, preferred_voice: str, sample_rate: int) -> "WindowsSpeech | None":
        """Возвращает готовый синтезатор или None, если голосов Windows нет (или это не Windows)."""
        if sys.platform != "win32" or sample_rate not in _SAPI_FORMAT_16BIT_MONO:
            return None
        try:
            return cls(preferred_voice, sample_rate)
        except Exception as exc:
            logger.warning("Запасной голос Windows недоступен: %s: %s", type(exc).__name__, exc)
            return None

    def _init_voice(self) -> str:
        import comtypes
        import comtypes.client as cc

        comtypes.CoInitialize()
        voice = cc.CreateObject("SAPI.SpVoice")
        best = None
        for category in (ONECORE_VOICES_KEY, SAPI_VOICES_KEY):
            try:
                tokens = cc.CreateObject("SAPI.SpObjectTokenCategory")
                tokens.SetId(category, False)
                found = tokens.EnumerateTokens()
            except Exception:
                continue
            russian = []
            for i in range(found.Count):
                token = found.Item(i)
                desc = str(token.GetDescription())
                try:
                    lang = str(token.GetAttribute("Language")).lower()
                except Exception:
                    lang = ""
                if "russian" in desc.lower() or "419" in lang.split(";"):
                    russian.append((desc, token))
            preferred = [item for item in russian if self._preferred in item[0].lower()]
            best = (preferred or russian or [None])[0]
            if best is not None:
                break
        if best is None:
            raise RuntimeError("в Windows не установлен русский голос")
        voice.Voice = best[1]
        self._local.voice = voice
        return best[0]

    def _speak_to_pcm(self, text: str, rate_pct: int) -> np.ndarray:
        import comtypes.client as cc

        voice = self._local.voice
        stream = cc.CreateObject("SAPI.SpMemoryStream")
        fmt = cc.CreateObject("SAPI.SpAudioFormat")
        fmt.Type = self._format
        stream.Format = fmt
        voice.AudioOutputStream = stream
        voice.Rate = sapi_rate_for(rate_pct)
        voice.Speak(text, 0)  # 0 = синхронно, текст без XML-разметки
        raw = np.frombuffer(bytes(stream.GetData()), dtype=np.int16)
        pcm = raw.astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if peak > 1e-4:
            pcm *= np.float32(_TARGET_PEAK / peak)  # громкость как у edge-tts
        return pcm

    def synthesize(self, text: str, rate_pct: int = 0, timeout: float = 15.0) -> np.ndarray:
        return self._executor.submit(self._speak_to_pcm, text, rate_pct).result(timeout=timeout)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
