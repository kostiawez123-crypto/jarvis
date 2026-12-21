"""Перебивание Джарвиса голосом: разбор фраз и запись микрофона поверх его речи (без сети и звука)."""

import numpy as np
import pytest

import barge_in
import voice
from voice import VoiceLoop, extract_wake_command

SAID = "Сейчас в Кишинёве пятнадцать градусов тепла и солнечно. Завтра ожидается дождь."


def _spoken(text: str = SAID) -> set[str]:
    memory = barge_in.SpokenMemory()
    memory.add(text)
    return memory.words()


# --- Разбор фразы-перебивки -------------------------------------------------

@pytest.mark.parametrize("phrase", ["Стоп", "стоп, стоп!", "Ну всё, хватит.", "Помолчи, пожалуйста", "Подожди"])
def test_stop_phrases(phrase):
    assert barge_in.is_stop_phrase(phrase)


@pytest.mark.parametrize("phrase", ["", "стоп-кран это что такое вообще", "какая погода", "тише", "хватит ли денег"])
def test_not_stop_phrases(phrase):
    assert not barge_in.is_stop_phrase(phrase)


@pytest.mark.parametrize(
    "phrase",
    [
        "Да молчи уже, пожалуйста, закрой сеанс, я тебя прошу.",
        "Эй, хватит болтать",
        "Подожди, я сам посмотрю",
        "Стоп, это не то",
    ],
)
def test_longer_stop_requests(phrase):
    assert barge_in.is_stop_request(phrase)


@pytest.mark.parametrize(
    "phrase",
    [
        "стоп-кран это что такое вообще",
        "хватит ли денег на отпуск",
        "Стой, а где мои ключи?",
        "какая погода",
        "мне надо, чтобы ты замолчал, когда я говорю по телефону с мамой и с братом",
    ],
)
def test_not_stop_requests(phrase):
    assert not barge_in.is_stop_request(phrase)


def test_long_stop_request_interrupts_without_name():
    spoken = _spoken("Сэр, мы обсуждали ваши запросы. Если хотите задать вопрос, дайте знать.")
    phrase = "Да молчи уже, пожалуйста, закрой сеанс, я тебя прошу."
    assert barge_in.decide(phrase, spoken, extract_wake_command).action == "stop"


def test_question_with_stop_word_does_not_interrupt():
    assert barge_in.decide("Стой, а где мои ключи?", _spoken(), extract_wake_command).action == "ignore"


@pytest.mark.parametrize(
    "phrase, action",
    [
        ("Джарвис, стоп", "stop"),
        ("Хватит!", "stop"),
        ("Джарвис", "command"),
        ("Джарвис, а какая погода в Комрате?", "command"),
        ("Пятнадцать градусов тепла и солнечно", "ignore"),  # своё эхо
        ("Мам, я поставил чайник", "ignore"),  # разговор в комнате без обращения
    ],
)
def test_decide(phrase, action):
    assert barge_in.decide(phrase, _spoken(), extract_wake_command).action == action


def test_own_name_in_echo_does_not_interrupt():
    spoken = _spoken("Джарвис к вашим услугам, сэр.")
    assert barge_in.decide("Джарвис к вашим услугам", spoken, extract_wake_command).action == "ignore"


def test_stop_mixed_with_echo_still_stops():
    # Whisper слышит и хвост ответа, и «стоп» пользователя поверх него
    assert barge_in.decide("градусов тепла стоп", _spoken(), extract_wake_command).action == "stop"


def test_spoken_memory_forgets_old_phrases():
    memory = barge_in.SpokenMemory(memory_sec=10)
    memory.add("старая фраза", now=0.0)
    memory.add("новая", now=100.0)
    assert memory.words(now=105.0) == {"новая"}


def test_level_gate_rises_above_echo():
    gate = barge_in.SpeechLevelGate()
    assert gate.start_threshold(0.0045) == barge_in.LEVEL_MIN_START
    for _ in range(50):
        gate.observe(0.02)  # колонки без эхоподавления: эхо громкое
    assert gate.start_threshold(0.0045) == pytest.approx(0.06)
    assert gate.keep_threshold(0.0025) == pytest.approx(0.026)


def test_command_after_wake_word():
    assert VoiceLoop._command_after_wake("градусов тепла. Джарвис, а завтра?") == "а завтра"
    assert VoiceLoop._command_after_wake("какая погода, Джарвис") == "какая погода"


# --- Запись микрофона поверх речи -------------------------------------------

class FakeTTS:
    def __init__(self, speaking=True):
        self.speaking = speaking
        self.ducks: list[float] = []
        self.interrupted = 0

    @property
    def is_speaking(self):
        return self.speaking

    @property
    def has_pending(self):
        return self.speaking

    def duck(self, gain=1.0):
        self.ducks.append(gain)

    def interrupt(self):
        self.interrupted += 1
        self.speaking = False


class FakeAssistant:
    def __init__(self):
        self.commands: list[str] = []

    def handle_command(self, command):
        self.commands.append(command)
        return ""


def _block(level: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(voice.FRAME_SAMPLES) * level).astype(np.float32)


@pytest.fixture
def loop(monkeypatch):
    vl = VoiceLoop(FakeAssistant())
    vl._tts = FakeTTS()
    vl._tts_ready.set()
    vl._noise_floor = 0.0007
    monkeypatch.setattr(vl, "speak", lambda text: None)
    monkeypatch.setattr(vl, "play_cue", lambda name: None)
    vl.warm_ups = []
    monkeypatch.setattr(voice, "warm_up_connection", lambda: vl.warm_ups.append(1))
    return vl


def _feed(vl: VoiceLoop, blocks: list[tuple[float, bool]]) -> None:
    for level, during_speech in blocks:
        vl._audio_q.put_nowait((_block(level), during_speech))


def test_voice_over_speech_is_recorded_and_ducks(loop):
    # эхо почти вычищено микрофоном, затем пользователь говорит ~0,6 с и замолкает
    _feed(loop, [(0.0004, True)] * 20 + [(0.03, True)] * 20 + [(0.0004, True)] * 30)
    audio = loop._record_phrase(deadline=voice.time.monotonic() + 3, barge_in=True)
    assert audio is not None and audio.size > 0
    assert loop._last_phrase_overlapped
    assert loop._tts.ducks == [voice.config.VOICE_BARGE_IN_DUCK_GAIN]
    assert loop.warm_ups == [1], "соединение с Groq прогревается, как только началась фраза"


def test_echo_alone_is_not_recorded(loop):
    _feed(loop, [(0.0015, True)] * 60)
    audio = loop._record_phrase(deadline=voice.time.monotonic() + 0.5, barge_in=True)
    assert audio is not None and audio.size == 0
    assert loop._tts.ducks == []
    assert loop.warm_ups == [], "на эхо и тишину соединение не трогаем"


def test_without_barge_in_speech_time_is_ignored(loop):
    _feed(loop, [(0.03, True)] * 30)
    audio = loop._record_phrase(deadline=voice.time.monotonic() + 0.5, barge_in=False)
    assert audio is not None and audio.size == 0
    assert not loop._last_phrase_overlapped


def test_overlapped_stop_interrupts_without_new_command(loop):
    assert loop._handle_overlapped_phrase("Джарвис, хватит") == "stopped"
    assert loop._tts.interrupted >= 1
    assert loop.assistant.commands == []


def test_overlapped_command_interrupts_and_runs(loop):
    loop._spoken.add(SAID)
    loop._handle_overlapped_phrase("градусов тепла. Джарвис, открой калькулятор")
    assert loop._tts.interrupted >= 1
    assert loop.assistant.commands == ["открой калькулятор"]


def test_background_talk_does_not_interrupt(loop):
    assert loop._handle_overlapped_phrase("Мам, я поставил чайник") == "ignored"
    assert loop._tts.interrupted == 0


def test_phrase_ending_after_answer_goes_normal_way_but_echo_is_dropped(loop):
    loop._tts.speaking = False
    loop._spoken.add(SAID)
    assert loop._handle_overlapped_phrase("Завтра ожидается дождь") == "ignored"
    assert loop._handle_overlapped_phrase("а послезавтра?") is None


def test_echo_report_is_logged_once_after_reply(loop, caplog):
    import logging

    caplog.set_level(logging.INFO, logger="voice")
    loop._tts.speaking = False
    # ответ Джарвиса: эхо в микрофоне, затем тишина после ответа
    _feed(loop, [(0.004, True)] * 30 + [(0.0004, False)] * 10)
    loop._record_phrase(deadline=voice.time.monotonic() + 0.5, barge_in=True)
    reports = [r.getMessage() for r in caplog.records if "[перебивание]" in r.getMessage()]
    assert len(reports) == 1
    assert "без очистки звука" in reports[0]


def test_speech_level_gate_report():
    gate = barge_in.SpeechLevelGate()
    assert gate.take_report(0.001) is None
    for level in [0.01] * 20:
        gate.observe(level)
        gate.note(level)
    gate.note(0.05)
    echo, threshold, loudest = gate.take_report(0.001)
    assert echo == pytest.approx(0.01)
    assert threshold == pytest.approx(0.01 * barge_in.LEVEL_ECHO_FACTOR)
    assert loudest == pytest.approx(0.05)
    assert gate.take_report(0.001) is None
