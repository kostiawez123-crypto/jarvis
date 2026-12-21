"""Распознавание на компьютере и нейросетевое определение речи (без сети, микрофона и настоящих моделей)."""

import io
import tarfile

import httpx
import numpy as np
import openai
import pytest

import events
import local_stt
import vad
import voice
from health import AI, NETWORK, STT, HealthMonitor
from voice import VoiceLoop


# --- Silero VAD: окна по 512 отсчётов --------------------------------------------

class _ScriptedModel:
    """Подделка sherpa_onnx.VadModel: отвечает по списку и запоминает длины окон."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.windows: list[int] = []
        self.resets = 0

    def is_speech(self, window):
        self.windows.append(len(window))
        return self.answers.pop(0) if self.answers else False

    def reset(self):
        self.resets += 1


def test_detector_collects_512_sample_windows():
    model = _ScriptedModel([True, False])
    detector = vad.SpeechDetector(model.is_speech, model.reset)
    block = np.zeros(voice.FRAME_SAMPLES, dtype=np.float32)  # 480 отсчётов — меньше окна
    assert detector.is_speech(block) is False  # окна ещё нет, решения модели тоже
    assert model.windows == []
    assert detector.is_speech(block) is True  # 960 отсчётов -> одно окно, в нём речь
    assert model.windows == [vad.WINDOW]
    assert detector.is_speech(block) is False  # 448 + 480 -> одно окно, в нём «нет речи»
    assert model.windows == [vad.WINDOW, vad.WINDOW]
    model.answers = [True]
    assert detector.is_speech(block) is True  # 416 + 480 -> окно с речью
    assert detector.is_speech(np.zeros(10, dtype=np.float32)) is True  # окна нет — держится прошлое решение
    assert len(model.windows) == 3


def test_detector_reset_drops_buffer_and_model_state():
    model = _ScriptedModel([True])
    detector = vad.SpeechDetector(model.is_speech, model.reset)
    detector.is_speech(np.zeros(400, dtype=np.float32))
    detector.reset()
    assert model.resets == 1
    assert detector.is_speech(np.zeros(400, dtype=np.float32)) is False
    assert model.windows == []  # 400 + 400 не собрали окно: буфер сброшен


# --- Запись фразы с Silero ----------------------------------------------------------

class _BlockVad:
    """Подделка SpeechDetector: решение на каждый блок микрофона по списку."""

    def __init__(self, answers):
        self.answers = list(answers)

    def is_speech(self, block):
        return self.answers.pop(0) if self.answers else False

    def reset(self):
        pass


class _Assistant:
    def handle_command(self, command):
        return ""


def _block(level: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(voice.FRAME_SAMPLES) * level).astype(np.float32)


@pytest.fixture
def loop():
    vl = VoiceLoop(_Assistant())
    vl._noise_floor = 0.0007
    return vl


def _feed(vl, levels):
    for i, level in enumerate(levels):
        vl._audio_q.put_nowait((_block(level, i), False))


def _record(vl, sec=1.5):
    return vl._record_phrase(deadline=voice.time.monotonic() + sec)


def test_loud_noise_without_voice_is_not_recorded(loop):
    # Громко (вентилятор, музыка), но Silero не слышит голоса: раньше это была бы «фраза»
    loop._vad = _BlockVad([False] * 60)
    _feed(loop, [0.05] * 60)
    audio = _record(loop)
    assert audio is not None and audio.size == 0


def test_loud_noise_was_recorded_before_vad(loop):
    _feed(loop, [0.05] * 60)
    audio = _record(loop)
    assert audio is not None and audio.size > 0


def test_quiet_speech_is_recorded_with_vad(loop):
    # Тихая речь (ниже прежнего порога 0,0045) — Silero её слышит
    level = 0.0038
    loop._vad = _BlockVad([False] * 10 + [True] * 30 + [False] * 40)
    _feed(loop, [0.0005] * 10 + [level] * 30 + [0.0005] * 40)
    audio = _record(loop, sec=3)
    assert audio is not None and audio.size > 0


def test_quiet_speech_was_missed_before_vad(loop):
    _feed(loop, [0.0005] * 10 + [0.0038] * 30 + [0.0005] * 40)
    audio = _record(loop, sec=3)
    assert audio is not None and audio.size == 0


def test_phrase_ends_on_noise_without_voice(loop):
    # Человек договорил, а вентилятор шумит дальше: фраза заканчивается, а не тянется до 12 с
    loop._vad = _BlockVad([True] * 30 + [False] * 200)
    _feed(loop, [0.03] * 30 + [0.03] * 200)
    audio = _record(loop, sec=10)
    assert audio is not None
    assert 0 < audio.size < 2.5 * voice.STT_SAMPLE_RATE


def test_phrase_ends_sooner_with_vad(loop):
    # С Silero конец фразы надёжен, поэтому тишину после неё ждём короче (0,55 с вместо 0,7 с)
    speech, silence = 30, 40
    loop._vad = _BlockVad([True] * speech + [False] * silence)
    _feed(loop, [0.03] * speech + [0.0005] * silence)
    assert _record(loop, sec=5).size > 0
    waited = silence - loop._audio_q.qsize()
    assert waited == round(voice.END_SILENCE_SEC_VAD / voice.FRAME_SEC)


def test_phrase_end_without_vad_waits_longer(loop):
    speech, silence = 30, 40
    _feed(loop, [0.03] * speech + [0.0005] * silence)
    assert _record(loop, sec=5).size > 0
    waited = silence - loop._audio_q.qsize()
    assert waited == round(voice.END_SILENCE_SEC / voice.FRAME_SEC)


def test_broken_vad_falls_back_to_loudness(loop):
    class Broken(_BlockVad):
        def is_speech(self, block):
            raise RuntimeError("модель повреждена")

    loop._vad = Broken([])
    _feed(loop, [0.0005] * 5 + [0.03] * 30 + [0.0005] * 40)
    audio = _record(loop, sec=3)
    assert audio is not None and audio.size > 0
    assert loop._vad is None


# --- Распознавание: Groq или компьютер ------------------------------------------------

class _LocalRecognizer:
    name = "на компьютере (тест)"

    def __init__(self, text="Джарвис, который час?"):
        self.text = text
        self.calls = 0

    def transcribe(self, audio, sample_rate=16000):
        self.calls += 1
        return self.text


SPEECH = np.ones(voice.STT_SAMPLE_RATE, dtype=np.float32) * 0.05


@pytest.fixture
def stt_loop(monkeypatch):
    monitor = HealthMonitor(events.EventBus())
    monkeypatch.setattr(voice, "health", monitor)
    monkeypatch.setattr(voice.config, "STT_LOCAL_MODE", "fallback")
    vl = VoiceLoop(_Assistant())
    vl.waits = []
    monkeypatch.setattr(vl._stop, "wait", lambda sec=None: vl.waits.append(sec) or False)
    vl.monitor = monitor
    return vl


def _offline(*_args, **_kwargs):
    raise openai.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))


def test_cloud_failure_falls_back_to_local_without_waiting(stt_loop, monkeypatch):
    stt_loop._local_stt = _LocalRecognizer()
    monkeypatch.setattr(stt_loop, "_transcribe", _offline)
    assert stt_loop._transcribe_safely(SPEECH, "тест") == "Джарвис, который час?"
    assert stt_loop.waits == []
    snap = stt_loop.monitor.snapshot()
    assert snap[NETWORK].ok is False
    assert snap[STT].ok is True and "компьютере" in snap[STT].detail


def test_while_groq_is_down_cloud_is_not_tried(stt_loop, monkeypatch):
    stt_loop._local_stt = _LocalRecognizer()
    stt_loop.monitor.report(NETWORK, False, "нет связи")
    monkeypatch.setattr(stt_loop, "_transcribe", lambda audio: pytest.fail("Groq не должен вызываться"))
    assert stt_loop._transcribe_safely(SPEECH, "тест") == "Джарвис, который час?"


def test_groq_is_used_again_when_it_is_back(stt_loop, monkeypatch):
    local = _LocalRecognizer()
    stt_loop._local_stt = local
    stt_loop.monitor.report(AI, False, "лимит")
    stt_loop.monitor.report_ai_ok()  # проверка связи увидела, что Groq снова отвечает
    monkeypatch.setattr(stt_loop, "_transcribe", lambda audio: "из облака")
    assert stt_loop._transcribe_safely(SPEECH, "тест") == "из облака"
    assert local.calls == 0
    assert stt_loop.monitor.snapshot()[STT].detail == "Groq Whisper"


def test_always_mode_never_uses_cloud(stt_loop, monkeypatch):
    monkeypatch.setattr(voice.config, "STT_LOCAL_MODE", "always")
    stt_loop._local_stt = _LocalRecognizer()
    monkeypatch.setattr(stt_loop, "_transcribe", lambda audio: pytest.fail("Groq не должен вызываться"))
    assert stt_loop._transcribe_safely(SPEECH, "тест") == "Джарвис, который час?"


def test_without_local_model_waits_like_before(stt_loop, monkeypatch):
    monkeypatch.setattr(stt_loop, "_transcribe", _offline)
    assert stt_loop._transcribe_safely(SPEECH, "тест") is None
    assert stt_loop.waits == [voice.STT_ERROR_BACKOFF_START_SEC]
    snap = stt_loop.monitor.snapshot()
    assert snap[STT].ok is False and "ещё не готова" in snap[STT].detail


def test_local_result_is_filtered_like_whisper(stt_loop):
    stt_loop._local_stt = _LocalRecognizer("Продолжение следует...")
    stt_loop.monitor.report(NETWORK, False, "нет связи")
    assert stt_loop._transcribe_safely(SPEECH, "тест") == ""
    assert stt_loop._transcribe_safely(np.zeros(800, dtype=np.float32), "тест") == ""


def test_local_failure_returns_none(stt_loop):
    class Broken(_LocalRecognizer):
        def transcribe(self, audio, sample_rate=16000):
            raise RuntimeError("сбой onnxruntime")

    stt_loop._local_stt = Broken()
    stt_loop.monitor.report(NETWORK, False, "нет связи")
    assert stt_loop._transcribe_safely(SPEECH, "тест") is None
    assert stt_loop.monitor.snapshot()[STT].ok is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [("off", "off"), ("ALWAYS", "always"), (" fallback ", "fallback"), ("что-то", "fallback"), ("", "off")],
)
def test_mode_parsing(monkeypatch, value, expected):
    monkeypatch.setattr(local_stt.config, "STT_LOCAL_MODE", value)
    assert local_stt.mode() == expected


# --- Скачивание моделей ----------------------------------------------------------------

MODEL = "sherpa-onnx-nemo-ctc-test-2025-01-01"


def _tar_bz2(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _client(content: bytes, seen: list[str] | None = None) -> httpx.Client:
    def handler(request):
        if seen is not None:
            seen.append(str(request.url))
        return httpx.Response(200, content=content)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_keeps_only_model_files(tmp_path):
    archive = _tar_bz2({
        f"{MODEL}/model.int8.onnx": b"m" * 2_000_000,
        f"{MODEL}/tokens.txt": b"a 0\n",
        f"{MODEL}/LICENSE": b"MIT",
        f"{MODEL}/test_wavs/example.wav": b"wav",
        f"{MODEL}/export.py": b"print()",
        "evil.txt": b"x",
    })
    seen: list[str] = []
    path = local_stt.download_model(MODEL, tmp_path, client=_client(archive, seen))
    assert seen == [local_stt.MODEL_URL_TEMPLATE.format(model=MODEL)]
    assert sorted(p.name for p in path.iterdir()) == ["LICENSE", "model.int8.onnx", "tokens.txt"]
    assert local_stt.is_installed(MODEL, tmp_path)
    assert not (tmp_path / "evil.txt").exists()
    assert [p.name for p in tmp_path.iterdir()] == [MODEL]  # временная папка убрана


def test_download_without_model_fails_cleanly(tmp_path):
    archive = _tar_bz2({f"{MODEL}/tokens.txt": b"a 0\n"})
    with pytest.raises(RuntimeError, match="model.int8.onnx"):
        local_stt.download_model(MODEL, tmp_path, client=_client(archive))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["../evil", "vosk-model-small-ru", "sherpa-onnx-zipformer-ru-2025-04-20"])
def test_unsupported_model_name_is_rejected(tmp_path, name):
    with pytest.raises(ValueError):
        local_stt.download_model(name, tmp_path)


def test_vad_model_download(tmp_path):
    seen: list[str] = []
    path = vad.download_model(tmp_path, client=_client(b"v" * 200_000, seen))
    assert seen == [vad.MODEL_URL]
    assert path == tmp_path / vad.MODEL_FILE and vad.is_installed(tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == [vad.MODEL_FILE]


# --- Ослышки «Джарвис» ----------------------------------------------------------------

@pytest.mark.parametrize(
    ("heard", "command"),
    [
        ("Джарес, какая погода завтра в Кишинёве", "какая погода завтра в Кишинёве"),
        ("Джарлис, открой телеграм", "открой телеграм"),
        ("Джавис, поставь таймер", "поставь таймер"),
        ("Чарвис, который час?", "который час"),
        ("Джарвис, стоп", "стоп"),
    ],
)
def test_misheard_wake_word_is_recognized(heard, command):
    assert voice.extract_wake_command(heard) == (True, command)


@pytest.mark.parametrize(
    "text",
    ["Купи джинсы и джем", "Сегодня жарко", "Теория Дарвина", "Включи джаз", "Чарли Чаплин", "Жарить картошку"],
)
def test_similar_words_are_not_wake_word(text):
    assert voice.extract_wake_command(text)[0] is False


def test_command_after_misheard_wake_in_barge_in():
    assert VoiceLoop._command_after_wake("пятнадцать градусов. Джарес, а завтра?") == "а завтра"
