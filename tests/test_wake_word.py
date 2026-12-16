"""Тесты локального слова «Джарвис» (wake_word.py) и того, как голос решает, слать ли фразу в облако.

Пакет vosk и сеть подделываются: тесты не качают модель и не нуждаются в vosk.
"""

import io
import json
import time
import zipfile

import httpx
import numpy as np
import pytest

import config
import voice
import wake_word


class FakeRecognizer:
    def __init__(self, text):
        self.text = text
        self.audio = b""

    def AcceptWaveform(self, data):
        self.audio += data
        return True

    def FinalResult(self):
        return json.dumps({"text": self.text})


def _detector(text, words=("джарвис",)):
    made = []

    def factory():
        made.append(FakeRecognizer(text))
        return made[-1]

    return wake_word.WakeWordDetector(factory, list(words)), made


def test_detector_hears_wake_word_and_sends_pcm16():
    detector, made = _detector("[unk] джарвис [unk]")
    audio = np.array([0.0, 0.5, -1.0, 2.0], dtype=np.float32)
    assert detector.heard(audio) is True
    assert made[0].audio == np.array([0, 16383, -32767, 32767], dtype="<i2").tobytes()


@pytest.mark.parametrize("text", ["", "[unk]", "[unk] [unk]", "джарвисон"])
def test_detector_ignores_other_speech(text):
    detector, _ = _detector(text)
    assert detector.heard(np.ones(1600, dtype=np.float32) * 0.1) is False


def test_empty_audio_is_not_checked():
    detector, made = _detector("джарвис")
    assert detector.heard(np.zeros(0, dtype=np.float32)) is False and made == []


def test_vocabulary_filters_variants(tmp_path):
    (tmp_path / "graph").mkdir()
    (tmp_path / "graph" / "words.txt").write_text("<eps> 0\nджарвис 1\nпривет 2\n", encoding="utf-8")
    vocab = wake_word.known_words(tmp_path)
    assert vocab == {"<eps>", "джарвис", "привет"}
    assert wake_word.usable_wake_words(("Джарвис", "джервис", "джарвис"), vocab) == ["джарвис"]
    assert wake_word.usable_wake_words(("Джарвис", "ярвис"), None) == ["джарвис", "ярвис"]
    assert wake_word.known_words(tmp_path / "нет") is None


@pytest.mark.parametrize(
    "followup, overlapped, check",
    [(False, False, True), (True, False, False), (False, True, False), (True, True, False)],
)
def test_when_to_check_locally(followup, overlapped, check):
    assert wake_word.should_check_locally(followup_active=followup, overlapped=overlapped) is check


def test_create_without_vosk_returns_none(monkeypatch, caplog):
    monkeypatch.setattr(wake_word, "dependencies_available", lambda: False)
    with caplog.at_level("WARNING"):
        assert wake_word.create() is None
    assert "pip install vosk" in caplog.text


def _zip_bytes(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_download_model_extracts_only_model_files(tmp_path):
    name = "vosk-model-test"
    archive = _zip_bytes({
        f"{name}/am/final.mdl": b"am",
        f"{name}/conf/model.conf": b"conf",
        f"{name}/graph/words.txt": "джарвис 1\n".encode("utf-8"),
        "README-outside.txt": b"x",
    })
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, content=archive)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    path = wake_word.download_model(name, tmp_path, client=client)
    assert requested == [f"https://alphacephei.com/vosk/models/{name}.zip"]
    assert (path / "am" / "final.mdl").read_bytes() == b"am"
    assert wake_word.is_installed(name, tmp_path)
    assert not (tmp_path / "README-outside.txt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == [name]  # временная папка убрана

    # Повторно не качает
    wake_word.download_model(name, tmp_path, client=client)
    assert len(requested) == 1


def test_zip_slip_is_rejected(tmp_path):
    name = "vosk-model-test"
    archive = _zip_bytes({f"{name}/../../evil.txt": b"x", f"{name}/am/final.mdl": b"am"})
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=archive)))
    with pytest.raises(RuntimeError, match="подозрительный путь"):
        wake_word.download_model(name, tmp_path, client=client)
    assert not (tmp_path.parent / "evil.txt").exists()


def test_bad_model_name_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        wake_word.download_model("../evil", tmp_path)


def _voice_loop(detector, followup=False):
    loop = voice.VoiceLoop.__new__(voice.VoiceLoop)  # без микрофона и синтеза
    loop._wake_detector = detector
    loop._active_until = time.monotonic() + (60 if followup else -1)
    return loop


def test_voice_skips_cloud_without_wake_word():
    audio = np.ones(16000, dtype=np.float32) * 0.1
    silent, _ = _detector("[unk]")
    called, _ = _detector("джарвис")
    assert _voice_loop(silent)._should_skip_cloud(audio, overlapped=False) is True
    assert _voice_loop(called)._should_skip_cloud(audio, overlapped=False) is False
    # После ответа и при перебивании обращение по имени не нужно — фраза идёт в облако
    assert _voice_loop(silent, followup=True)._should_skip_cloud(audio, overlapped=False) is False
    assert _voice_loop(silent)._should_skip_cloud(audio, overlapped=True) is False
    # Детектора нет (выключен, качается, vosk не установлен) — всё как раньше
    assert _voice_loop(None)._should_skip_cloud(audio, overlapped=False) is False


def test_detector_failure_falls_back_to_cloud():
    def broken():
        raise RuntimeError("модель повреждена")

    detector = wake_word.WakeWordDetector(broken, ["джарвис"])
    assert _voice_loop(detector)._should_skip_cloud(np.ones(1600, dtype=np.float32), overlapped=False) is False


def test_disabled_by_default():
    assert config.VOICE_LOCAL_WAKE_WORD is False
