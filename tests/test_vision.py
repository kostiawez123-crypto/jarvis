"""Тесты зрения: снимок экрана и камеры, отправка модели и подключение инструмента к ИИ.

Экран, камера и сеть подделываются: тесты не делают снимков и ничего не отправляют.
"""

import base64
import types

import numpy as np
import pytest

import brain
import security
import tools
import vision


class FakeClient:
    def __init__(self, answer="Открыт браузер с погодой."):
        self.answer = answer
        self.requests = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        message = types.SimpleNamespace(content=self.answer)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


@pytest.fixture
def fake_eyes(monkeypatch):
    client = FakeClient()
    shots = []
    frame = np.zeros((1600, 2560, 3), dtype=np.uint8)
    monkeypatch.setattr(vision, "capture_screen", lambda: shots.append("screen") or frame)
    monkeypatch.setattr(vision, "capture_camera", lambda: shots.append("camera") or frame[:480, :640])
    real_describe = vision.describe_image
    monkeypatch.setattr(vision, "describe_image", lambda jpeg, q, s: real_describe(jpeg, q, s, client=client))
    return client, shots


def test_look_at_screen_sends_small_jpeg_and_question(fake_eyes):
    client, shots = fake_eyes
    result = vision.look("screen", "какая ошибка в окне")
    assert result == "На экране: Открыт браузер с погодой."
    assert shots == ["screen"]
    req = client.requests[0]
    assert req["model"] == vision.config.VISION_MODEL_ID
    text, image = req["messages"][1]["content"]
    assert "снимок экрана" in text["text"] and "какая ошибка в окне" in text["text"]
    url = image["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    jpeg = base64.b64decode(url.split(",", 1)[1])
    assert jpeg[:2] == b"\xff\xd8" and len(jpeg) < 4 * 1024 * 1024


def test_look_through_camera_and_aliases(fake_eyes):
    client, shots = fake_eyes
    assert vision.look("камера").startswith("С камеры: ")
    assert vision.look("webcam").startswith("С камеры: ")
    assert shots == ["camera", "camera"]
    assert "веб-камеры" in client.requests[0]["messages"][1]["content"][0]["text"]


def test_unknown_source_is_rejected_without_capture(fake_eyes):
    _, shots = fake_eyes
    assert "Неизвестный источник" in vision.look("microphone")
    assert shots == []


def test_camera_error_is_reported(monkeypatch):
    class ClosedCamera:
        def __init__(self, *args):
            pass

        def isOpened(self):
            return False

        def release(self):
            pass

    import cv2

    monkeypatch.setattr(cv2, "VideoCapture", ClosedCamera)
    assert vision.look("camera") == "Не удалось посмотреть (камера): камера не найдена или занята другой программой."


def test_think_tags_are_stripped_and_empty_answer_fails():
    jpeg = vision.encode_jpeg(np.zeros((10, 10, 3), dtype=np.uint8))
    assert vision.describe_image(jpeg, "", "screen", client=FakeClient("<think>хм</think> Пустой экран.")) == "Пустой экран."
    with pytest.raises(vision.VisionError):
        vision.describe_image(jpeg, "", "screen", client=FakeClient("<think>хм</think>"))


def test_encode_jpeg_downscales_long_side():
    import cv2

    jpeg = vision.encode_jpeg(np.zeros((1600, 2560, 3), dtype=np.uint8), max_side=1280)
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (800, 1280)


def test_tool_is_wired_into_ai():
    names = [t["function"]["name"] for t in brain.TOOLS_SCHEMA]
    assert "look_at_screen_or_camera" in names
    assert tools.TOOLS_MAP["look_at_screen_or_camera"] is vision.look
    for source in ("screen", "camera"):
        level, _ = security.classify_tool_call("look_at_screen_or_camera", {"source": source})
        assert level == security.SecurityLevel.SAFE
