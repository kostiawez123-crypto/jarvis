"""Соединение с Groq: долгий keep-alive и прогрев, пока пользователь говорит (без сети)."""

import threading

import httpx
import pytest

import brain


@pytest.fixture(autouse=True)
def fresh_client(monkeypatch):
    monkeypatch.setattr(brain, "_ai_client", None)
    monkeypatch.setattr(brain, "_last_warm_up", 0.0)


def test_client_keeps_idle_connection_open(monkeypatch):
    made: list[dict] = []

    def fake_http_client(**kwargs):
        made.append(kwargs)
        return httpx.Client(**kwargs)

    monkeypatch.setattr(brain, "DefaultHttpxClient", fake_http_client)
    monkeypatch.setattr(brain, "_require_api_key", lambda: "test-key")
    brain.get_ai_client()
    limits = made[0]["limits"]
    assert limits.keepalive_expiry >= 60, "httpx по умолчанию рвёт соединение через 5 с простоя"


class FakeModels:
    def __init__(self):
        self.calls = 0
        self.done = threading.Event()

    def list(self):
        self.calls += 1
        self.done.set()


class FakeClient:
    def __init__(self):
        self.models = FakeModels()

    def with_options(self, **_kwargs):
        return self


def test_warm_up_runs_in_background_and_not_too_often(monkeypatch):
    client = FakeClient()
    monkeypatch.setattr(brain, "_ai_client", client)
    brain.warm_up_connection()
    brain.warm_up_connection()  # вторая фраза сразу следом: соединение и так тёплое
    assert client.models.done.wait(2)
    assert client.models.calls == 1


def test_warm_up_without_client_does_nothing():
    brain.warm_up_connection()  # нет ключа — нет и запросов
