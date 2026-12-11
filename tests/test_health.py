"""Тесты статуса Джарвиса (health.py): ИИ, сеть, микрофон, голос."""

import httpx
import openai
import pytest

import events
import health


def _api_error(cls, status):
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(status, request=request)
    return cls("ошибка", response=response, body=None)


@pytest.fixture
def monitor():
    bus = events.EventBus()
    got = []
    bus.subscribe(events.HEALTH, got.append)
    mon = health.HealthMonitor(bus)
    mon.events = got
    return mon


def test_unknown_until_reported(monitor):
    assert all(s.ok is None for s in monitor.snapshot().values())
    assert monitor.all_ok()


def test_report_emits_only_on_change(monitor):
    monitor.report(health.MIC, True, "USB-микрофон")
    monitor.report(health.MIC, True, "USB-микрофон")
    monitor.report(health.MIC, False, "нулевой сигнал")
    assert [(e.get("component"), e.get("ok")) for e in monitor.events] == [("mic", True), ("mic", False)]
    assert monitor.snapshot()[health.MIC].detail == "нулевой сигнал"
    assert not monitor.all_ok()


def test_ai_ok_marks_network_and_ai(monitor):
    monitor.report_ai_ok()
    snap = monitor.snapshot()
    assert snap[health.AI].ok and snap[health.NETWORK].ok


@pytest.mark.parametrize(
    "exc, component, detail",
    [
        (openai.APIConnectionError(request=httpx.Request("GET", "https://x")), "network", "нет связи"),
        (openai.APITimeoutError(request=httpx.Request("GET", "https://x")), "network", "не ответил вовремя"),
        (httpx.ConnectError("dns"), "network", "нет связи"),
        (_api_error(openai.AuthenticationError, 401), "ai", "ключ Groq не принят"),
        (_api_error(openai.RateLimitError, 429), "ai", "лимит"),
        (_api_error(openai.InternalServerError, 503), "ai", "ошибку 503"),
        (TimeoutError("45 сек."), "ai", "слишком долго"),
        (RuntimeError("API-ключ Groq не найден"), "ai", "не настроен ключ"),
    ],
)
def test_exceptions_are_classified(exc, component, detail):
    comp, ok, text = health.describe_exception(exc)
    assert comp == component and ok is False and detail in text


def test_server_error_means_network_is_fine(monitor):
    monitor.report_exception(_api_error(openai.RateLimitError, 429))
    snap = monitor.snapshot()
    assert snap[health.NETWORK].ok is True and snap[health.AI].ok is False


def test_probe_reports_network_down(monitor, monkeypatch):
    import brain

    monkeypatch.setattr(brain, "load_api_key", lambda: "gsk_test_key_123456789012345")

    def offline(*_args, **_kwargs):
        raise httpx.ConnectError("нет интернета")

    monkeypatch.setattr(health.httpx, "get", offline)
    monitor.probe()
    assert monitor.snapshot()[health.NETWORK].ok is False


@pytest.mark.parametrize("status, ai_ok", [(200, True), (401, False), (429, False), (500, False)])
def test_probe_checks_key(monitor, monkeypatch, status, ai_ok):
    import brain

    monkeypatch.setattr(brain, "load_api_key", lambda: "gsk_test_key_123456789012345")
    seen = {}

    def fake_get(url, headers, timeout):
        seen["auth"] = headers.get("Authorization")
        return httpx.Response(status, request=httpx.Request("GET", url))

    monkeypatch.setattr(health.httpx, "get", fake_get)
    monitor.probe()
    snap = monitor.snapshot()
    assert snap[health.NETWORK].ok is True and snap[health.AI].ok is ai_ok
    assert seen["auth"] == "Bearer gsk_test_key_123456789012345"


def test_probe_without_key_still_checks_network(monitor, monkeypatch):
    import brain

    def no_key():
        raise RuntimeError("API-ключ Groq не найден в Диспетчере учётных данных")

    monkeypatch.setattr(brain, "load_api_key", no_key)
    monkeypatch.setattr(
        health.httpx, "get", lambda url, headers, timeout: httpx.Response(401, request=httpx.Request("GET", url))
    )
    monitor.probe()
    snap = monitor.snapshot()
    assert snap[health.NETWORK].ok is True
    assert snap[health.AI].ok is False and "setup_secrets" in snap[health.AI].detail
