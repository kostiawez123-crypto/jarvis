"""Тесты ядра (core.py) и того, что мозг, шлюз и ядро сообщают в шину событий.

Groq подделывается: тесты не ходят в сеть и не читают ключ. Память пишется во временную папку.
"""

import threading
import types

import pytest

import brain
import config
import core
import events
import security


def _chunk(content=None, tool_calls=None):
    delta = types.SimpleNamespace(content=content, tool_calls=tool_calls)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta)])


def _tool_chunk(name, arguments="{}"):
    call = types.SimpleNamespace(
        index=0, id="call_1", function=types.SimpleNamespace(name=name, arguments=arguments)
    )
    return _chunk(tool_calls=[call])


class StreamClient:
    """Отдаёт заранее заданные потоки ответа: по одному на каждый запрос к модели."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def with_options(self, **_kwargs):
        return self

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return iter(self.responses.pop(0))


@pytest.fixture
def jarvis_env(tmp_path, monkeypatch):
    """Память во временном файле, пустая история диалога, запись всех событий шины."""
    memory_path = tmp_path / "memory.json"
    monkeypatch.setattr(config, "get_memory_file_path", lambda: memory_path)
    brain.clear_chat_history()
    recorded = []
    unsubscribe = events.bus.subscribe(events.ANY, recorded.append)
    yield recorded
    unsubscribe()
    brain.clear_chat_history()


def _names(recorded):
    return [e.name for e in recorded]


def _make_core(monkeypatch, client):
    monkeypatch.setattr(brain, "get_ai_client", lambda: client)
    monkeypatch.setattr(core, "get_ai_client", lambda: client)
    return core.JarvisCore()


def test_text_command_streams_tokens_and_reply(jarvis_env, monkeypatch):
    client = StreamClient([_chunk("На "), _chunk("связи.")])
    jarvis = _make_core(monkeypatch, client)

    reply = jarvis.run_text_command("привет", source="gui")

    assert reply == "На связи."
    names = _names(jarvis_env)
    assert names.index(events.USER_TEXT) < names.index(events.TOKEN) < names.index(events.REPLY)
    tokens = [e.get("text") for e in jarvis_env if e.name == events.TOKEN]
    assert tokens == ["На ", "связи."]
    user = next(e for e in jarvis_env if e.name == events.USER_TEXT)
    assert user.get("text") == "привет" and user.get("source") == "gui"
    states = [e.get("state") for e in jarvis_env if e.name == events.STATE]
    assert states == [events.STATE_THINKING, events.STATE_IDLE]
    saved = jarvis.load_memory()["history"]
    assert saved == [{"role": "user", "content": "привет"}, {"role": "assistant", "content": "На связи."}]


def test_local_command_reply_goes_through_bus(jarvis_env, monkeypatch):
    jarvis = _make_core(monkeypatch, StreamClient())
    reply = jarvis.run_text_command("память", source="cli")
    assert reply.startswith("В архивах фактов: 0")
    assert [e.get("text") for e in jarvis_env if e.name == events.REPLY] == [reply]


def test_tool_call_and_result_are_announced(jarvis_env, monkeypatch):
    monkeypatch.setitem(brain.TOOLS_MAP, "get_system_status", lambda: "Процессор загружен на 5%.")
    client = StreamClient([_tool_chunk("get_system_status")], [_chunk("Всё спокойно.")])
    monkeypatch.setattr(brain, "get_ai_client", lambda: client)

    assert brain.ask_jarvis("как компьютер") == "Всё спокойно."

    call = next(e for e in jarvis_env if e.name == events.TOOL_CALL)
    result = next(e for e in jarvis_env if e.name == events.TOOL_RESULT)
    assert call.get("name") == "get_system_status" and call.get("args") == {}
    assert result.get("result") == "Процессор загружен на 5%." and result.get("executed") is True


def test_cancel_stops_answer_and_forgets_turn(jarvis_env, monkeypatch):
    stream = [_chunk("Сейчас расскажу "), _chunk("очень длинную "), _chunk("историю.")]
    monkeypatch.setattr(brain, "get_ai_client", lambda: StreamClient(stream))
    unsubscribe = events.bus.subscribe(events.TOKEN, lambda _e: brain.request_cancel())
    try:
        reply = brain.ask_jarvis("расскажи историю")
    finally:
        unsubscribe()

    assert reply == brain.CANCELLED_REPLY
    assert [e.get("text") for e in jarvis_env if e.name == events.TOKEN] == ["Сейчас расскажу "]
    assert brain.chat_history == []


def test_next_answer_works_after_cancel(jarvis_env, monkeypatch):
    brain.request_cancel()  # «Стоп», нажатый, когда ничего не шло, не обрывает следующий ответ
    monkeypatch.setattr(brain, "get_ai_client", lambda: StreamClient([_chunk("Готово.")]))
    assert brain.ask_jarvis("открой браузер") == "Готово."


def test_cancelled_reply_is_not_saved_to_memory(jarvis_env, monkeypatch):
    jarvis = _make_core(monkeypatch, StreamClient())
    monkeypatch.setattr(core, "ask_jarvis", lambda _text, on_token=None: brain.CANCELLED_REPLY)
    jarvis.run_text_command("расскажи историю", source="gui")
    assert jarvis.load_memory()["history"] == []


def test_submit_runs_in_background(jarvis_env, monkeypatch):
    jarvis = _make_core(monkeypatch, StreamClient())
    done = threading.Event()
    unsubscribe = events.bus.subscribe(events.REPLY, lambda _e: done.set())
    try:
        assert jarvis.submit("статус") is True
        assert done.wait(10)
    finally:
        unsubscribe()
        jarvis.should_exit = True
    assert jarvis.submit("статус") is False  # после выхода команды не принимаются


def test_exit_command_sets_exit_event(jarvis_env, monkeypatch):
    jarvis = _make_core(monkeypatch, StreamClient())
    assert jarvis.run_text_command("выход") == "До связи."
    assert jarvis.should_exit and jarvis.exit_event.is_set()


def test_ai_init_error_is_announced(jarvis_env, monkeypatch):
    def no_key():
        raise RuntimeError("API-ключ Groq не найден")

    monkeypatch.setattr(core, "get_ai_client", no_key)
    jarvis = core.JarvisCore()
    assert jarvis.ai_ready is False
    error = next(e for e in jarvis_env if e.name == events.ERROR)
    assert error.get("where") == "Ошибка инициализации ИИ" and "не найден" in error.get("message")


def test_mic_toggle_without_voice_reports_false(jarvis_env, monkeypatch):
    jarvis = _make_core(monkeypatch, StreamClient())
    assert jarvis.set_mic_enabled(False) is False


def test_confirmation_is_announced(jarvis_env):
    def lock_screen(action, delay_seconds=10):
        return "Экран заблокирован."

    with security.hitl_channel_context("cli"):
        result, executed = security.execute_through_security_gate(
            "manage_system_power", lock_screen, {"action": "lock"}, confirm_fn=lambda _desc: True
        )

    assert executed and result == "Экран заблокирован."
    request = next(e for e in jarvis_env if e.name == events.CONFIRM_REQUEST)
    answer = next(e for e in jarvis_env if e.name == events.CONFIRM_RESULT)
    assert request.get("channel") == "cli" and request.get("action") == "блокировка экрана"
    assert answer.get("approved") is True
    states = [e.get("state") for e in jarvis_env if e.name == events.STATE]
    assert states == [events.STATE_CONFIRMING, events.STATE_IDLE]


def test_declined_confirmation_is_announced(jarvis_env):
    with security.hitl_channel_context("cli"):
        _, executed = security.execute_through_security_gate(
            "manage_system_power", lambda action: "выключаю", {"action": "shutdown"}, confirm_fn=lambda _d: False
        )
    assert executed is False
    answer = next(e for e in jarvis_env if e.name == events.CONFIRM_RESULT)
    assert answer.get("approved") is False


def test_prompt_knows_both_users_and_forbids_short_names(jarvis_env):
    prompt = brain._build_system_prompt()
    assert "«Константин» или «Сергей»" in prompt
    assert "Этим компьютером пользуются: Константин, Сергей." in prompt
    for short_name in ("«Костя»", "«Серёжа»", "«Серёга»"):
        assert short_name in prompt
    assert config.get_default_user_name() == "Константин"
