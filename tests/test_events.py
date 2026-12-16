"""Тесты шины событий и сводного состояния Джарвиса (events.py)."""

import events


def test_subscribe_emit_and_unsubscribe():
    bus = events.EventBus()
    got = []
    unsubscribe = bus.subscribe("ping", got.append)

    event = bus.emit("ping", text="раз")
    assert got == [event]
    assert event.name == "ping" and event.get("text") == "раз" and event.get("missing", 7) == 7

    unsubscribe()
    bus.emit("ping", text="два")
    assert len(got) == 1


def test_any_subscriber_gets_every_event():
    bus = events.EventBus()
    names = []
    bus.subscribe(events.ANY, lambda e: names.append(e.name))
    bus.emit(events.USER_TEXT, text="привет", source="cli")
    bus.emit(events.REPLY, text="На связи.")
    assert names == [events.USER_TEXT, events.REPLY]


def test_failing_subscriber_does_not_break_others():
    bus = events.EventBus()
    got = []

    def broken(_event):
        raise RuntimeError("окно упало")

    bus.subscribe("ping", broken)
    bus.subscribe("ping", got.append)
    bus.emit("ping")
    assert len(got) == 1


def test_subscriber_may_unsubscribe_itself_during_emit():
    bus = events.EventBus()
    calls = []

    def once(event):
        calls.append(event)
        unsubscribe()

    unsubscribe = bus.subscribe("ping", once)
    bus.emit("ping")
    bus.emit("ping")
    assert len(calls) == 1


def _tracker():
    bus = events.EventBus()
    states = []
    bus.subscribe(events.STATE, lambda e: states.append((e.get("prev"), e.get("state"))))
    return events.ActivityTracker(bus), states


def test_activity_priority_and_change_only_events():
    tracker, states = _tracker()
    tracker.set_exclusive("mic", True)
    tracker.set_exclusive("mic", True)  # повтор не меняет состояние — события нет
    tracker.set("thinking", True)
    tracker.set_exclusive("speaking", True)
    tracker.set("confirming", True)
    tracker.set("confirming", False)
    tracker.set_exclusive("speaking", False)
    tracker.set("thinking", False)
    tracker.set_exclusive("mic", False)
    assert states == [
        ("idle", "listening"),
        ("listening", "thinking"),
        ("thinking", "speaking"),
        ("speaking", "confirming"),
        ("confirming", "speaking"),
        ("speaking", "thinking"),
        ("thinking", "listening"),
        ("listening", "idle"),
    ]
    assert tracker.state == events.STATE_IDLE


def test_activity_counts_nested_busy_and_never_goes_negative():
    tracker, _ = _tracker()
    with tracker.busy("thinking"):
        with tracker.busy("thinking"):
            pass
        assert tracker.state == events.STATE_THINKING
    assert tracker.state == events.STATE_IDLE
    tracker.set("thinking", False)
    tracker.set("thinking", True)
    assert tracker.state == events.STATE_THINKING


def test_dialog_is_written_to_log(caplog):
    with caplog.at_level("INFO", logger="jarvis.events"):
        events.bus.emit(events.USER_TEXT, text="какая погода", source="voice", note="перебили")
        events.bus.emit(events.REPLY, text="Солнечно.")
    assert "Вы (перебили) > какая погода" in caplog.text
    assert "Джарвис > Солнечно." in caplog.text


def test_emit_error_hides_secrets():
    got = []
    unsubscribe = events.bus.subscribe(events.ERROR, got.append)
    try:
        events.emit_error("Техническая ошибка ИИ", RuntimeError("bad key gsk_abcdefghijklmnop"))
    finally:
        unsubscribe()
    assert got[0].get("kind") == "RuntimeError"
    assert "gsk_abcdefghijklmnop" not in got[0].get("message")
