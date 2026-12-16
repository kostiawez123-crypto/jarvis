"""Тесты таймеров и напоминаний (timers.py) и инструментов set_timer / set_reminder / manage_timers."""

import datetime as dt
import threading

import pytest

import events
import timers
import tools

NOW = dt.datetime(2026, 12, 11, 10, 0)


class Clock:
    def __init__(self, start: float):
        self.now = start

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def recorded():
    got = []
    unsubscribe = events.bus.subscribe(events.TIMER, got.append)
    yield got
    unsubscribe()


@pytest.fixture
def manager(tmp_path, monkeypatch):
    clock = Clock(NOW.timestamp())
    mgr = timers.TimerManager(tmp_path / "timers.json", clock=clock, alert=None)
    mgr.clock = clock
    monkeypatch.setattr(timers, "manager", mgr)
    yield mgr
    mgr.stop()


@pytest.mark.parametrize(
    "time_text, date_text, expected",
    [
        ("18:00", "", dt.datetime(2026, 12, 11, 18, 0)),
        ("9.30", "", dt.datetime(2026, 12, 12, 9, 30)),  # 9:30 сегодня уже прошло — завтра
        ("09:30", "завтра", dt.datetime(2026, 12, 12, 9, 30)),
        ("7:05", "послезавтра", dt.datetime(2026, 12, 13, 7, 5)),
        ("2026-12-31 18:00", "", dt.datetime(2026, 12, 31, 18, 0)),
        ("23:59", "31.12.2026", dt.datetime(2026, 12, 31, 23, 59)),
        ("12", "сегодня", dt.datetime(2026, 12, 11, 12, 0)),
    ],
)
def test_parse_reminder_time(time_text, date_text, expected):
    assert timers.parse_reminder_time(time_text, date_text, now=NOW) == expected


@pytest.mark.parametrize(
    "time_text, date_text, error",
    [
        ("25:00", "", "вне диапазона"),
        ("полдень", "", "не понял время"),
        ("08:00", "сегодня", "уже прошло"),
        ("08:00", "2026-01-01", "уже прошло"),
        ("08:00", "в пятницу", "не понял дату"),
        ("08:00", "2028-01-01", "не больше чем на год"),
    ],
)
def test_parse_reminder_time_errors(time_text, date_text, error):
    with pytest.raises(ValueError, match=error):
        timers.parse_reminder_time(time_text, date_text, now=NOW)


def test_format_duration():
    assert timers.format_duration(0) == "0 сек."
    assert timers.format_duration(90) == "1 мин. 30 сек."
    assert timers.format_duration(3600) == "1 ч."
    assert timers.format_duration(3725) == "1 ч. 2 мин. 5 сек."


def test_timer_fires_once_and_is_removed(manager, recorded):
    timer = manager.add_timer(60, "  чайник   закипел ")
    assert timer.label == "чайник закипел"
    assert recorded[-1].get("action") == "set" and recorded[-1].get("seconds") == 60

    assert manager.fire_due(now=manager.clock.now + 59) == []
    fired = manager.fire_due(now=manager.clock.now + 60)
    assert [t.id for t in fired] == [timer.id]
    assert recorded[-1].get("action") == "fired" and recorded[-1].get("label") == "чайник закипел"
    assert manager.active() == []
    assert manager.fire_due(now=manager.clock.now + 600) == []


def test_timer_limits(manager):
    with pytest.raises(ValueError):
        manager.add_timer(0)
    with pytest.raises(ValueError):
        manager.add_timer(timers.MAX_TIMER_SECONDS + 1)


def test_timers_survive_restart_and_missed_ones_fire_on_start(manager, recorded, tmp_path):
    manager.add_timer(60, "позвонить маме")
    manager.add_reminder(dt.datetime(2026, 12, 11, 18, 0), "забрать посылку")

    later = Clock(NOW.timestamp() + 3600)  # Джарвис был выключен час
    restarted = timers.TimerManager(tmp_path / "timers.json", clock=later, alert=None)
    fired = threading.Event()
    unsubscribe = events.bus.subscribe(
        events.TIMER, lambda e: fired.set() if e.get("action") == "fired" else None
    )
    try:
        restarted.start()
        assert fired.wait(5)
    finally:
        unsubscribe()
        restarted.stop()

    missed = [e for e in recorded if e.get("action") == "fired"]
    assert [(e.get("label"), e.get("missed")) for e in missed] == [("позвонить маме", True)]
    assert [t.label for t in restarted.active()] == ["забрать посылку"]


def test_new_ids_continue_after_restart(manager, tmp_path):
    manager.add_timer(60, "раз")
    manager.add_timer(60, "два")
    restarted = timers.TimerManager(tmp_path / "timers.json", clock=manager.clock, alert=None)
    restarted.start()
    restarted.stop()
    assert restarted.add_timer(60, "три").id == 3


def test_cancel_by_number_label_and_all(manager, recorded):
    manager.add_timer(60, "чайник")
    manager.add_timer(120, "пицца в духовке")
    manager.add_timer(180, "проветрить")

    assert [t.label for t in manager.cancel("№1")] == ["чайник"]
    assert [t.label for t in manager.cancel("пицца")] == ["пицца в духовке"]
    assert manager.cancel("нет такого") == []
    assert recorded[-1].get("action") == "cancelled"
    assert manager.cancel_all() == 1
    assert manager.active() == []


def test_broken_timers_file_is_ignored(tmp_path):
    path = tmp_path / "timers.json"
    path.write_text("{ сломано", encoding="utf-8")
    mgr = timers.TimerManager(path, alert=None)
    mgr.start()
    mgr.stop()
    assert mgr.active() == []


def test_timer_tools(manager):
    assert "таймер №1 'чай'" in tools.set_timer(300, "чай")
    assert tools.set_timer(-5).startswith("Ошибка")
    assert "напоминание №2 'встреча'" in tools.set_reminder("23:00", "встреча", "завтра")
    assert tools.set_reminder("99:00").startswith("Ошибка")

    listing = tools.manage_timers("list")
    assert listing.startswith("Активно: 2.") and "№1 таймер 'чай'" in listing and "№2 напоминание" in listing

    assert tools.manage_timers("cancel", "чай") == "Отменено: №1 'чай'."
    assert "не найден" in tools.manage_timers("cancel", "чай")
    assert tools.manage_timers("cancel").startswith("Ошибка")
    assert tools.manage_timers("cancel_all") == "Отменено таймеров и напоминаний: 1."
    assert tools.manage_timers("list") == "Активных таймеров и напоминаний нет."
