"""Джарвис не прощается в конце каждого ответа («До связи.»)."""

import json

import pytest

import brain
import config


@pytest.fixture
def memory_file(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    monkeypatch.setattr(config, "get_memory_file_path", lambda: path)
    brain.clear_chat_history()
    yield path
    brain.clear_chat_history()


def test_prompt_forbids_farewell_at_the_end_of_answers():
    prompt = brain.BASE_SYSTEM_INSTRUCTION
    assert "«Готово», «До связи»" not in prompt, "«До связи» больше не пример живого ответа"
    assert "Не прощайся в конце ответа" in prompt


def test_old_farewells_are_dropped_from_loaded_history(memory_file):
    history = [
        {"role": "user", "content": "Кто тебя создал?"},
        {"role": "assistant", "content": "Меня создали инженеры. До связи."},
        {"role": "user", "content": "До связи"},
        {"role": "assistant", "content": "До связи."},
    ]
    memory_file.write_text(json.dumps({"history": history}, ensure_ascii=False), encoding="utf-8")
    brain.preload_recent_history_from_disk()
    assert [m["content"] for m in brain.chat_history] == [
        "Кто тебя создал?",
        "Меня создали инженеры.",
        "До связи",  # слова пользователя не трогаем
        "До связи.",  # ответ из одного прощания оставляем как есть
    ]
