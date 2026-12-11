"""Заметки и список дел Джарвиса (инструмент manage_notes). Хранятся в config.NOTES_FILE_PATH."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import config
from logger import get_logger

logger = get_logger(__name__)

KIND_NOTE = "note"
KIND_TODO = "todo"
MAX_NOTES = 200
MAX_NOTE_LEN = 500

_KIND_ALIASES = {
    "note": KIND_NOTE, "notes": KIND_NOTE, "заметка": KIND_NOTE, "заметки": KIND_NOTE,
    "todo": KIND_TODO, "task": KIND_TODO, "tasks": KIND_TODO, "дело": KIND_TODO, "дела": KIND_TODO,
    "задача": KIND_TODO, "задачи": KIND_TODO,
}


@dataclass
class Note:
    id: int
    text: str
    kind: str = KIND_NOTE
    done: bool = False
    created_at: float = 0.0


def normalize_kind(kind: str | None) -> str | None:
    """«дела» -> todo, «заметки» -> note, пусто или «all» -> None (все)."""
    raw = (kind or "").strip().lower()
    if raw in ("", "all", "все", "всё"):
        return None
    if raw not in _KIND_ALIASES:
        raise ValueError(f"неизвестный тип «{kind}»: нужен note (заметка) или todo (дело)")
    return _KIND_ALIASES[raw]


class NotesStore:
    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = threading.RLock()

    def _load(self) -> list[Note]:
        if self._path is None or not self._path.exists():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Не удалось прочитать заметки '%s': %s", self._path, exc)
            return []
        notes: list[Note] = []
        for item in raw.get("notes", []) if isinstance(raw, dict) else []:
            try:
                notes.append(
                    Note(
                        id=int(item["id"]),
                        text=str(item["text"])[:MAX_NOTE_LEN],
                        kind=KIND_TODO if item.get("kind") == KIND_TODO else KIND_NOTE,
                        done=bool(item.get("done", False)),
                        created_at=float(item.get("created_at", 0.0)),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        return notes

    def _save(self, notes: list[Note]) -> None:
        if self._path is None:
            return
        tmp = self._path.with_suffix(".json.tmp")
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            data = {"notes": [asdict(n) for n in notes]}
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError as exc:
            logger.warning("Не удалось сохранить заметки в '%s': %s", self._path, exc)
            raise

    @staticmethod
    def _match(notes: list[Note], query: str, kind: str | None) -> list[Note]:
        q = (query or "").strip().lower().lstrip("№#").strip()
        pool = [n for n in notes if kind is None or n.kind == kind]
        if q.isdigit():
            return [n for n in pool if n.id == int(q)]
        return [n for n in pool if q and q in n.text.lower()]

    def add(self, text: str, kind: str = KIND_NOTE) -> Note:
        clean = " ".join((text or "").split())[:MAX_NOTE_LEN]
        if not clean:
            raise ValueError("пустой текст заметки")
        with self._lock:
            notes = self._load()
            if len(notes) >= MAX_NOTES:
                raise ValueError(f"слишком много заметок (не больше {MAX_NOTES}), удалите старые")
            note = Note(max((n.id for n in notes), default=0) + 1, clean, kind, False, time.time())
            notes.append(note)
            self._save(notes)
            return note

    def items(self, kind: str | None = None, include_done: bool = True) -> list[Note]:
        with self._lock:
            return [
                n for n in self._load() if (kind is None or n.kind == kind) and (include_done or not n.done)
            ]

    def mark_done(self, query: str) -> list[Note]:
        with self._lock:
            notes = self._load()
            matched = [n for n in self._match(notes, query, KIND_TODO) if not n.done]
            for n in matched:
                n.done = True
            if matched:
                self._save(notes)
            return matched

    def delete(self, query: str, kind: str | None = None) -> list[Note]:
        with self._lock:
            notes = self._load()
            matched = self._match(notes, query, kind)
            if matched:
                ids = {n.id for n in matched}
                self._save([n for n in notes if n.id not in ids])
            return matched

    def clear(self, kind: str | None = None, only_done: bool = False) -> int:
        with self._lock:
            notes = self._load()
            keep = [
                n for n in notes if not ((kind is None or n.kind == kind) and (n.done or not only_done))
            ]
            removed = len(notes) - len(keep)
            if removed:
                self._save(keep)
            return removed


store = NotesStore(config.NOTES_FILE_PATH)


def _format(note: Note) -> str:
    if note.kind == KIND_TODO:
        return f"№{note.id} [{'сделано' if note.done else 'не сделано'}] {note.text}"
    return f"№{note.id} {note.text}"


def manage_notes(action: str = "list", text: str = "", kind: str = "") -> str:
    """Инструмент для ИИ: add / list / done / delete / clear (clear_done — убрать выполненные дела)."""
    act = (action or "list").strip().lower()
    try:
        kind_norm = normalize_kind(kind)
    except ValueError as exc:
        return f"Ошибка: {exc}."

    try:
        if act in ("add", "добавить", "запиши"):
            note = store.add(text, kind_norm or KIND_NOTE)
            what = "добавлено дело" if note.kind == KIND_TODO else "добавлена заметка"
            return f"Успешно: {what} №{note.id}: {note.text}"
        if act in ("list", "show", "список", "показать"):
            notes = store.items(kind_norm)
            if not notes:
                return "Список пуст."
            todo_open = sum(1 for n in notes if n.kind == KIND_TODO and not n.done)
            head = f"Всего: {len(notes)}" + (f", несделанных дел: {todo_open}" if todo_open else "")
            return head + ". " + "; ".join(_format(n) for n in notes) + "."
        if act in ("done", "complete", "сделано", "выполнено"):
            if not text.strip():
                return "Ошибка: укажите номер или текст дела (text)."
            done = store.mark_done(text)
            if not done:
                return f"Несделанное дело «{text}» не найдено."
            return "Отмечено как сделанное: " + "; ".join(_format(n) for n in done) + "."
        if act in ("delete", "remove", "удалить"):
            if not text.strip():
                return "Ошибка: укажите номер или текст заметки (text)."
            removed = store.delete(text, kind_norm)
            if not removed:
                return f"Заметка «{text}» не найдена."
            return "Удалено: " + "; ".join(_format(n) for n in removed) + "."
        if act in ("clear_done", "очистить сделанное"):
            count = store.clear(KIND_TODO, only_done=True)
            return f"Убрано выполненных дел: {count}."
        if act in ("clear", "очистить"):
            count = store.clear(kind_norm)
            return f"Удалено записей: {count}."
    except ValueError as exc:
        return f"Ошибка: {exc}."
    except OSError as exc:
        return f"Ошибка записи файла заметок: {exc}."
    return f"Ошибка: неизвестное действие '{action}'. Доступно: add, list, done, delete, clear_done, clear."
