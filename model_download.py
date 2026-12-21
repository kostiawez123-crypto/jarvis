"""Скачивание моделей, которые работают прямо на компьютере (распознавание речи, VAD).

Модели лежат в %LOCALAPPDATA%\\Jarvis\\... и качаются один раз. Файл сначала пишется во
временную папку рядом с целевой и только потом переносится на место: оборванная загрузка
не оставляет «полуфайл», который потом выглядел бы как готовая модель.
"""
from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Callable

import httpx

_CHUNK = 1 << 20


def _client(client: httpx.Client | None) -> tuple[httpx.Client, bool]:
    if client is not None:
        return client, False
    return httpx.Client(follow_redirects=True, timeout=httpx.Timeout(120.0, connect=10.0)), True


def fetch(url: str, dest: Path, client: httpx.Client | None = None) -> None:
    """Скачивает url в файл dest (потоком, без загрузки всего файла в память)."""
    http, own = _client(client)
    try:
        with http.stream("GET", url) as response:
            response.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in response.iter_bytes(_CHUNK):
                    fh.write(chunk)
    finally:
        if own:
            http.close()


def download_file(url: str, target: Path, client: httpx.Client | None = None) -> Path:
    """Скачивает один файл в target. Существующий target не трогает."""
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        part = tmp / target.name
        fetch(url, part, client)
        part.replace(target)
        return target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def download_tar_bz2(
    url: str,
    target: Path,
    pick: Callable[[str], str | None],
    required: tuple[str, ...],
    client: httpx.Client | None = None,
) -> Path:
    """Скачивает архив .tar.bz2 и кладёт в папку target только нужные файлы.

    pick(имя_файла_в_папке_модели) -> имя, под которым его сохранить, или None — пропустить.
    Берутся только файлы прямо в верхней папке архива; имена задаёт pick, поэтому архив
    не может записать что-то вне target. required — файлы, без которых модель не годится.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=target.parent))
    try:
        archive = tmp / "model.tar.bz2"
        fetch(url, archive, client)
        out = tmp / target.name
        out.mkdir()
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                parts = member.name.split("/")
                if not member.isfile() or len(parts) != 2:
                    continue
                dest = pick(parts[1])
                if not dest or "/" in dest or "\\" in dest or dest in (".", ".."):
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                with src, open(out / dest, "wb") as fh:
                    shutil.copyfileobj(src, fh)
        missing = [name for name in required if not (out / name).is_file()]
        if missing:
            raise RuntimeError(f"в архиве модели нет файлов: {', '.join(missing)}")
        if target.exists():
            shutil.rmtree(target)
        out.rename(target)
        return target
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
