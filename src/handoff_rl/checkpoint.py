from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Awaitable, Iterable, Iterator, TypeVar

from .data.types import MultiDocExample


def example_fingerprint(example: MultiDocExample) -> str:
    return hashlib.sha256(
        json.dumps(asdict(example), ensure_ascii=False, sort_keys=True).encode("utf-8"),
    ).hexdigest()


T = TypeVar("T")


async def gather(calls: Iterable[Awaitable[T]]) -> list[T]:
    tasks = [asyncio.ensure_future(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


class ExampleCheckpoint:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict[str, Any]] = {}
        created = not path.exists()
        with path.open("a+b") as source:
            source.seek(0)
            while line := source.readline():
                try:
                    record = json.loads(line)
                except ValueError as error:
                    if not line.endswith(b"\n"):
                        # An interrupted append can leave an incomplete final row.
                        source.truncate(source.tell() - len(line))
                        break
                    raise ValueError(f"{path}: invalid checkpoint row") from error
                key = record["example_id"]
                if key in self.rows:
                    raise ValueError(f"{path}: duplicate example_id {key!r}")
                self.rows[key] = record
                if not line.endswith(b"\n"):
                    source.write(b"\n")
                    break
        if created:
            sync_directory(path.parent)

    def get(self, example_id: str, fingerprint: str) -> dict[str, Any] | None:
        row = self.rows.get(example_id)
        if row is not None and row["example_sha256"] != fingerprint:
            raise ValueError(f"dataset changed for {example_id!r} in {self.path}; use a new output directory")
        return row

    def append(self, example_id: str, fingerprint: str, payload: dict[str, Any]) -> dict[str, Any]:
        row = {"example_id": example_id, "example_sha256": fingerprint, **payload}
        with self.path.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
        self.rows[example_id] = row
        return row

def check_settings(path: Path, settings: dict[str, Any]) -> None:
    text = json.dumps(settings, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(text):
            raise ValueError(f"settings changed in {path}; use a new output directory")
    else:
        atomic_write(path, text)


def atomic_write(path: Path, text: str) -> None:
    temporary = path.with_name(f"{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as sink:
        sink.write(text)
        sink.flush()
        os.fsync(sink.fileno())
    temporary.replace(path)
    sync_directory(path.parent)


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def output_lock(path: Path) -> Iterator[None]:
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another run is using {path}") from error
        yield
