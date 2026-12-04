from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Collection, Iterator

from .types import DocumentItem, MultiDocExample


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield line_number, row


def select_rows(
    path: Path,
    *,
    types: Collection[str] | None,
    levels: Collection[int] | None,
    sets: Collection[int] | None,
    limit: int | None,
    seed: int,
) -> list[tuple[int, dict[str, Any]]]:
    if limit is not None and limit < 0:
        raise ValueError("limit must be nonnegative")
    rows = []
    for line_number, row in read_jsonl(path):
        if types is not None and row.get("task", row.get("type", "generic")) not in types:
            continue
        try:
            if levels is not None and optional_int(row.get("level")) not in levels:
                continue
            if sets is not None and optional_int(row.get("set")) not in sets:
                continue
        except (TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        rows.append((line_number, row))
    return random.Random(seed).sample(rows, limit) if limit is not None and limit < len(rows) else rows


def optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def load_generic_jsonl(
    path: Path,
    *,
    types: Collection[str] | None = None,
    levels: Collection[int] | None = None,
    sets: Collection[int] | None = None,
    limit: int | None = None,
    seed: int = 0,
    example_ids: Collection[str] | None = None,
) -> list[MultiDocExample]:
    examples = []
    for line_number, row in select_rows(path, types=types, levels=levels, sets=sets, limit=limit, seed=seed):
        try:
            example_id = row.get("example_id", row.get("id"))
            if example_ids is not None and str(example_id) not in example_ids:
                continue
            documents = row["documents"]
            if not isinstance(documents, list) or not documents:
                raise ValueError("documents must be a nonempty list")
            if not isinstance(example_id, (str, int)) or not str(example_id).strip():
                raise ValueError("an example_id or id is required")
            examples.append(MultiDocExample(
                example_id=str(example_id),
                question=row["question"],
                answer=row["answer"],
                documents=tuple(_document(doc, index) for index, doc in enumerate(documents, 1)),
                task=row.get("task", row.get("type", "generic")),
                level=optional_int(row.get("level")),
                set_id=optional_int(row.get("set")),
                instruction=row.get("instruction", ""),
                prompt_template=row.get("prompt_template", ""),
            ))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    return examples


def _document(value: Any, index: int) -> DocumentItem:
    if isinstance(value, str):
        return DocumentItem(str(index), "", value)
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        return DocumentItem(str(value.get("doc_id", index)), value.get("title", ""), value["content"])
    raise ValueError(f"document {index} must be a string or an object with string content")
