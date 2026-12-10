from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

from ..data.generic_jsonl import optional_int
from ..data.types import MultiDocExample


def query_row(example: Mapping[str, Any] | MultiDocExample) -> dict[str, Any]:
    if isinstance(example, MultiDocExample):
        return query_row({
            "example_id": example.example_id, "question": example.question, "answer": example.answer,
            "task": example.task, "level": example.level, "set": example.set_id,
            "instruction": example.instruction, "prompt_template": example.prompt_template,
        })
    example_id = example.get("example_id", example.get("id"))
    if type(example_id) not in (str, int) or not str(example_id).strip():
        raise ValueError("an example_id or id is required")
    row = {
        "example_id": str(example_id),
        "question": example.get("question"),
        "answer": example.get("answer"),
        "task": example.get("task", example.get("type", "generic")),
        "level": optional_int(example.get("level")),
        "instruction": example.get("instruction", ""),
        "prompt_template": example.get("prompt_template", ""),
        "metadata": example.get("metadata", {}),
    }
    for field in ("question", "task", "instruction", "prompt_template"):
        if not isinstance(row[field], str):
            raise ValueError(f"{example_id}: {field} must be a string")
    if not row["question"].strip() or "answer" not in example or not isinstance(row["metadata"], dict):
        raise ValueError(f"{example_id}: expected a nonempty question, an answer, and object metadata")
    if example.get("set") is not None:
        row["set"] = optional_int(example["set"])
    if not row["prompt_template"]:
        del row["prompt_template"]
    return row


def elapsed(timings: Iterable[tuple[str, float, float]]) -> float:
    # Merge overlapping stage intervals so parallel examples count only once.
    elapsed, end, previous_run = 0.0, 0.0, None
    for run_id, start, stop in sorted(timings):
        elapsed += max(0.0, stop - (max(start, end) if run_id == previous_run else start))
        end = max(end, stop) if run_id == previous_run else stop
        previous_run = run_id
    return elapsed


def normalized_titles(titles: object) -> set[str]:
    if not isinstance(titles, (list, tuple)):
        return set()
    return {title.strip().casefold() for title in titles if isinstance(title, str) and title.strip()}


def query_fingerprint(row: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
