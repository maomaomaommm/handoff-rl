#!/usr/bin/env python3
"""Prepare MuSiQue (answerable multi-hop multi-doc QA) in generic_jsonl format."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _infer_hops(row: dict[str, Any]) -> int:
    if isinstance(row.get("question_decomposition"), list) and row["question_decomposition"]:
        return len(row["question_decomposition"])
    match = re.match(r"(\d+)hop", str(row.get("id", "")))
    return int(match.group(1)) if match else 2


def _convert_row(row: dict[str, Any]) -> dict[str, Any]:
    hops = _infer_hops(row)
    documents = [
        {
            "doc_id": str(para.get("idx", idx)),
            "title": str(para.get("title", "")).strip(),
            "content": str(para.get("paragraph_text", "")).strip(),
        }
        for idx, para in enumerate(row["paragraphs"])
    ]
    return {
        "example_id": str(row["id"]),
        "question": str(row["question"]).strip(),
        "answer": str(row["answer"]).strip(),
        "documents": documents,
        "task": f"musique_{hops}hop",
        "level": hops,
        "instruction": "Answer the question concisely with only the exact final answer (no explanation).",
    }


def _load_split(dataset_name: str, split: str) -> Any:
    from datasets import load_dataset

    candidates = [dataset_name] if dataset_name else ["dgslibisey/MuSiQue", "bdsaglam/musique"]
    last_error: Exception | None = None
    for name in candidates:
        try:
            return load_dataset(name, split=split)
        except Exception as error:  # noqa: BLE001
            last_error = error
    raise RuntimeError(f"Failed to load MuSiQue split {split!r} from {candidates}") from last_error


def main() -> None:
    parser = argparse.ArgumentParser(description="Export answerable MuSiQue splits to generic JSONL.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/musique"))
    parser.add_argument("--dataset-name", default="", help="Optional HuggingFace dataset repo override.")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--dev-limit", type=int, default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, filename, limit in (
        ("train", "train.jsonl", args.train_limit),
        ("validation", "dev.jsonl", args.dev_limit),
    ):
        ds = _load_split(args.dataset_name, split)
        out_path = args.output_dir / filename
        written = 0
        with out_path.open("w", encoding="utf-8") as sink:
            for row in ds:
                if row.get("answerable") is False:
                    continue
                sink.write(json.dumps(_convert_row(row), ensure_ascii=False) + "\n")
                written += 1
                if limit is not None and written >= limit:
                    break
        print(f"Wrote {written} answerable rows to {out_path}")


if __name__ == "__main__":
    main()
