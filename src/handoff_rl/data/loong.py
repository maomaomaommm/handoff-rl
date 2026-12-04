from __future__ import annotations

import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Collection

from .generic_jsonl import optional_int, select_rows
from .types import DocumentItem, MultiDocExample

LEGAL_LEVEL_FOUR_INSTRUCTION = "阅读以上判决文书，我将给你若干份判决结果："


def load_loong(
    path: Path,
    doc_path: Path,
    *,
    types: Collection[str] | None = None,
    levels: Collection[int] | None = None,
    sets: Collection[int] | None = None,
    limit: int | None = None,
    seed: int = 0,
    example_ids: Collection[str] | None = None,
) -> list[MultiDocExample]:
    @lru_cache(maxsize=1)
    def legal_documents() -> dict[str, dict[str, str]]:
        with (doc_path / "legal" / "legal.json").open(encoding="utf-8") as source:
            return json.load(source)

    examples = []
    for line_number, row in select_rows(path, types=types, levels=levels, sets=sets, limit=limit, seed=seed):
        try:
            example_id = str(row["id"])
            if example_ids is not None and example_id not in example_ids:
                continue
            doc_type = row["type"]
            level = str(row["level"])
            instruction = row["instruction"]
            names = row["doc"]
            if not isinstance(names, list) or not names:
                raise ValueError("doc must be a nonempty list")
            documents = []
            for index, name in enumerate(names, 1):
                if doc_type == "financial":
                    documents.append(_financial(doc_path / doc_type, name, level))
                elif doc_type == "paper":
                    content = (doc_path / doc_type / name).read_text(encoding="utf-8")
                    title = content.partition("\n")[0].strip().strip("#").strip()
                    documents.append(DocumentItem(name, title, content))
                elif doc_type == "legal":
                    entry = legal_documents()[name]
                    content = entry["content"]
                    if level != "4" or LEGAL_LEVEL_FOUR_INSTRUCTION not in instruction:
                        content += entry["result"]
                    documents.append(DocumentItem(name, f"《判决文书{index}》", content))
                else:
                    raise ValueError(f"unknown Loong document type {doc_type!r}")
            if row.get("shuffle_doc", True):
                random.Random(f"{seed}:{example_id}").shuffle(documents)
            examples.append(MultiDocExample(
                example_id=example_id,
                question=row["question"],
                answer=row["answer"],
                documents=tuple(documents),
                task=doc_type,
                level=int(level),
                set_id=optional_int(row.get("set")),
                instruction=instruction,
                prompt_template=row["prompt_template"],
            ))
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
    return examples


def _financial(directory: Path, name: str, level: str) -> DocumentItem:
    prefix = "*" if level.strip() == "4" else "*2024-"
    pattern = f"{prefix}{name}*.txt"
    path = next(iter(sorted(directory.glob(pattern))), None)
    if path is None:
        raise FileNotFoundError(f"no financial document matches {directory / pattern}")
    title = f"《{path.stem.split('-')[-1]}》"
    return DocumentItem(name, title, path.read_text(encoding="utf-8"))
