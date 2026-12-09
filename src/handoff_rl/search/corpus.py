from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import islice, zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Iterable

from ..data.generic_jsonl import read_jsonl


@dataclass(frozen=True)
class SearchDocument:
    doc_id: str
    title: str
    text: str


def write_corpus_jsonl(path: Path, documents: Iterable[SearchDocument]) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as sink:
        temporary = Path(sink.name)
        try:
            for doc in documents:
                row = {"doc_id": doc.doc_id, "title": doc.title, "text": doc.text}
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def load_corpus_jsonl(path: Path) -> list[SearchDocument]:
    documents = []
    for number, row in read_jsonl(path):
        values = (row.get("doc_id"), row.get("title"), row.get("text"))
        if not all(isinstance(value, str) for value in values):
            raise ValueError(f"{path}:{number}: doc_id, title, and text must be strings")
        documents.append(SearchDocument(row["doc_id"], row["title"], row["text"]))
    return documents


def convert_2wiki_row(row: dict[str, Any], index: int = 0) -> dict[str, Any]:
    facts = row.get("supporting_facts") or []
    if isinstance(facts, str):
        facts = json.loads(facts)
    titles = facts["title"] if isinstance(facts, dict) else (title for title, _ in facts)
    qtype = row["type"]
    return {
        "example_id": str(row.get("id") or row.get("_id") or f"2wiki_{index}"),
        "question": row["question"].strip(),
        "answer": row["answer"].strip(),
        "task": f"2wiki_{qtype}",
        "level": 4 if qtype == "bridge_comparison" else 2,
        "instruction": "Answer the question concisely with only the exact final answer (no explanation).",
        "metadata": {"type": qtype, "gold_titles": list(dict.fromkeys(title.strip() for title in titles))},
    }


def extract_2wiki_corpus(rows_iter: Iterable[dict[str, Any]]) -> list[SearchDocument]:
    seen: set[tuple[str, str]] = set()
    documents = []
    for row in rows_iter:
        context = row["context"]
        if isinstance(context, str):
            context = json.loads(context)
        if isinstance(context, dict):
            titles, sentence_groups = context["title"], context["sentences"]
            if len(titles) != len(sentence_groups):
                raise ValueError("2Wiki context title and sentences lengths must match")
            context = zip(titles, sentence_groups)
        for title, sentences in context:
            title = title.strip()
            text = " ".join(sentence.strip() for sentence in sentences if sentence.strip())
            key = (title, text)
            if key not in seen:
                seen.add(key)
                documents.append(SearchDocument(f"wiki_{len(documents) + 1}", title, text))
    return documents


def stratified_sample(
    rows: Iterable[dict[str, Any]], limit: int, seed: int, key: str = "task",
) -> list[dict[str, Any]]:
    """Sample in round-robin order, redistributing spots when a stratum runs out."""
    if limit < 0:
        raise ValueError("limit must be nonnegative")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    aliases = {"composition": "compositional", "2wiki_composition": "2wiki_compositional"}
    for row in rows:
        label = row[key]
        groups[aliases.get(label, label)].append(row)
    rng = random.Random(seed)
    strata = [groups[label] for label in sorted(groups)]
    rng.shuffle(strata)
    for group in strata:
        rng.shuffle(group)
    balanced = (row for batch in zip_longest(*strata) for row in batch if row is not None)
    return list(islice(balanced, limit))
