#!/usr/bin/env python3
"""Prepare the 2WikiMultihopQA search corpus and query splits."""
from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Any

from handoff_rl.checkpoint import atomic_write
from handoff_rl.data.splits import validate_disjoint
from handoff_rl.search import BM25Retriever, convert_2wiki_row, extract_2wiki_corpus, stratified_sample, write_corpus_jsonl

if TYPE_CHECKING:
    from datasets import DatasetDict

_DATASETS = ("framolfese/2WikiMultihopQA", "xanhho/2WikiMultihopQA")
_SPLITS = ("train", "validation", "test")


def _load_dataset(dataset_name: str | None) -> DatasetDict:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError("Install handoff-rl[search] to load 2WikiMultihopQA") from error

    names = (dataset_name,) if dataset_name else _DATASETS
    errors = []
    for name in names:
        try:
            return load_dataset(name)
        except Exception as error:
            errors.append(f"{name}: {error}")
    raise RuntimeError("Failed to load 2WikiMultihopQA\n" + "\n".join(errors))


def _labeled_queries(dataset: DatasetDict) -> dict[str, list[dict[str, Any]]]:
    queries = {}
    offset = 0
    for split in _SPLITS:
        if split not in dataset:
            continue
        rows = dataset[split]
        queries[split] = [
            convert_2wiki_row(row, index)
            for index, row in enumerate(rows, offset)
            if isinstance(row.get("answer"), str) and row["answer"].strip()
        ]
        offset += len(rows)
    return queries


def _prepare(args: argparse.Namespace) -> None:
    dataset = _load_dataset(args.dataset_name)
    queries = _labeled_queries(dataset)
    held_out_split = "test" if queries.get("test") else "validation"
    train = stratified_sample(queries.get("train", []), args.train_limit, args.seed)
    test = stratified_sample(queries.get(held_out_split, []), args.test_limit, args.seed)
    validate_disjoint([row["example_id"] for row in train], [row["example_id"] for row in test])
    diag = stratified_sample(test, min(args.diag_limit, len(test)), args.seed)

    corpus = extract_2wiki_corpus(chain.from_iterable(dataset[split] for split in _SPLITS if split in dataset))
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = output_dir / "corpus.jsonl"
    write_corpus_jsonl(corpus_path, corpus)
    print(f"Wrote {len(corpus)} documents to {corpus_path}")
    if not args.skip_index:
        index_dir = output_dir / "bm25_index"
        BM25Retriever(corpus, backend=args.backend).save(index_dir)
        print(f"Saved BM25 index to {index_dir}")
    for filename, rows in (
        ("queries_train_2000.jsonl", train),
        ("queries_test_500.jsonl", test),
        ("queries_diag_200.jsonl", diag),
        ("queries_rl_2500.jsonl", train + test),
    ):
        path = output_dir / filename
        atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        print(f"Wrote {len(rows)} queries to {path}")
    print(f"Held-out queries use the {held_out_split} split.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", help="Optional Hugging Face dataset repository override")
    parser.add_argument("--output-dir", type=Path, default=Path("data/2wiki_search"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=2000)
    parser.add_argument("--test-limit", type=int, default=500)
    parser.add_argument("--diag-limit", type=int, default=200)
    parser.add_argument("--backend", choices=("auto", "bm25s", "python"), default="auto")
    parser.add_argument("--skip-index", action="store_true")
    try:
        _prepare(parser.parse_args())
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Preparation error: {error}\n")


if __name__ == "__main__":
    main()
