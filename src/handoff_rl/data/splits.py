from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

from .generic_jsonl import read_jsonl


def validate_disjoint(train_ids: Sequence[str], test_ids: Sequence[str]) -> None:
    train, test = set(train_ids), set(test_ids)
    if not train.isdisjoint(test):
        raise ValueError(f"train/test overlap: {', '.join(sorted(train & test)[:10])}")
    if len(train) != len(train_ids) or len(test) != len(test_ids):
        raise ValueError("train and test must have unique example IDs")
    if not train or not test:
        raise ValueError("train and test must both be nonempty")


def read_test_ids(path: Path) -> list[str]:
    """Read a text ID list or JSONL records with example_id (or id)."""
    if path.suffix == ".jsonl":
        return [row_id(row, path, number) for number, row in read_jsonl(path)]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_id(row: dict[str, object], path: Path, line_number: int) -> str:
    value = row.get("example_id", row.get("id"))
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"{path}:{line_number}: an example_id or id is required")
    return str(value)


def select_test_ids(
    example_ids: Sequence[str], *, test_ids: Sequence[str] | None = None, test_limit: int | None = None,
    seed: int = 0,
) -> list[str]:
    if not example_ids:
        raise ValueError("dataset must be nonempty")
    if len(set(example_ids)) != len(example_ids):
        raise ValueError("dataset must have unique example IDs")
    ordered = sorted(example_ids)
    if test_limit is not None:
        if test_ids is not None:
            raise ValueError("provide exactly one of a test ID list or a test limit")
        if not 0 < test_limit <= len(ordered):
            raise ValueError("test limit must be positive and no larger than the dataset")
        return sorted(random.Random(seed).sample(ordered, test_limit))
    if test_ids is None:
        return ordered
    test_set = set(test_ids)
    if not test_set or len(test_set) != len(test_ids):
        raise ValueError("the test list must contain a nonempty set of unique example IDs")
    if unknown := test_set.difference(ordered):
        raise ValueError(f"unknown test IDs: {', '.join(sorted(unknown)[:10])}")
    return list(test_ids)


def split_ids(
    example_ids: Sequence[str], *, test_ids: Sequence[str] | None = None,
    test_limit: int | None = None, train_limit: int | None = None, seed: int = 0,
) -> tuple[list[str], list[str]]:
    if test_ids is None and test_limit is None:
        raise ValueError("provide exactly one of a test ID list or a test limit")
    test = select_test_ids(example_ids, test_ids=test_ids, test_limit=test_limit, seed=seed)
    train_ids = sorted(set(example_ids).difference(test))
    if train_limit is not None:
        if not 0 < train_limit <= len(train_ids):
            raise ValueError("train limit must be positive and no larger than the non-test set")
        train_ids = sorted(random.Random(f"{seed}:train").sample(train_ids, train_limit))
    validate_disjoint(train_ids, test)
    return train_ids, test
