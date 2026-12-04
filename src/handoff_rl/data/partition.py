from __future__ import annotations

from typing import Sequence

from .types import DocumentItem


def partition_documents(
    documents: Sequence[DocumentItem], agents: int,
) -> tuple[tuple[DocumentItem, ...], ...]:
    """Assign longer documents first to the worker with the lightest load."""
    if agents < 1:
        raise ValueError("agents must be positive")
    lengths = [len(doc.text) for doc in documents]
    loads = [0] * agents
    groups: list[list[int]] = [[] for _ in range(agents)]
    for index in sorted(range(len(documents)), key=lengths.__getitem__, reverse=True):
        worker = min(range(agents), key=lambda i: (loads[i], len(groups[i]), i))
        groups[worker].append(index)
        loads[worker] += lengths[index]
    return tuple(tuple(documents[index] for index in sorted(group)) for group in groups)
