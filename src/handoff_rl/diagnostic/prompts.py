from __future__ import annotations

import json
import re
from typing import Sequence

from ..data.types import DocumentItem, MultiDocExample, Question
from ..llm.client import Message

WORKER = (
    "Write a concise handoff for an orchestrator answering the task. Use your assigned evidence. "
    "Preserve relevant source names, exact values, dates, exceptions, and conflicting details."
)
ORCHESTRATOR = "Answer the task using the supplied evidence. Follow the task's requested output format."
JUDGE = (
    "Grade the predicted answer against the reference. A correct answer includes all required points "
    "and preserves relevant values, order, and qualifications. Return 1 for correct and 0 otherwise."
)


def transcript(documents: Sequence[DocumentItem]) -> str:
    return "\n\n".join(f"{doc.title}\n{doc.text}" if doc.title else doc.text for doc in documents)


def task_text(example: MultiDocExample | Question, evidence: str) -> str:
    fields = {"question": example.question, "instruction": example.instruction, "docs": evidence}
    if example.prompt_template:
        prompt = re.sub(
            r"\{(question|instruction|docs)\}", lambda match: fields[match[1]], example.prompt_template,
        )
        if evidence and "{docs}" not in example.prompt_template:
            prompt = f"{evidence}\n\n{prompt}"
        return prompt
    return "\n\n".join(part for part in (evidence, example.instruction, example.question) if part)


def worker_messages(example: MultiDocExample, documents: Sequence[DocumentItem]) -> list[Message]:
    return [
        {"role": "system", "content": WORKER},
        {"role": "user", "content": task_text(example, transcript(documents))},
    ]


def orchestrator_messages(example: MultiDocExample, handoffs: Sequence[str]) -> list[Message]:
    evidence = "\n\n".join(f"Worker {index} handoff\n{text}" for index, text in enumerate(handoffs, 1))
    return [{"role": "system", "content": ORCHESTRATOR}, {"role": "user", "content": task_text(example, evidence)}]


def raw_messages(example: MultiDocExample) -> list[Message]:
    return [
        {"role": "system", "content": ORCHESTRATOR},
        {"role": "user", "content": task_text(example, transcript(example.documents))},
    ]


def judge_messages(example: MultiDocExample | Question, answer: str, score_100: bool) -> list[Message]:
    payload = {
        "task": task_text(example, ""),
        "reference": example.answer,
        "prediction": answer,
    }
    fields = 'Use the integer field "correct".'
    if score_100:
        fields += ' Also include an integer field "score_100" between 0 and 100.'
    return [
        {"role": "system", "content": f"{JUDGE} Reply with only a JSON object. {fields}"},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
