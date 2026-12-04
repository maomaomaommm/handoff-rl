from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Sequence, TypeVar

from ..data.partition import partition_documents
from ..data.types import MultiDocExample
from ..llm.client import ChatResult, LLMClient, Message
from .evaluator import Evaluator
from .matching import make_pairings, marginal_advantages
from .prompts import orchestrator_messages, raw_messages, worker_messages
from .report import atomic_write, write_summary

CHECKPOINTS = (
    "01_default_handoffs.jsonl",
    "02_raw_dump.jsonl",
    "03_resampled_handoffs.jsonl",
    "04_cross_paired_answers.jsonl",
    "05_evaluations.jsonl",
)

T = TypeVar("T")


async def _gather(calls: Iterable[Awaitable[T]]) -> list[T]:
    tasks = [asyncio.ensure_future(call) for call in calls]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass(frozen=True)
class RunConfig:
    agents: int = 4
    candidates: int = 8
    rounds: int = 3
    handoff_tokens: int = 200
    answer_tokens: int = 1024
    max_context_tokens: int | None = None
    seed: int = 0

    def __post_init__(self) -> None:
        if min(self.agents, self.candidates, self.rounds, self.handoff_tokens, self.answer_tokens) < 1:
            raise ValueError("agent, candidate, round, and token budgets must be positive")
        if self.max_context_tokens is not None and self.max_context_tokens <= self.answer_tokens:
            raise ValueError("max context tokens must exceed the answer token budget")


class _Checkpoint:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: dict[str, dict[str, Any]] = {}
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


class DiagnosticRunner:
    def __init__(
        self, client: LLMClient, evaluator: Evaluator, config: RunConfig, output_dir: Path, *,
        parallel_examples: int = 64, client_settings: dict[str, object] | None = None,
    ) -> None:
        if parallel_examples < 1:
            raise ValueError("parallel_examples must be positive")
        self.client = client
        self.evaluator = evaluator
        self.config = config
        self.output_dir = output_dir
        self.parallel_examples = parallel_examples
        self.settings = {
            "schema_version": 1,
            "diagnostic": asdict(config),
            "evaluation": {
                "mode": evaluator.mode, "score_100": evaluator.score_100, "max_tokens": evaluator.max_tokens,
            },
            "clients": client_settings or {},
        }

    async def run(
        self, examples: Sequence[MultiDocExample], *, on_example: Callable[[], None] | None = None,
    ) -> dict[str, dict[str, Any]]:
        if not examples or len({example.example_id for example in examples}) != len(examples):
            raise ValueError("expected a nonempty selection with unique example IDs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"another diagnostic is using {self.output_dir}") from error
            return await self._run_locked(examples, on_example)

    async def _run_locked(
        self, examples: Sequence[MultiDocExample], on_example: Callable[[], None] | None,
    ) -> dict[str, dict[str, Any]]:
        config_path = self.output_dir / "run_config.json"
        config_text = json.dumps(self.settings, sort_keys=True, indent=2)
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != json.loads(config_text):
                raise ValueError("diagnostic settings changed; use a new output directory")
        else:
            atomic_write(config_path, config_text + "\n")

        checkpoints = [_Checkpoint(self.output_dir / name) for name in CHECKPOINTS]
        pending = iter(examples)
        evaluations: dict[str, dict[str, Any]] = {}

        async def work() -> None:
            for example in pending:
                evaluations[example.example_id] = await self._run_example(example, checkpoints)
                if on_example is not None:
                    on_example()

        await _gather(work() for _ in range(min(len(examples), self.parallel_examples)))
        return write_summary(self.output_dir, [evaluations[example.example_id] for example in examples])

    async def _run_example(
        self, example: MultiDocExample, checkpoints: list[_Checkpoint],
    ) -> dict[str, Any]:
        fingerprint = hashlib.sha256(
            json.dumps(asdict(example), ensure_ascii=False, sort_keys=True).encode("utf-8"),
        ).hexdigest()
        records = [checkpoint.get(example.example_id, fingerprint) for checkpoint in checkpoints]
        if any(left is None and right is not None for left, right in zip(records, records[1:])):
            raise ValueError(f"incomplete checkpoint chain for {example.example_id!r}")
        default, raw, samples, paired, evaluation = records
        if evaluation is not None:
            return evaluation

        def save(stage: int, payload: dict[str, Any]) -> dict[str, Any]:
            return checkpoints[stage].append(example.example_id, fingerprint, payload)

        config = self.config
        raw_prompt = raw_messages(example) if raw is None else None
        raw_usage = await self._check_raw_context(example.example_id, raw_prompt) if raw_prompt else None
        if default is None or samples is None:
            groups = partition_documents(example.documents, config.agents)
            prompts = [worker_messages(example, group) for group in groups]
        else:
            prompts = []

        if default is None:
            handoffs = await _gather(
                self.client.complete(messages, max_tokens=config.handoff_tokens) for messages in prompts
            )
            answer = await self._answer(example, [result.choices[0].text for result in handoffs])
            default = save(0, {
                "handoffs": [asdict(result) for result in handoffs],
                "answer": answer.choices[0].text,
                "answer_usage": asdict(answer),
                "worker_documents": [[doc.doc_id for doc in group] for group in groups],
            })
        if raw_prompt is not None and raw_usage is not None:
            if raw_usage["overflow"]:
                raw = save(1, {**raw_usage, "answer": "", "answer_usage": None})
            else:
                answer = await self.client.complete(raw_prompt, max_tokens=config.answer_tokens)
                raw = save(1, {**raw_usage, "answer": answer.choices[0].text, "answer_usage": asdict(answer)})
        if samples is None:
            rng = random.Random(f"{config.seed}:{example.example_id}:handoffs")
            candidates = await _gather(
                self.client.complete(
                    messages, max_tokens=config.handoff_tokens, temperature=0.9,
                    n=config.candidates, seed=rng.randrange(2**31),
                )
                for messages in prompts
            )
            samples = save(2, {"handoffs": [asdict(result) for result in candidates]})
        if paired is None:
            teams = make_pairings(
                config.agents, config.candidates, config.rounds, seed=f"{config.seed}:{example.example_id}",
            )
            reports = [[choice["text"] for choice in result["choices"]] for result in samples["handoffs"]]
            answers = await _gather(self._answer(example, [reports[i][m] for i, m in enumerate(team)]) for team in teams)
            paired = save(3, {"teams": teams, "answers": [answer.choices[0].text for answer in answers]})

        assert raw is not None
        return save(4, await self._evaluate(example, default["answer"], raw, paired))

    async def _check_raw_context(self, example_id: str, messages: list[Message]) -> dict[str, Any]:
        usage = await self.client.count_prompt(messages)
        limit = min(usage.context_limit, self.config.max_context_tokens or usage.context_limit)
        overflow = usage.tokens + self.config.answer_tokens > limit
        return {
            "input_chars": sum(len(message["content"]) for message in messages),
            "input_tokens": usage.tokens,
            "context_limit": limit,
            "overflow": overflow,
        }

    async def _answer(self, example: MultiDocExample, handoffs: Sequence[str]) -> ChatResult:
        return await self.client.complete(
            orchestrator_messages(example, handoffs), max_tokens=self.config.answer_tokens,
        )

    async def _evaluate(
        self, example: MultiDocExample, default_answer: str, raw: dict[str, Any], paired: dict[str, Any],
    ) -> dict[str, Any]:
        raw_overflow = bool(raw.get("overflow", False))
        to_score = [default_answer, *paired["answers"]] if raw_overflow else [default_answer, raw["answer"], *paired["answers"]]
        scores = await _gather(self.evaluator.score(example, answer) for answer in to_score)
        if raw_overflow:
            default, *pairings = scores
            raw_score_val = 0
            raw_score_100 = 0 if self.evaluator.score_100 else None
        else:
            default, raw_score, *pairings = scores
            raw_score_val = raw_score.correct
            raw_score_100 = raw_score.score_100
        rewards = [score.correct for score in pairings]
        values, advantages = marginal_advantages(paired["teams"], rewards, self.config.agents, self.config.candidates)
        evaluation = {
            "task": example.task,
            "level": example.level,
            "default_score": default.correct,
            "raw_dump_score": raw_score_val,
            "raw_overflow": raw_overflow,
            "pairing_scores": rewards,
            "oracle_score": max(rewards),
            "candidate_values": values,
            "advantages": advantages,
            "example_has_signal": min(rewards) != max(rewards),
            "agent_has_signal": [any(group) for group in advantages],
        }
        if self.evaluator.score_100:
            evaluation["scores_100"] = {
                "default": default.score_100,
                "raw_dump": raw_score_100,
                "pairings": [score.score_100 for score in pairings],
            }
        return evaluation
