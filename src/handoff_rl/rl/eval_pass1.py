from __future__ import annotations

import asyncio
import fcntl
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from ..checkpoint import ExampleCheckpoint, atomic_write, check_settings, example_fingerprint, gather
from ..data.types import MultiDocExample
from ..diagnostic.evaluator import Evaluator
from ..llm.client import LLMClient, strip_thinking
from .config import Pass1Config
from .rollout import handoff_prompts, synthesize


@dataclass(frozen=True)
class Pass1Result:
    examples: int
    correct: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.examples


class Pass1Evaluator:
    def __init__(
        self, worker: LLMClient, orchestrator: LLMClient, evaluator: Evaluator, config: Pass1Config,
        *, orchestrator_model: str, parallel_examples: int = 16,
    ) -> None:
        if parallel_examples < 1:
            raise ValueError("parallel_examples must be positive")
        self.worker = worker
        self.orchestrator = orchestrator
        self.evaluator = evaluator
        self.config = config
        self.orchestrator_model = orchestrator_model
        self.parallel_examples = parallel_examples

    async def run(
        self, examples: Sequence[MultiDocExample], *, worker_model: str, output_dir: Path,
        policy_id: str, client_settings: dict[str, object] | None = None,
    ) -> Pass1Result:
        if not examples or len({example.example_id for example in examples}) != len(examples):
            raise ValueError("evaluation requires a nonempty set of unique example IDs")
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"another evaluation is using {output_dir}") from error
            check_settings(output_dir / "settings.json", {
                "config": asdict(self.config), "policy": policy_id, "orchestrator_model": self.orchestrator_model,
                "scoring": {"mode": self.evaluator.mode, "max_tokens": self.evaluator.max_tokens,
                            "score_100": self.evaluator.score_100},
                "clients": client_settings or {},
                "test_ids": sorted(example.example_id for example in examples),
            })
            records = [ExampleCheckpoint(output_dir / name) for name in (
                "handoffs.jsonl", "answers.jsonl", "scores.jsonl",
            )]
            capacity = asyncio.Semaphore(self.parallel_examples)

            async def score(example: MultiDocExample) -> int:
                async with capacity:
                    return await self._score(example, worker_model, *records)

            scores = await gather(score(example) for example in examples)
            result = Pass1Result(len(scores), sum(scores))
            atomic_write(output_dir / "summary.json", json.dumps({
                **asdict(result), "pass_at_1": result.accuracy,
            }, indent=2) + "\n")
            return result

    async def _score(
        self, example: MultiDocExample, worker_model: str,
        handoff_log: ExampleCheckpoint, answer_log: ExampleCheckpoint, score_log: ExampleCheckpoint,
    ) -> int:
        key = example.example_id
        fingerprint = example_fingerprint(example)
        handoffs = handoff_log.get(key, fingerprint)
        if handoffs is None:
            reports = await gather(
                self.worker.complete(messages, max_tokens=self.config.handoff_tokens, temperature=0.0, n=1,
                                     model=worker_model)
                for messages in handoff_prompts(example, self.config.agents)
            )
            handoffs = handoff_log.append(key, fingerprint, {
                "reports": [asdict(result.choices[0]) for result in reports],
            })
        answer = answer_log.get(key, fingerprint)
        if answer is None:
            handoff_texts = [
                strip_thinking(report["text"]) if self.config.worker_thinking else report["text"]
                for report in handoffs["reports"]
            ]
            text = await synthesize(self.orchestrator, self.orchestrator_model, example,
                                    handoff_texts, self.config.answer_tokens)
            answer = answer_log.append(key, fingerprint, {"answer": text})
        score = score_log.get(key, fingerprint)
        if score is None:
            result = await self.evaluator.score(example, answer["answer"])
            score = score_log.append(key, fingerprint, {"correct": result.correct})
        return int(score["correct"])
