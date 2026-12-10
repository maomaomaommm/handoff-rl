from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

from ..checkpoint import ExampleCheckpoint, example_fingerprint, gather
from ..data.types import MultiDocExample
from ..llm.client import Completion, LLMClient, strip_thinking
from .config import Pass1Config
from .rollout import handoff_prompts


class GreedyHandoffCache:
    """Cache one greedy completion per worker prompt in an example."""

    def __init__(self, path: Path, client: LLMClient, model: str, config: Pass1Config) -> None:
        self.checkpoint = ExampleCheckpoint(path)
        self.client = client
        self.model = model
        self.config = config

    def _read(self, example: MultiDocExample, fingerprint: str) -> list[Completion] | None:
        row = self.checkpoint.get(example.example_id, fingerprint)
        if row is None:
            return None
        if len(row["reports"]) != self.config.agents:
            raise ValueError(f"{self.checkpoint.path}: wrong handoff count for {example.example_id!r}")
        return [Completion(**report) for report in row["reports"]]

    def reports(self, example: MultiDocExample) -> list[Completion]:
        reports = self._read(example, example_fingerprint(example))
        if reports is None:
            raise ValueError(f"missing cached handoffs for {example.example_id!r}")
        return reports

    async def get_or_generate(self, example: MultiDocExample) -> list[Completion]:
        fingerprint = example_fingerprint(example)
        reports = self._read(example, fingerprint)
        if reports is not None:
            return reports
        results = await gather(
            self.client.complete(messages, max_tokens=self.config.handoff_tokens, temperature=0.0, model=self.model)
            for messages in handoff_prompts(example, self.config.agents)
        )
        reports = [replace(result.choices[0], text=strip_thinking(result.choices[0].text)) for result in results]
        self.checkpoint.append(example.example_id, fingerprint, {"reports": [asdict(report) for report in reports]})
        return reports

    async def populate(self, examples: Sequence[MultiDocExample], *, parallel_examples: int) -> None:
        if parallel_examples < 1 or len({example.example_id for example in examples}) != len(examples):
            raise ValueError("handoff cache requires positive concurrency and unique example IDs")
        queue = iter(examples)

        async def work() -> None:
            for example in queue:
                await self.get_or_generate(example)

        await gather(work() for _ in range(min(len(examples), parallel_examples)))
