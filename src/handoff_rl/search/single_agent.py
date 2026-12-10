from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
from uuid import uuid4

from ..checkpoint import ExampleCheckpoint, atomic_write, check_settings, gather, output_lock
from ..data.types import DocumentItem, MultiDocExample
from ..diagnostic.evaluator import Evaluator
from ..llm.client import LLMClient, Message, strip_thinking
from .bm25 import BM25Retriever, format_hits
from .common import elapsed, normalized_titles, query_fingerprint, query_row
from .explorer import extract_search_query

_ANSWER = re.compile(r"<answer>(.*?)(?:</answer>|\Z)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class SingleAgentSearchConfig:
    max_turns: int = 9
    top_k: int = 5
    max_chars_per_hit: int = 1200
    step_tokens: int = 256
    answer_tokens: int = 512
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.max_turns, self.top_k, self.max_chars_per_hit, self.step_tokens, self.answer_tokens) < 1:
            raise ValueError("turn, hit, character, and token budgets must be positive")


def extract_final_answer(text: str) -> str:
    visible = strip_thinking(text)
    match = _ANSWER.search(visible)
    return match[1].strip() if match else visible.strip()


def _evaluation_example(row: dict[str, Any]) -> MultiDocExample:
    return MultiDocExample(
        example_id=row["example_id"], question=row["question"], answer=row["answer"],
        documents=(DocumentItem("placeholder", "", "single_agent_search"),),
        task=row["task"], level=row["level"], set_id=row.get("set"),
        instruction=row["instruction"], prompt_template=row.get("prompt_template", ""),
    )


class SingleAgentSearchEvaluator:
    def __init__(
        self, client: LLMClient, retriever: BM25Retriever, evaluator: Evaluator,
        config: SingleAgentSearchConfig, output_dir: Path, *,
        parallel_examples: int = 32, client_settings: dict[str, object] | None = None,
    ) -> None:
        if parallel_examples < 1:
            raise ValueError("parallel_examples must be positive")
        self.client = client
        self.retriever = retriever
        self.evaluator = evaluator
        self.config = config
        self.output_dir = output_dir
        self.parallel_examples = parallel_examples
        self.settings = {
            "schema_version": 1, "baseline": "single_agent_search",
            "search": asdict(config), "retriever": retriever.settings,
            "scoring": {"mode": evaluator.mode, "max_tokens": evaluator.max_tokens, "score_100": evaluator.score_100},
            "clients": client_settings or {},
        }

    async def run(
        self, examples: Sequence[Mapping[str, Any] | MultiDocExample], *,
        on_example: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        rows = [query_row(example) for example in examples]
        if not rows or len({row["example_id"] for row in rows}) != len(rows):
            raise ValueError("expected a nonempty selection with unique example IDs")
        with output_lock(self.output_dir):
            check_settings(self.output_dir / "run_config.json", self.settings)
            trajectories = ExampleCheckpoint(self.output_dir / "01_trajectories.jsonl")
            scores = ExampleCheckpoint(self.output_dir / "02_scores.jsonl")
            return await self._run_locked(rows, trajectories, scores, on_example)

    async def _run_locked(
        self, rows: list[dict[str, Any]], trajectories: ExampleCheckpoint, scores: ExampleCheckpoint,
        on_example: Callable[[], None] | None,
    ) -> dict[str, Any]:
        run_id = uuid4().hex
        pending = []
        for row in rows:
            example_id = row["example_id"]
            fingerprint = query_fingerprint(row)
            traj = trajectories.get(example_id, fingerprint)
            score = scores.get(example_id, fingerprint)
            if score is not None and traj is None:
                raise ValueError(f"incomplete single-agent checkpoint chain for {example_id!r}")
            if score is None:
                pending.append((row, fingerprint, traj))
            elif on_example is not None:
                on_example()

        queue = iter(pending)

        async def work() -> None:
            for row, fingerprint, traj in queue:
                example_id = row["example_id"]
                if traj is None:
                    start = perf_counter()
                    turns, answer = await self._solve(row)
                    traj = trajectories.append(example_id, fingerprint, {
                        "turns": turns, "answer": answer, "timing": [run_id, start, perf_counter()],
                    })
                scored = await self.evaluator.score(_evaluation_example(row), traj["answer"])
                scores.append(example_id, fingerprint, {"correct": scored.correct})
                if on_example is not None:
                    on_example()

        await gather(work() for _ in range(min(len(pending), self.parallel_examples)))
        return _write_summary(self.output_dir, rows, trajectories, scores)

    async def _solve(self, row: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
        config = self.config
        task_prompt = "\n\n".join(part for part in (row["instruction"], row["question"]) if part)
        messages: list[Message] = [
            {"role": "system", "content": (
                "Answer the question using multi-step Wikipedia search. To look up facts, emit "
                "<search>concise query</search>. Search results arrive in <information>...</information>. "
                "When you have enough evidence, reply with <answer>final answer</answer> following the task format."
            )},
            {"role": "user", "content": task_prompt},
        ]
        turns: list[dict[str, Any]] = []
        for turn in range(1, config.max_turns + 1):
            result = await self.client.complete(
                messages, max_tokens=max(config.step_tokens, config.answer_tokens),
                temperature=0.0, seed=config.seed, stop=["</search>"],
            )
            raw = result.choices[0].text
            query = extract_search_query(raw)
            if query is None:
                return turns, extract_final_answer(raw)
            hits = self.retriever.search(query, top_k=config.top_k)
            formatted = format_hits(hits, config.max_chars_per_hit)
            messages = [
                *messages,
                {"role": "assistant", "content": f"<search>{query}</search>"},
                {"role": "user", "content": f"<information>\n{formatted}\n</information>"},
            ]
            turns.append({
                "turn": turn, "query": query,
                "hit_doc_ids": [hit.doc_id for hit in hits],
                "hit_titles": [hit.title for hit in hits],
            })
        final_messages: list[Message] = [
            *messages,
            {"role": "user", "content": (
                "Search budget reached. Based on the gathered information above, provide the final answer now "
                "inside <answer>...</answer>."
            )},
        ]
        final = await self.client.complete(
            final_messages, max_tokens=config.answer_tokens, temperature=0.0, seed=config.seed,
        )
        return turns, extract_final_answer(final.choices[0].text)


def _slice_metrics(
    rows: list[dict[str, Any]], trajectories: ExampleCheckpoint, scores: ExampleCheckpoint,
) -> dict[str, int | float | None]:
    count = len(rows)
    timings = [trajectories.rows[row["example_id"]]["timing"] for row in rows]
    total_seconds = elapsed(timings)
    correct = sum(int(scores.rows[row["example_id"]]["correct"]) for row in rows)
    total_turns = sum(len(trajectories.rows[row["example_id"]]["turns"]) for row in rows)
    evaluated = any_hits = all_hits = 0
    for row in rows:
        gold = normalized_titles(row["metadata"].get("gold_titles"))
        if not gold:
            continue
        evaluated += 1
        retrieved = normalized_titles([
            title for turn in trajectories.rows[row["example_id"]]["turns"] for title in turn["hit_titles"]
        ])
        hit = gold & retrieved
        any_hits += bool(hit)
        all_hits += hit == gold
    return {
        "examples": count,
        "correct": correct,
        "pass_at_1": correct / count,
        "avg_search_turns": total_turns / count,
        "wall_clock_seconds": total_seconds,
        "seconds_per_example": total_seconds / count,
        "gold_evaluated_examples": evaluated,
        "any_gold_hit_rate": any_hits / evaluated if evaluated else None,
        "all_gold_hit_rate": all_hits / evaluated if evaluated else None,
    }


def _write_summary(
    output_dir: Path, rows: list[dict[str, Any]], trajectories: ExampleCheckpoint, scores: ExampleCheckpoint,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    overall = _slice_metrics(rows, trajectories, scores)
    by_task = {task: _slice_metrics(group, trajectories, scores) for task, group in sorted(groups.items())}
    summary = {"overall": overall, "by_task": by_task}
    atomic_write(output_dir / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    columns = {
        "examples": "Examples",
        "correct": "Correct",
        "pass_at_1": "Pass@1",
        "avg_search_turns": "Avg search turns",
        "wall_clock_seconds": "Wall-clock seconds",
        "seconds_per_example": "Seconds per example",
        "gold_evaluated_examples": "Gold-evaluated",
        "any_gold_hit_rate": "Any gold hit",
        "all_gold_hit_rate": "All gold hit",
    }
    lines = [
        "# Single-Agent Multi-Turn Search", "",
        "| Slice | " + " | ".join(columns.values()) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for label, metrics in [("Overall", overall), *((f"Task · {task}", stats) for task, stats in by_task.items())]:
        cells = [label]
        for key in columns:
            val = metrics[key]
            if val is None:
                cells.append("—")
            elif key == "pass_at_1" or key.endswith("_rate"):
                cells.append(f"{val:.1%}")
            else:
                cells.append(f"{val:.3f}" if isinstance(val, float) else str(val))
        lines.append("| " + " | ".join(cells) + " |")
    atomic_write(output_dir / "summary.md", "\n".join(lines) + "\n")
    return summary
