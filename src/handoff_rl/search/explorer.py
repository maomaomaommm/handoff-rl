from __future__ import annotations

import fcntl
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from itertools import chain, count
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Iterable, Mapping, Sequence, TypedDict
from uuid import uuid4

from ..checkpoint import ExampleCheckpoint, atomic_write, check_settings, gather
from ..data.generic_jsonl import optional_int
from ..data.types import DocumentItem, MultiDocExample
from ..llm.client import LLMClient, Message, strip_thinking
from .bm25 import BM25Retriever, format_hits

_BULLET = re.compile(r"^[^\S\n]*(?:\d+[.)]|[-*+•])[^\S\n]+(.+)$", re.MULTILINE)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
_SEARCH = re.compile(r"<search>([^<]*)")
_ANGLES = (
    "Identify the main entities in the question",
    "Find the relationship or event that connects the entities",
    "Verify the property or comparison asked about",
    "Check alternate titles and names for the entities",
    "Look up the dates or chronology relevant to the question",
    "Find an independent source for the key facts",
)


@dataclass(frozen=True)
class ExploreConfig:
    agents: int = 4
    max_turns: int = 3
    top_k: int = 5
    max_chars_per_hit: int = 1200
    plan_tokens: int = 512
    step_tokens: int = 256
    seed: int = 42
    worker_thinking: bool = False

    def __post_init__(self) -> None:
        budgets = (self.agents, self.max_turns, self.top_k, self.max_chars_per_hit, self.plan_tokens, self.step_tokens)
        if min(budgets) < 1:
            raise ValueError("agent, turn, hit, character, and token budgets must be positive")


def _load_json_payload(text: str) -> Any:
    candidates = [text]
    fenced = re.search(r"```\s*(?:json\b\s*)?(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced[1].strip())
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = text.find(opener), text.rfind(closer)
        if 0 <= start < end:
            candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except ValueError:
            continue
    return _BULLET.findall(text)


def parse_subtasks(text: str, question: str, agents: int) -> tuple[list[str], bool]:
    if agents < 1:
        raise ValueError("agents must be positive")
    text = strip_thinking(text)
    parsed = _load_json_payload(text)
    if isinstance(parsed, dict):
        parsed = parsed.get("subtasks")

    items: dict[str, str] = {}
    if isinstance(parsed, list):
        for value in parsed:
            if isinstance(value, str) and (item := " ".join(value.split())):
                items.setdefault(item.casefold(), item)
    if len(items) >= agents:
        return list(items.values())[:agents], True

    question = " ".join(question.split())
    angles = chain(
        (question,),
        (f"{angle}: {question}" for angle in _ANGLES),
        (f"Find additional evidence from source {index} for: {question}" for index in count(2)),
    )
    for item in angles:
        if item:
            items.setdefault(item.casefold(), item)
        if len(items) == agents:
            break
    return list(items.values()), False


def extract_search_query(text: str) -> str | None:
    # A stop sequence can cut off the response before a thinking block closes.
    visible = _THINK_BLOCK.sub("", text).rpartition("</think>")[-1]
    for match in _SEARCH.finditer(visible):
        if query := " ".join(match[1].split()):
            return query
    return None


class _Turn(TypedDict):
    turn: int
    query: str
    fallback: bool
    hit_doc_ids: list[str]
    hit_titles: list[str]
    formatted_hits: str


def _query_row(example: Mapping[str, Any] | MultiDocExample) -> dict[str, Any]:
    if isinstance(example, MultiDocExample):
        return _query_row({
            "example_id": example.example_id, "question": example.question, "answer": example.answer,
            "task": example.task, "level": example.level, "set": example.set_id,
            "instruction": example.instruction, "prompt_template": example.prompt_template,
        })
    example_id = example.get("example_id", example.get("id"))
    if type(example_id) not in (str, int) or not str(example_id).strip():
        raise ValueError("an example_id or id is required")
    row = {
        "example_id": str(example_id),
        "question": example.get("question"),
        "answer": example.get("answer"),
        "task": example.get("task", example.get("type", "generic")),
        "level": optional_int(example.get("level")),
        "instruction": example.get("instruction", ""),
        "prompt_template": example.get("prompt_template", ""),
        "metadata": example.get("metadata", {}),
    }
    for field in ("question", "task", "instruction", "prompt_template"):
        if not isinstance(row[field], str):
            raise ValueError(f"{example_id}: {field} must be a string")
    if not row["question"].strip() or "answer" not in example or not isinstance(row["metadata"], dict):
        raise ValueError(f"{example_id}: expected a nonempty question, an answer, and object metadata")
    if example.get("set") is not None:
        row["set"] = optional_int(example["set"])
    if not row["prompt_template"]:
        del row["prompt_template"]
    return row


class SearchExplorer:
    def __init__(
        self, worker_client: LLMClient, retriever: BM25Retriever, config: ExploreConfig, output_dir: Path, *,
        orchestrator_client: LLMClient | None = None, parallel_examples: int = 32,
        client_settings: dict[str, object] | None = None,
    ) -> None:
        if parallel_examples < 1:
            raise ValueError("parallel_examples must be positive")
        self.worker = worker_client
        self.orchestrator = worker_client if orchestrator_client is None else orchestrator_client
        self.retriever = retriever
        self.config = config
        self.output_dir = output_dir
        self.parallel_examples = parallel_examples
        self.settings = {
            "schema_version": 1, "exploration": asdict(config), "retriever": retriever.settings,
            "clients": client_settings or {},
        }

    async def run(
        self, examples: Sequence[Mapping[str, Any] | MultiDocExample], *,
        on_example: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        rows = [_query_row(example) for example in examples]
        if not rows or len({row["example_id"] for row in rows}) != len(rows):
            raise ValueError("expected a nonempty selection with unique example IDs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError(f"another explorer is using {self.output_dir}") from error
            check_settings(self.output_dir / "run_config.json", self.settings)
            plans = ExampleCheckpoint(self.output_dir / "01_subtask_plans.jsonl")
            traces = ExampleCheckpoint(self.output_dir / "02_worker_traces.jsonl")
            return await self._run_locked(rows, plans, traces, on_example)

    async def _run_locked(
        self, rows: list[dict[str, Any]], plans: ExampleCheckpoint, traces: ExampleCheckpoint,
        on_example: Callable[[], None] | None,
    ) -> dict[str, Any]:
        run_id = uuid4().hex
        pending = []
        for row in rows:
            example_id = row["example_id"]
            fingerprint = hashlib.sha256(json.dumps(
                row, ensure_ascii=False, sort_keys=True,
            ).encode("utf-8")).hexdigest()
            plan = plans.get(example_id, fingerprint)
            trace = traces.get(example_id, fingerprint)
            if trace is not None and plan is None:
                raise ValueError(f"incomplete exploration checkpoint chain for {example_id!r}")
            if trace is None:
                pending.append((row, fingerprint, plan))
            elif on_example is not None:
                on_example()

        queue = iter(pending)

        async def work() -> None:
            for row, fingerprint, plan in queue:
                example_id, question = row["example_id"], row["question"]
                rng = random.Random(f"{self.config.seed}:{example_id}:exploration")
                plan_seed = rng.randrange(2**31)
                if plan is None:
                    start = perf_counter()
                    subtasks, clean = await self._plan(question, plan_seed)
                    plan = plans.append(example_id, fingerprint, {
                        "subtasks": subtasks, "plan_parsed_cleanly": clean,
                        "timing": [run_id, start, perf_counter()],
                    })
                start = perf_counter()
                workers = await gather(
                    self._explore_worker(question, subtask, rng.randrange(2**31)) for subtask in plan["subtasks"]
                )
                traces.append(example_id, fingerprint, {
                    "workers": workers, "timing": [run_id, start, perf_counter()],
                })
                if on_example is not None:
                    on_example()

        await gather(work() for _ in range(min(len(pending), self.parallel_examples)))
        frozen = [_freeze(row, plans.rows[row["example_id"]], traces.rows[row["example_id"]]) for row in rows]
        atomic_write(self.output_dir / "frozen_examples.jsonl", "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in frozen
        ))
        return _write_summary(self.output_dir, frozen, plans, traces, run_id)

    async def _plan(self, question: str, seed: int) -> tuple[list[str], bool]:
        result = await self.orchestrator.complete([
            {"role": "system", "content": (
                f"Decompose the question into {self.config.agents} complementary Wikipedia search sub-tasks "
                "that workers can investigate independently in parallel. Give each worker a specific research "
                'goal with named entities when possible. Reply with only JSON in the form {"subtasks": [...]}.'
            )},
            {"role": "user", "content": question},
        ], max_tokens=self.config.plan_tokens, temperature=0.0, seed=seed)
        return parse_subtasks(result.choices[0].text, question, self.config.agents)

    async def _explore_worker(self, question: str, subtask: str, seed: int) -> list[_Turn]:
        messages: list[Message] = [
            {"role": "system", "content": (
                "Investigate your assigned sub-task using Wikipedia search. Emit one <search>query</search> "
                "with specific terms. Results arrive in an <information> block. Use the retrieved evidence "
                "to formulate follow-up queries. Emit <done/> when you have enough evidence."
            )},
            {"role": "user", "content": f"Question: {question}\nAssigned Sub-task: {subtask}"},
        ]
        config = self.config
        turns: list[_Turn] = []
        for turn in range(1, config.max_turns + 1):
            result = await self.worker.complete(
                messages, max_tokens=config.step_tokens, temperature=0.0, seed=seed, stop=["</search>"],
            )
            query = extract_search_query(result.choices[0].text)
            fallback = query is None
            if fallback and turn > 1:
                break
            query = subtask if query is None else query
            hits = self.retriever.search(query, top_k=config.top_k)
            formatted = format_hits(hits, config.max_chars_per_hit)
            messages = [
                *messages,
                {"role": "assistant", "content": f"<search>{query}</search>"},
                {"role": "user", "content": f"<information>\n{formatted}\n</information>"},
            ]
            turns.append({
                "turn": turn, "query": query, "fallback": fallback,
                "hit_doc_ids": [hit.doc_id for hit in hits], "hit_titles": [hit.title for hit in hits],
                "formatted_hits": formatted,
            })
            if fallback:
                break
        return turns


def _freeze(row: dict[str, Any], plan: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    documents = []
    worker_hit_titles = []
    subtasks = plan["subtasks"]
    workers: list[list[_Turn]] = trace["workers"]
    if len(subtasks) != len(workers):
        raise ValueError("subtask count must match worker trace count")
    for index, (subtask, turns) in enumerate(zip(subtasks, workers), 1):
        content = [f"Assigned Sub-task: {subtask}"]
        for turn in turns:
            number = turn["turn"]
            content.append(
                f"[Turn {number}] Search Query: {turn['query']}\n"
                f"[Turn {number}] Retrieved Wikipedia Passages:\n{turn['formatted_hits']}"
            )
        documents.append(DocumentItem(
            f"worker_{index}", f"Search Worker {index} Trace (Sub-task: {subtask})", "\n\n".join(content),
        ))
        worker_hit_titles.append(list(dict.fromkeys(title for turn in turns for title in turn["hit_titles"])))
    return {
        **row,
        "documents": [asdict(doc) for doc in documents],
        "metadata": {
            **row["metadata"],
            "subtasks": subtasks,
            "plan_parsed_cleanly": plan["plan_parsed_cleanly"],
            "search_calls": sum(map(len, workers)),
            "fallback_calls": sum(turn["fallback"] for turns in workers for turn in turns),
            "worker_hit_titles": worker_hit_titles,
            "trace_chars": sum(len(doc.content) for doc in documents),
        },
    }


def _elapsed(timings: Iterable[tuple[str, float, float]]) -> float:
    # Merge overlapping stage intervals so parallel examples count only once.
    elapsed, end, previous_run = 0.0, 0.0, None
    for run_id, start, stop in sorted(timings):
        elapsed += max(0.0, stop - (max(start, end) if run_id == previous_run else start))
        end = max(end, stop) if run_id == previous_run else stop
        previous_run = run_id
    return elapsed


def _normalized_titles(titles: object) -> set[str]:
    if not isinstance(titles, (list, tuple)):
        return set()
    return {title.strip().casefold() for title in titles if isinstance(title, str) and title.strip()}


def _metrics(
    rows: list[dict[str, Any]], plans: ExampleCheckpoint, traces: ExampleCheckpoint, run_id: str,
) -> dict[str, int | float | None]:
    timings = [
        checkpoint.rows[row["example_id"]]["timing"] for row in rows for checkpoint in (plans, traces)
    ]
    elapsed = _elapsed(timings)
    workers = sum(len(row["documents"]) for row in rows)
    metadata = [row["metadata"] for row in rows]
    count = len(metadata)
    calls = sum(item["search_calls"] for item in metadata)
    chars = sum(item["trace_chars"] for item in metadata)
    evaluated = any_hits = all_hits = split_eligible = split_hits = 0
    for item in metadata:
        gold = _normalized_titles(item.get("gold_titles"))
        if not gold:
            continue
        evaluated += 1
        by_worker = [gold & _normalized_titles(titles) for titles in item["worker_hit_titles"]]
        retrieved = set().union(*by_worker)
        any_hits += bool(retrieved)
        all_hits += retrieved == gold
        if len(retrieved) >= 2:
            split_eligible += 1
            split_hits += retrieved not in by_worker
    return {
        "examples": count,
        "wall_clock_seconds": elapsed,
        "newly_explored_wall_clock_seconds": _elapsed(timing for timing in timings if timing[0] == run_id),
        "seconds_per_example": elapsed / count,
        "plan_clean_parse_rate": sum(item["plan_parsed_cleanly"] for item in metadata) / count,
        "avg_search_calls_per_example": calls / count,
        "avg_search_calls_per_worker": calls / workers,
        "avg_trace_chars_per_worker": chars / workers,
        "avg_total_trace_chars_per_example": chars / count,
        "gold_evaluated_examples": evaluated,
        "any_gold_hit_rate": any_hits / evaluated if evaluated else None,
        "all_gold_hit_rate": all_hits / evaluated if evaluated else None,
        "multi_worker_gold_split_rate": split_hits / split_eligible if split_eligible else None,
    }


def _write_summary(
    output_dir: Path, rows: list[dict[str, Any]], plans: ExampleCheckpoint, traces: ExampleCheckpoint, run_id: str,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["task"]].append(row)
    overall = _metrics(rows, plans, traces, run_id)
    by_task = {task: _metrics(group, plans, traces, run_id) for task, group in sorted(groups.items())}
    summary = {"overall": overall, "by_task": by_task}
    atomic_write(output_dir / "exploration_summary.json", json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    columns = {
        "examples": "Examples",
        "wall_clock_seconds": "Wall-clock seconds",
        "newly_explored_wall_clock_seconds": "New exploration seconds",
        "seconds_per_example": "Seconds per example",
        "plan_clean_parse_rate": "Clean plans",
        "avg_search_calls_per_example": "Searches per example",
        "avg_search_calls_per_worker": "Searches per worker",
        "avg_trace_chars_per_worker": "Trace chars per worker",
        "avg_total_trace_chars_per_example": "Trace chars per example",
        "gold_evaluated_examples": "Gold-evaluated examples",
        "any_gold_hit_rate": "Any gold hit",
        "all_gold_hit_rate": "All gold hit",
        "multi_worker_gold_split_rate": "Multi-worker gold split",
    }
    lines = [
        "# Search Exploration", "",
        "| Slice | " + " | ".join(columns.values()) + " |",
        "| --- |" + " ---: |" * len(columns),
    ]
    for label, metrics in [("Overall", overall), *((f"Task · {task}", stats) for task, stats in by_task.items())]:
        cells = [label.replace("|", r"\|").replace("\n", " ")]
        for key in columns:
            value = metrics[key]
            if value is None:
                cells.append("—")
            elif key.endswith("_rate"):
                cells.append(f"{value:.1%}")
            else:
                cells.append(f"{value:.3f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    atomic_write(output_dir / "exploration_summary.md", "\n".join(lines) + "\n")
    return summary
