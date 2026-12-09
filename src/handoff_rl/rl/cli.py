from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import urlsplit

from ..data.generic_jsonl import load_generic_jsonl, select_rows
from ..data.loong import load_loong
from ..data.splits import read_test_ids, row_id, select_test_ids, split_ids
from ..data.types import MultiDocExample
from ..diagnostic.evaluator import Evaluator
from ..llm.client import VLLMClient
from .config import Pass1Config

T = TypeVar("T")


def _filters(values: list[str] | None, convert: Callable[[str], T]) -> set[T] | None:
    if values is None:
        return None
    return {convert(part.strip()) for value in values for part in value.split(",") if part.strip()}


def api_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.query or parsed.fragment
    ):
        raise argparse.ArgumentTypeError("provide an HTTP(S) API URL without credentials, query, or fragment")
    return value.rstrip("/")


def add_common_args(parser: argparse.ArgumentParser, *, training: bool) -> None:
    defaults = Pass1Config()
    parser.add_argument("--dataset", choices=("loong", "generic"), default="loong")
    parser.add_argument("--input", type=Path, required=True, help="Dataset JSONL")
    parser.add_argument("--doc-path", type=Path, help="Loong document root")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--types", nargs="+")
    parser.add_argument("--levels", nargs="+")
    parser.add_argument("--sets", nargs="+")
    split = parser.add_mutually_exclusive_group(required=training)
    split.add_argument("--test-ids", "--test-ids-file", type=Path, help="Held-out IDs as a text or JSONL file")
    split.add_argument("--test-limit", type=int, help="Number of held-out examples sampled with --seed")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--agents", "--k", type=int, default=defaults.agents)
    parser.add_argument("--handoff-tokens", "--b", type=int, default=defaults.handoff_tokens)
    parser.add_argument("--answer-tokens", type=int, default=defaults.answer_tokens)
    parser.add_argument("--worker-thinking", action="store_true",
                        help="Enable private <think> reasoning for workers; strip <think> before orchestrator synthesis")
    parser.add_argument("--base-url", type=api_url, default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B", help="Base worker model served by vLLM")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY or EMPTY")
    parser.add_argument("--orchestrator-base-url", type=api_url, help="Defaults to --base-url")
    parser.add_argument("--orchestrator-model", help="Defaults to --model")
    parser.add_argument("--orchestrator-api-key", help="Defaults to ORCHESTRATOR_API_KEY or the same-endpoint key")
    parser.add_argument("--orchestrator-disable-thinking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--eval-mode", choices=("judge", "exact"), default="judge")
    parser.add_argument("--judge-base-url", type=api_url, help="Defaults to --base-url")
    parser.add_argument("--judge-model", help="Defaults to --model")
    parser.add_argument("--judge-api-key", help="Defaults to JUDGE_API_KEY or the same-endpoint key")
    parser.add_argument("--judge-max-tokens", type=int, default=128)
    parser.add_argument("--judge-disable-thinking", action=argparse.BooleanOptionalAction, default=True)


def load_examples(
    args: argparse.Namespace, *, training: bool,
) -> tuple[list[MultiDocExample], list[MultiDocExample]]:
    filters = dict(types=_filters(args.types, str), levels=_filters(args.levels, int), sets=_filters(args.sets, int))
    if args.dataset == "loong" and args.doc_path is None:
        raise ValueError("--doc-path is required for Loong")
    rows = select_rows(args.input, **filters, limit=None, seed=args.seed)
    ids = [
        row_id({"id": row.get("id")} if args.dataset == "loong" else row, args.input, number)
        for number, row in rows
    ]
    test_selection = dict(test_ids=read_test_ids(args.test_ids) if args.test_ids else None,
                          test_limit=args.test_limit, seed=args.seed)
    if training:
        train_ids, test_ids = split_ids(ids, train_limit=args.train_limit, **test_selection)
    else:
        train_ids, test_ids = [], select_test_ids(ids, **test_selection)
    selected = set(train_ids) | set(test_ids)
    if args.dataset == "loong":
        examples = load_loong(args.input, args.doc_path, **filters, seed=args.seed, example_ids=selected)
    else:
        examples = load_generic_jsonl(args.input, **filters, seed=args.seed, example_ids=selected)
    by_id = {example.example_id: example for example in examples}
    return [by_id[key] for key in train_ids], [by_id[key] for key in test_ids]


def make_clients(
    args: argparse.Namespace, stack: AsyncExitStack, *, utility_judge: bool = False,
) -> tuple[VLLMClient, VLLMClient, Evaluator, VLLMClient | None, str, dict[str, object]]:
    if args.concurrency < 1:
        raise ValueError("concurrency must be positive")
    semaphore = asyncio.Semaphore(args.concurrency)
    base_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"

    def create(url: str, model: str, key: str, *, disable_thinking: bool) -> VLLMClient:
        client = VLLMClient(base_url=url, model=model, api_key=key, semaphore=semaphore,
                            disable_thinking=disable_thinking)
        stack.push_async_callback(client.close)
        return client

    worker_thinking = args.worker_thinking
    worker = create(args.base_url, args.model, base_key, disable_thinking=not worker_thinking)
    orchestrator_url = args.orchestrator_base_url or args.base_url
    orchestrator_model = args.orchestrator_model or args.model
    separate_orchestrator = orchestrator_url != args.base_url or orchestrator_model != args.model
    orchestrator_key = args.orchestrator_api_key or os.environ.get("ORCHESTRATOR_API_KEY")
    disable_thinking = args.orchestrator_disable_thinking
    if disable_thinking is None:
        disable_thinking = True
    orchestrator = worker
    if (
        separate_orchestrator or disable_thinking != (not worker_thinking)
        or (orchestrator_key and orchestrator_key != base_key)
    ):
        key = orchestrator_key or (base_key if orchestrator_url == args.base_url else "EMPTY")
        orchestrator = create(orchestrator_url, orchestrator_model, key, disable_thinking=disable_thinking)
    settings: dict[str, object] = {
        "worker": {"url": args.base_url, "model": args.model, "disable_thinking": not worker_thinking},
        "orchestrator": {"url": orchestrator_url, "model": orchestrator_model, "disable_thinking": disable_thinking},
    }
    judge = None
    if args.eval_mode == "judge" or utility_judge:
        judge_url = args.judge_base_url or args.base_url
        judge_model = args.judge_model or args.model
        judge_key = args.judge_api_key or os.environ.get("JUDGE_API_KEY")
        judge_key = judge_key or (base_key if judge_url == args.base_url else "EMPTY")
        judge = create(judge_url, judge_model, judge_key, disable_thinking=args.judge_disable_thinking)
        settings["judge"] = {"url": judge_url, "model": judge_model, "disable_thinking": args.judge_disable_thinking}
    evaluator = Evaluator(args.eval_mode, judge, max_tokens=args.judge_max_tokens)
    return worker, orchestrator, evaluator, judge, orchestrator_model, settings
