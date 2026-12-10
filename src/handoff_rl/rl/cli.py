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
from .config import Pass1Config, RLConfig, TrainingConfig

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


def worker_disables_thinking(args: argparse.Namespace, *, default: bool = True) -> bool:
    if args.worker_thinking:
        return False
    override = args.worker_disable_thinking
    return default if override is None else override


def add_worker_disable_thinking_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--worker-disable-thinking", action=argparse.BooleanOptionalAction, default=None,
                        help="Send enable_thinking=False to vLLM; defaults to enabled unless --worker-thinking")


def add_common_args(parser: argparse.ArgumentParser, *, training: bool, lead_only: bool = False) -> None:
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
    add_worker_disable_thinking_arg(parser)
    parser.add_argument("--base-url", type=api_url, default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B",
                        help=f"Base {'lead' if lead_only else 'worker'} model served by vLLM")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY or EMPTY")
    if not lead_only:
        parser.add_argument("--orchestrator-base-url", type=api_url, help="Defaults to --base-url")
        parser.add_argument("--orchestrator-model", help="Defaults to --model")
        parser.add_argument("--orchestrator-api-key", help="Defaults to ORCHESTRATOR_API_KEY or the same-endpoint key")
        parser.add_argument("--orchestrator-disable-thinking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--concurrency", type=int, default=64)
    add_judge_args(parser)


def add_judge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--eval-mode", choices=("judge", "exact"), default="judge")
    parser.add_argument("--judge-base-url", type=api_url, help="Defaults to --base-url")
    parser.add_argument("--judge-model", help="Defaults to --model")
    parser.add_argument("--judge-api-key", help="Defaults to JUDGE_API_KEY or the same-endpoint key")
    parser.add_argument("--judge-max-tokens", type=int, default=128)
    parser.add_argument("--judge-disable-thinking", action=argparse.BooleanOptionalAction, default=True)


def add_training_args(parser: argparse.ArgumentParser, defaults: RLConfig | TrainingConfig) -> None:
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Global examples per batch")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=defaults.gradient_accumulation_steps,
                        help="Batches per policy update")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--max-train-prompt-tokens", type=int, default=defaults.max_train_prompt_tokens)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--lora-rank", type=int, default=defaults.lora_rank)
    parser.add_argument("--lora-alpha", type=int, default=defaults.lora_alpha)
    parser.add_argument("--train-limit", type=int, help="Seeded training subset size after excluding test IDs")
    parser.add_argument("--resume-from", type=Path, help="Run directory, adapter step directory, or trainer_state.pt")


def make_evaluator(
    args: argparse.Namespace, stack: AsyncExitStack, semaphore: asyncio.Semaphore, base_key: str,
    *, utility_judge: bool = False,
) -> tuple[Evaluator, VLLMClient | None, dict[str, object]]:
    judge = None
    settings: dict[str, object] = {}
    if args.eval_mode == "judge" or utility_judge:
        url = args.judge_base_url or args.base_url
        model = args.judge_model or args.model
        key = args.judge_api_key or os.environ.get("JUDGE_API_KEY") or (base_key if url == args.base_url else "EMPTY")
        judge = VLLMClient(base_url=url, model=model, api_key=key, semaphore=semaphore,
                           disable_thinking=args.judge_disable_thinking)
        stack.push_async_callback(judge.close)
        settings["judge"] = {"url": url, "model": model, "disable_thinking": args.judge_disable_thinking}
    return Evaluator(args.eval_mode, judge, max_tokens=args.judge_max_tokens), judge, settings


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

    worker_disable_thinking = worker_disables_thinking(args)
    worker = create(args.base_url, args.model, base_key, disable_thinking=worker_disable_thinking)
    orchestrator_url = args.orchestrator_base_url or args.base_url
    orchestrator_model = args.orchestrator_model or args.model
    separate_orchestrator = orchestrator_url != args.base_url or orchestrator_model != args.model
    orchestrator_key = args.orchestrator_api_key or os.environ.get("ORCHESTRATOR_API_KEY")
    disable_thinking = args.orchestrator_disable_thinking
    if disable_thinking is None:
        disable_thinking = True
    orchestrator = worker
    if (
        separate_orchestrator or disable_thinking != worker_disable_thinking
        or (orchestrator_key and orchestrator_key != base_key)
    ):
        key = orchestrator_key or (base_key if orchestrator_url == args.base_url else "EMPTY")
        orchestrator = create(orchestrator_url, orchestrator_model, key, disable_thinking=disable_thinking)
    settings: dict[str, object] = {
        "worker": {"url": args.base_url, "model": args.model, "disable_thinking": worker_disable_thinking},
        "orchestrator": {"url": orchestrator_url, "model": orchestrator_model, "disable_thinking": disable_thinking},
    }
    evaluator, judge, judge_settings = make_evaluator(args, stack, semaphore, base_key, utility_judge=utility_judge)
    settings.update(judge_settings)
    return worker, orchestrator, evaluator, judge, orchestrator_model, settings
