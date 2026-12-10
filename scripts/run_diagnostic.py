#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Callable, TypeVar
from urllib.parse import urlsplit

from handoff_rl.data.generic_jsonl import load_generic_jsonl
from handoff_rl.data.loong import load_loong
from handoff_rl.diagnostic.evaluator import Evaluator
from handoff_rl.diagnostic.runner import DiagnosticRunner, RunConfig
from handoff_rl.llm.client import VLLMClient
from handoff_rl.rl.cli import add_worker_disable_thinking_arg, worker_disables_thinking

T = TypeVar("T")


def _filters(values: list[str] | None, convert: Callable[[str], T]) -> set[T] | None:
    if values is None:
        return None
    return {convert(part.strip()) for value in values for part in value.split(",") if part.strip()}


def _base_url(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.query or parsed.fragment
    ):
        raise argparse.ArgumentTypeError("provide an HTTP(S) API URL without credentials, query, or fragment")
    return value.rstrip("/")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen-evidence Silent Handoff Distortion diagnostic.")
    parser.add_argument("--dataset", choices=("loong", "generic"), default="loong")
    parser.add_argument("--input", type=Path, required=True, help="Dataset JSONL path")
    parser.add_argument("--doc-path", type=Path, help="Loong document root containing financial, paper, and legal")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--types", nargs="+", help="Task types, separated by spaces or commas")
    parser.add_argument("--levels", nargs="+", help="Levels, separated by spaces or commas")
    parser.add_argument("--sets", nargs="+", help="Sets, separated by spaces or commas")
    parser.add_argument("--limit", type=int, help="Seeded sample size after filtering")
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--agents", "--k", type=int, default=4)
    parser.add_argument("--candidates", "--m", type=int, default=8)
    parser.add_argument("--rounds", "--p", type=int, default=3)
    parser.add_argument("--handoff-tokens", "--b", type=int, default=200)
    parser.add_argument("--answer-tokens", type=int, default=1024)
    parser.add_argument("--max-context-tokens", type=int, help="Optional cap on the model's context limit")
    parser.add_argument("--concurrency", type=int, default=64, help="Maximum concurrent API requests")
    parser.add_argument("--retries", type=int, default=2, help="Retries for transient API errors")
    parser.add_argument("--base-url", type=_base_url, default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY or EMPTY")
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strip-thinking", action="store_true", help="Remove Qwen-style thinking tags from generated text")
    parser.add_argument("--worker-thinking", action="store_true", help="Enable thinking for worker handoffs")
    add_worker_disable_thinking_arg(parser)
    parser.add_argument("--orchestrator-base-url", type=_base_url, help="Defaults to --base-url")
    parser.add_argument("--orchestrator-model", help="Defaults to --model")
    parser.add_argument("--orchestrator-api-key", help="Defaults to ORCHESTRATOR_API_KEY or the same-endpoint key")
    parser.add_argument("--orchestrator-disable-thinking", action=argparse.BooleanOptionalAction)

    parser.add_argument("--eval-mode", choices=("judge", "exact"), default="judge")
    parser.add_argument("--judge-base-url", type=_base_url, help="Defaults to --base-url")
    parser.add_argument("--judge-model", help="Defaults to --model")
    parser.add_argument("--judge-api-key", help="Defaults to JUDGE_API_KEY or the main key on the same endpoint")
    parser.add_argument("--judge-disable-thinking", action=argparse.BooleanOptionalAction)
    parser.add_argument("--judge-score-100", action="store_true", help="Also request a 0–100 judge rating")
    parser.add_argument("--judge-max-tokens", type=int, default=128)
    return parser


async def _run(args: argparse.Namespace) -> None:
    if args.concurrency < 1 or args.retries < 0:
        raise ValueError("concurrency must be positive and retries nonnegative")
    if args.eval_mode == "exact" and args.judge_score_100:
        raise ValueError("--judge-score-100 requires --eval-mode judge")
    if args.judge_max_tokens < 1:
        raise ValueError("--judge-max-tokens must be positive")
    config = RunConfig(
        agents=args.agents, candidates=args.candidates, rounds=args.rounds, handoff_tokens=args.handoff_tokens,
        answer_tokens=args.answer_tokens, max_context_tokens=args.max_context_tokens, seed=args.seed,
    )
    filters = {
        "types": _filters(args.types, str), "levels": _filters(args.levels, int),
        "sets": _filters(args.sets, int), "limit": args.limit, "seed": args.seed,
    }
    if args.dataset == "loong":
        if args.doc_path is None:
            raise ValueError("--doc-path is required for Loong")
        examples = load_loong(args.input, args.doc_path, **filters)
    else:
        examples = load_generic_jsonl(args.input, **filters)
    if not examples:
        raise ValueError("no examples match the selected dataset filters")

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    semaphore = asyncio.Semaphore(args.concurrency)
    generation_settings = dict(
        base_url=args.base_url, model=args.model,
        disable_thinking=worker_disables_thinking(args, default=args.disable_thinking),
        strip_thinking_tags=args.strip_thinking,
    )
    settings: dict[str, object] = {"generation": generation_settings}
    async with AsyncExitStack() as stack:
        client = VLLMClient(api_key=api_key, semaphore=semaphore, retries=args.retries, **generation_settings)
        stack.push_async_callback(client.close)
        orchestrator_url = args.orchestrator_base_url or args.base_url
        orchestrator_key = args.orchestrator_api_key or os.environ.get("ORCHESTRATOR_API_KEY") or (
            api_key if orchestrator_url == args.base_url else "EMPTY"
        )
        orchestrator_settings = dict(
            base_url=orchestrator_url, model=args.orchestrator_model or args.model,
            disable_thinking=(args.disable_thinking if args.orchestrator_disable_thinking is None
                              else args.orchestrator_disable_thinking),
            strip_thinking_tags=args.strip_thinking,
        )
        orchestrator = client
        if orchestrator_settings != generation_settings:
            settings["orchestrator"] = orchestrator_settings
        if orchestrator_settings != generation_settings or orchestrator_key != api_key:
            orchestrator = VLLMClient(
                api_key=orchestrator_key, semaphore=semaphore, retries=args.retries, **orchestrator_settings,
            )
            stack.push_async_callback(orchestrator.close)
        judge = None
        if args.eval_mode == "judge":
            judge_url = args.judge_base_url or args.base_url
            same_endpoint = judge_url == args.base_url
            judge_key = args.judge_api_key or os.environ.get("JUDGE_API_KEY") or (api_key if same_endpoint else "EMPTY")
            thinking = args.judge_disable_thinking
            if thinking is None:
                thinking = args.disable_thinking if same_endpoint else False
            judge_settings = dict(
                base_url=judge_url, model=args.judge_model or args.model, disable_thinking=thinking,
                strip_thinking_tags=args.strip_thinking,
            )
            settings["judge"] = judge_settings
            judge = client
            if judge_settings != generation_settings or judge_key != api_key:
                judge = VLLMClient(api_key=judge_key, semaphore=semaphore, retries=args.retries, **judge_settings)
                stack.push_async_callback(judge.close)

        evaluator = Evaluator(args.eval_mode, judge, score_100=args.judge_score_100, max_tokens=args.judge_max_tokens)
        runner = DiagnosticRunner(
            client, evaluator, config, args.output_dir, parallel_examples=args.concurrency, client_settings=settings,
            orchestrator=orchestrator, worker_thinking=args.worker_thinking,
        )
        try:
            from tqdm import tqdm
        except ImportError:
            await runner.run(examples)
        else:
            with tqdm(total=len(examples), unit="example", desc="Diagnostic") as progress:
                await runner.run(examples, on_example=progress.update)
    print(args.output_dir / "summary.md")


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Diagnostic error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Re-run with the same settings to resume.\n")


if __name__ == "__main__":
    main()
