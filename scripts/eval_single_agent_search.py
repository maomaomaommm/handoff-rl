#!/usr/bin/env python3
"""Evaluate a single-agent sequential multi-turn BM25 search baseline."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path

from handoff_rl.data.generic_jsonl import read_jsonl
from handoff_rl.data.splits import read_test_ids
from handoff_rl.llm.client import VLLMClient
from handoff_rl.rl.cli import add_judge_args, api_url, make_evaluator
from handoff_rl.search.cli import add_retriever_args, load_retriever
from handoff_rl.search.single_agent import SingleAgentSearchConfig, SingleAgentSearchEvaluator


def _parser() -> argparse.ArgumentParser:
    defaults = SingleAgentSearchConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True, help="Held-out query-only or generic JSONL")
    parser.add_argument("--test-ids", type=Path, help="Optional ID filter file")
    add_retriever_args(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", type=api_url, default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY or EMPTY")
    parser.add_argument("--disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--max-turns", type=int, default=defaults.max_turns)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--max-chars-per-hit", type=int, default=defaults.max_chars_per_hit)
    parser.add_argument("--step-tokens", type=int, default=defaults.step_tokens)
    parser.add_argument("--answer-tokens", type=int, default=defaults.answer_tokens)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    add_judge_args(parser)
    return parser


async def _run(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise ValueError("concurrency must be positive")
    config = SingleAgentSearchConfig(**{key: getattr(args, key) for key in SingleAgentSearchConfig.__dataclass_fields__})
    allowed = set(read_test_ids(args.test_ids)) if args.test_ids else None
    queries = [
        row for _, row in read_jsonl(args.queries)
        if allowed is None or str(row.get("example_id", row.get("id"))) in allowed
    ]
    retriever = load_retriever(args)
    semaphore = asyncio.Semaphore(args.concurrency)
    base_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    agent_settings = {"base_url": args.base_url, "model": args.model, "disable_thinking": args.disable_thinking}
    async with AsyncExitStack() as stack:
        agent = VLLMClient(api_key=base_key, semaphore=semaphore, **agent_settings)
        stack.push_async_callback(agent.close)
        scorer, _, settings = make_evaluator(args, stack, semaphore, base_key)
        settings["agent"] = agent_settings
        runner = SingleAgentSearchEvaluator(
            agent, retriever, scorer, config, args.output_dir,
            parallel_examples=args.concurrency, client_settings=settings,
        )
        summary = await runner.run(queries)
    print(json.dumps(summary["overall"], ensure_ascii=False))


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Single-agent search error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Rerun with the same output directory to resume.\n")


if __name__ == "__main__":
    main()
