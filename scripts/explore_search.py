#!/usr/bin/env python3
"""Run local BM25 search exploration and freeze the worker evidence."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path

from handoff_rl.data.generic_jsonl import read_jsonl
from handoff_rl.llm.client import VLLMClient
from handoff_rl.rl.cli import api_url
from handoff_rl.search import BM25Retriever, ExploreConfig, SearchExplorer, load_corpus_jsonl
from handoff_rl.search.bm25 import INDEX_METADATA


def _parser() -> argparse.ArgumentParser:
    defaults = ExploreConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True, help="Query-only or generic JSONL")
    parser.add_argument("--index-dir", type=Path, help="Load an index here or save one built from --corpus")
    parser.add_argument("--corpus", type=Path, help="Corpus JSONL for building or verifying an index")
    parser.add_argument("--backend", choices=("auto", "bm25s", "python"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", type=api_url, default="http://localhost:8000/v1")
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--api-key", help="Defaults to OPENAI_API_KEY or EMPTY")
    parser.add_argument("--worker-thinking", action="store_true")
    parser.add_argument("--orchestrator-base-url", type=api_url, help="Defaults to --base-url")
    parser.add_argument("--orchestrator-model", help="Defaults to --model")
    parser.add_argument("--orchestrator-api-key", help="Defaults to ORCHESTRATOR_API_KEY or the same-endpoint key")
    parser.add_argument("--orchestrator-disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--agents", type=int, default=defaults.agents)
    parser.add_argument("--max-turns", type=int, default=defaults.max_turns)
    parser.add_argument("--top-k", type=int, default=defaults.top_k)
    parser.add_argument("--max-chars-per-hit", type=int, default=defaults.max_chars_per_hit)
    parser.add_argument("--plan-tokens", type=int, default=defaults.plan_tokens)
    parser.add_argument("--step-tokens", type=int, default=defaults.step_tokens)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    return parser


def _retriever(args: argparse.Namespace) -> BM25Retriever:
    if args.index_dir and (args.index_dir / INDEX_METADATA).is_file():
        return BM25Retriever.load(args.index_dir, args.corpus)
    if not args.corpus:
        raise ValueError("provide a saved --index-dir or a --corpus to build an index")
    retriever = BM25Retriever(load_corpus_jsonl(args.corpus), backend=args.backend)
    if args.index_dir:
        retriever.save(args.index_dir)
    return retriever


async def _run(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise ValueError("concurrency must be positive")
    config = ExploreConfig(**{key: getattr(args, key) for key in ExploreConfig.__dataclass_fields__})
    # Reading the rows directly preserves gold titles and accepts queries without documents.
    queries = [row for _, row in read_jsonl(args.queries)]
    retriever = _retriever(args)
    semaphore = asyncio.Semaphore(args.concurrency)
    worker_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    worker_settings = {"base_url": args.base_url, "model": args.model, "disable_thinking": not args.worker_thinking}
    orchestrator_url = args.orchestrator_base_url or args.base_url
    orchestrator_settings = {
        "base_url": orchestrator_url, "model": args.orchestrator_model or args.model,
        "disable_thinking": args.orchestrator_disable_thinking,
    }
    orchestrator_key = args.orchestrator_api_key or os.environ.get("ORCHESTRATOR_API_KEY") or (
        worker_key if orchestrator_url == args.base_url else "EMPTY"
    )
    async with AsyncExitStack() as stack:
        worker = VLLMClient(api_key=worker_key, semaphore=semaphore, **worker_settings)
        stack.push_async_callback(worker.close)
        orchestrator = worker
        if orchestrator_settings != worker_settings or orchestrator_key != worker_key:
            orchestrator = VLLMClient(api_key=orchestrator_key, semaphore=semaphore, **orchestrator_settings)
            stack.push_async_callback(orchestrator.close)
        explorer = SearchExplorer(
            worker, retriever, config, args.output_dir, orchestrator_client=orchestrator,
            parallel_examples=args.concurrency,
            client_settings={"worker": worker_settings, "orchestrator": orchestrator_settings},
        )
        summary = await explorer.run(queries)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Summary saved to {args.output_dir / 'exploration_summary.json'}")


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Exploration error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Rerun with the same output directory to resume.\n")


if __name__ == "__main__":
    main()
