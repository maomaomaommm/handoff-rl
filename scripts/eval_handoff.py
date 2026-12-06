#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from contextlib import AsyncExitStack
from pathlib import Path

from handoff_rl.rl.config import Pass1Config
from handoff_rl.rl.eval_pass1 import Pass1Evaluator
from handoff_rl.rl.rollout import WorkerAdapter

from handoff_rl.rl.cli import add_common_args, api_url, load_examples, make_clients


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one greedy handoff per worker on held-out examples.")
    add_common_args(parser, training=False)
    parser.add_argument("--adapter-path", type=Path, help="PEFT adapter directory; omit for the base worker")
    parser.add_argument("--orchestrator-base-url", type=api_url)
    parser.add_argument("--orchestrator-model")
    parser.add_argument("--orchestrator-api-key", help="Defaults to ORCHESTRATOR_API_KEY or the same-endpoint key")
    parser.add_argument("--orchestrator-disable-thinking", action=argparse.BooleanOptionalAction)
    return parser


def _adapter_id(path: Path) -> str:
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        weights = path / "adapter_model.bin"
    digest = hashlib.sha256()
    for file in (path / "adapter_config.json", weights):
        with file.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


async def _run(args: argparse.Namespace) -> None:
    _, test = load_examples(args, training=False)
    config = Pass1Config(args.agents, args.handoff_tokens, args.answer_tokens, args.seed, args.worker_thinking)
    async with AsyncExitStack() as stack:
        worker, orchestrator, scorer, _, orchestrator_model, settings = make_clients(args, stack)
        adapter = WorkerAdapter(worker, args.model)
        stack.push_async_callback(adapter.close)
        policy_id = "base"
        if args.adapter_path:
            policy_id = _adapter_id(args.adapter_path)
            await adapter.swap(args.adapter_path)
        evaluator = Pass1Evaluator(worker, orchestrator, scorer, config, orchestrator_model=orchestrator_model)
        result = await evaluator.run(
            test, worker_model=adapter.model, output_dir=args.output_dir, policy_id=policy_id, client_settings=settings,
        )
    print(json.dumps({"examples": result.examples, "correct": result.correct, "pass_at_1": result.accuracy}))


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Evaluation error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Re-run with the same settings and output directory to resume.\n")


if __name__ == "__main__":
    main()
