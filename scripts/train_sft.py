#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import AsyncExitStack

from handoff_rl.llm.client import VLLMClient
from handoff_rl.rl.cli import (
    add_common_args, add_training_args, api_url, load_examples, make_clients, worker_disables_thinking,
)
from handoff_rl.rl.eval_pass1 import Pass1Evaluator
from handoff_rl.sft.trainer import SFTConfig, SFTTrainer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Distill greedy handoffs from a frozen teacher into a worker LoRA.")
    add_common_args(parser, training=True)
    add_training_args(parser, SFTConfig())
    parser.add_argument("--teacher-base-url", type=api_url, help="Defaults to the orchestrator, judge, or worker endpoint")
    parser.add_argument("--teacher-model", help="Defaults to the model on the teacher's fallback endpoint")
    parser.add_argument("--teacher-api-key", help="Defaults to TEACHER_API_KEY or the same-endpoint key")
    parser.add_argument("--teacher-disable-thinking", action=argparse.BooleanOptionalAction, default=True)
    return parser


def _teacher_endpoint(args: argparse.Namespace) -> tuple[str, str, str]:
    # Prefer an explicitly configured model or endpoint over the worker defaults.
    endpoints = [
        (args.orchestrator_base_url, args.orchestrator_model,
         args.orchestrator_api_key or os.environ.get("ORCHESTRATOR_API_KEY")),
        (args.judge_base_url, args.judge_model, args.judge_api_key or os.environ.get("JUDGE_API_KEY")),
    ]
    endpoints = [(url or args.base_url, model or args.model, key) for url, model, key in endpoints if url or model]
    base_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    endpoints.append((args.base_url, args.model, base_key))
    url = args.teacher_base_url or endpoints[0][0]
    _, model, key = next((endpoint for endpoint in endpoints if endpoint[0] == url), (url, args.model, None))
    key = args.teacher_api_key or os.environ.get("TEACHER_API_KEY") or key
    return url, args.teacher_model or model, key or (base_key if url == args.base_url else "EMPTY")


async def _run(args: argparse.Namespace) -> None:
    config = SFTConfig(**{key: getattr(args, key) for key in SFTConfig.__dataclass_fields__})
    train, test = load_examples(args, training=True) if int(os.environ.get("RANK", "0")) == 0 else ([], [])
    async with AsyncExitStack() as stack:
        worker, orchestrator, scorer, _, base, settings = make_clients(args, stack)
        teacher_url, teacher_model, teacher_key = _teacher_endpoint(args)
        teacher = VLLMClient(
            base_url=teacher_url, model=teacher_model, api_key=teacher_key,
            semaphore=asyncio.Semaphore(args.concurrency), disable_thinking=args.teacher_disable_thinking,
        )
        stack.push_async_callback(teacher.close)
        settings["teacher"] = {"url": teacher_url, "model": teacher_model,
                               "disable_thinking": args.teacher_disable_thinking}
        evaluator = Pass1Evaluator(worker, orchestrator, scorer, config.pass1, orchestrator_model=base)
        trainer = SFTTrainer(
            config, model=args.model, output_dir=args.output_dir, client=worker,
            teacher=teacher, teacher_model=teacher_model, evaluator=evaluator, client_settings=settings,
            worker_disable_thinking=worker_disables_thinking(args), parallel_examples=args.concurrency,
        )
        await trainer.run(train, test, resume_from=args.resume_from)


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"SFT error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Use --resume-from after a checkpoint has been saved.\n")


if __name__ == "__main__":
    main()
