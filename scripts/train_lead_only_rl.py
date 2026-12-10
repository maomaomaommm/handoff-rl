#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import AsyncExitStack

from handoff_rl.llm.client import VLLMClient
from handoff_rl.rl.cli import (
    add_common_args, add_training_args, api_url, load_examples, make_evaluator, worker_disables_thinking,
)
from handoff_rl.rl.lead_only import LeadOnlyConfig, LeadOnlyTrainer, LeadRolloutCollector


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the lead LoRA with GRPO and frozen greedy worker handoffs.")
    add_common_args(parser, training=True, lead_only=True)
    defaults = LeadOnlyConfig()
    add_training_args(parser, defaults)
    parser.add_argument("--worker-base-url", type=api_url, help="Defaults to --base-url")
    parser.add_argument("--worker-model", help="Defaults to --model")
    parser.add_argument("--worker-api-key", help="Defaults to WORKER_API_KEY or the same-endpoint key")
    parser.add_argument("--disable-thinking", "--orchestrator-disable-thinking",
                        action=argparse.BooleanOptionalAction, default=defaults.disable_thinking)
    parser.add_argument("--candidates", "--m", type=int, default=defaults.candidates)
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--normalize-std", action="store_true")
    parser.add_argument("--kl-beta", type=float, default=defaults.kl_beta)
    parser.add_argument("--clip-eps", type=float, default=defaults.clip_eps)
    parser.add_argument("--policy-epochs", type=int, default=defaults.policy_epochs)
    return parser


async def _run(args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        raise ValueError("concurrency must be positive")
    config = LeadOnlyConfig(**{key: getattr(args, key) for key in LeadOnlyConfig.__dataclass_fields__})
    train, test = load_examples(args, training=True) if int(os.environ.get("RANK", "0")) == 0 else ([], [])
    semaphore = asyncio.Semaphore(args.concurrency)
    base_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
    worker_url = args.worker_base_url or args.base_url
    worker_model = args.worker_model or args.model
    worker_key = args.worker_api_key or os.environ.get("WORKER_API_KEY") or (base_key if worker_url == args.base_url else "EMPTY")
    worker_disable_thinking = worker_disables_thinking(args)
    async with AsyncExitStack() as stack:
        lead = VLLMClient(base_url=args.base_url, model=args.model, api_key=base_key, semaphore=semaphore,
                          disable_thinking=config.disable_thinking)
        stack.push_async_callback(lead.close)
        worker = VLLMClient(base_url=worker_url, model=worker_model, api_key=worker_key, semaphore=semaphore,
                            disable_thinking=worker_disable_thinking)
        stack.push_async_callback(worker.close)
        scorer, _, settings = make_evaluator(args, stack, semaphore, base_key)
        settings.update(
            lead={"url": args.base_url, "model": args.model, "disable_thinking": config.disable_thinking},
            worker={"url": worker_url, "model": worker_model, "disable_thinking": worker_disable_thinking},
        )
        collector = LeadRolloutCollector(
            worker, lead, scorer, config, worker_model=worker_model, output_dir=args.output_dir,
            parallel_examples=args.concurrency, client_settings=settings,
        )
        trainer = LeadOnlyTrainer(config, model=args.model, output_dir=args.output_dir, client=lead, collector=collector)
        await trainer.run(train, test, resume_from=args.resume_from)


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Lead-only training error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Use --resume-from after a checkpoint has been saved.\n")


if __name__ == "__main__":
    main()
