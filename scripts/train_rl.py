#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import os
from contextlib import AsyncExitStack
from pathlib import Path

from handoff_rl.rl.config import ALGORITHMS, PAIRING_MODES, RLConfig
from handoff_rl.rl.eval_pass1 import Pass1Evaluator
from handoff_rl.rl.rollout import RolloutCollector
from handoff_rl.rl.trainer import GRPOTrainer

from handoff_rl.rl.cli import add_common_args, load_examples, make_clients


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a worker LoRA with a frozen base orchestrator.")
    add_common_args(parser, training=True)
    defaults = RLConfig()
    parser.add_argument("--algo", choices=ALGORITHMS, default=defaults.algo)
    parser.add_argument("--candidates", "--m", type=int, default=defaults.candidates)
    parser.add_argument("--rounds", "--p", type=int, default=defaults.rounds)
    parser.add_argument("--pairing-mode", choices=PAIRING_MODES, default=defaults.pairing_mode,
                        help="Common-teammate counterfactual (default) or Latin-square pairing")
    parser.add_argument("--temperature", type=float, default=defaults.temperature)
    parser.add_argument("--normalize-std", action="store_true")
    parser.add_argument("--length-overflow-penalty", type=float, default=defaults.length_overflow_penalty)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--kl-beta", type=float, default=defaults.kl_beta)
    parser.add_argument("--clip-eps", type=float, default=defaults.clip_eps)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size, help="Global examples per rollout batch")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=defaults.gradient_accumulation_steps,
                        help="Rollout batches per policy update")
    parser.add_argument("--policy-epochs", type=int, default=defaults.policy_epochs,
                        help="Optimizer updates per collection, using fixed old-policy logprobs")
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--max-train-prompt-tokens", type=int, default=defaults.max_train_prompt_tokens)
    parser.add_argument("--eval-every", type=int, default=defaults.eval_every)
    parser.add_argument("--lora-rank", type=int, default=defaults.lora_rank)
    parser.add_argument("--lora-alpha", type=int, default=defaults.lora_alpha)
    parser.add_argument("--train-limit", type=int, help="Seeded training subset size after excluding test IDs")
    parser.add_argument("--resume-from", type=Path, help="Run directory, adapter step directory, or trainer_state.pt")
    return parser


async def _run(args: argparse.Namespace) -> None:
    config = RLConfig(**{key: getattr(args, key) for key in RLConfig.__dataclass_fields__})
    train, test = load_examples(args, training=True) if int(os.environ.get("RANK", "0")) == 0 else ([], [])
    async with AsyncExitStack() as stack:
        worker, orchestrator, scorer, judge, base, settings = make_clients(
            args, stack, utility_judge=config.algo == "judge_gated_grpo",
        )
        collector = RolloutCollector(worker, scorer, config, base_model=base, utility_judge=judge, orchestrator=orchestrator)
        evaluator = Pass1Evaluator(worker, orchestrator, scorer, config.pass1, orchestrator_model=base)
        trainer = GRPOTrainer(config, model=args.model, output_dir=args.output_dir, client=worker,
                              collector=collector, evaluator=evaluator, client_settings=settings)
        await trainer.run(train, test, resume_from=args.resume_from)


def main() -> None:
    parser = _parser()
    try:
        asyncio.run(_run(parser.parse_args()))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"Training error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted. Use --resume-from after a checkpoint has been saved.\n")


if __name__ == "__main__":
    main()
