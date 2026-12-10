from __future__ import annotations

import asyncio
import json
import random
from dataclasses import asdict, dataclass
from functools import cached_property
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from ..checkpoint import ExampleCheckpoint, atomic_write, check_settings, example_fingerprint, gather, output_lock
from ..data.types import MultiDocExample
from ..diagnostic.evaluator import Evaluator
from ..diagnostic.prompts import orchestrator_messages
from ..llm.client import Completion, LLMClient, LoRAClient, Message, strip_thinking
from .attribution import group_advantages, has_signal
from .config import RLConfig, TrainingConfig
from .eval_pass1 import Pass1Result
from .greedy_handoffs import GreedyHandoffCache
from .loss import EncodedHandoff, HandoffTokenizer
from .rollout import HandoffSample, Rollout
from .trainer import LoRATrainer, _update_policy, encode_grpo_rollouts

if TYPE_CHECKING:
    import torch
    from peft import PeftModel
    from torch.nn import Module
    from torch.optim import Optimizer


@dataclass(frozen=True)
class LeadOnlyConfig(TrainingConfig):
    candidates: int = RLConfig.candidates
    temperature: float = RLConfig.temperature
    normalize_std: bool = RLConfig.normalize_std
    kl_beta: float = RLConfig.kl_beta
    clip_eps: float = RLConfig.clip_eps
    policy_epochs: int = RLConfig.policy_epochs
    disable_thinking: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.candidates < 2 or self.policy_epochs < 1:
            raise ValueError("lead GRPO requires at least two candidates and a positive policy epoch count")
        if not isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not isfinite(self.kl_beta) or self.kl_beta < 0 or not 0 < self.clip_eps < 1:
            raise ValueError("kl_beta must be finite and nonnegative, and clip_eps between zero and one")


class LeadRolloutCollector:
    def __init__(
        self, worker: LLMClient, lead: LLMClient, evaluator: Evaluator, config: LeadOnlyConfig, *,
        worker_model: str, output_dir: Path, parallel_examples: int = 16,
        client_settings: dict[str, object] | None = None,
    ) -> None:
        if parallel_examples < 1:
            raise ValueError("parallel_examples must be positive")
        self.worker = worker
        self.lead = lead
        self.evaluator = evaluator
        self.config = config
        self.worker_model = worker_model
        self.output_dir = output_dir.resolve()
        self.parallel_examples = parallel_examples
        self.client_settings = client_settings or {}

    @cached_property
    def handoffs(self) -> GreedyHandoffCache:
        return GreedyHandoffCache(
            self.output_dir / "frozen_worker_handoffs.jsonl", self.worker, self.worker_model, self.config.pass1,
        )

    @property
    def scoring_settings(self) -> dict[str, object]:
        return {"mode": self.evaluator.mode, "max_tokens": self.evaluator.max_tokens,
                "score_100": self.evaluator.score_100}

    async def collect(
        self, examples: Sequence[MultiDocExample], *, step: int, lead_model: str, output_dir: Path, policy_id: str,
    ) -> list[Rollout]:
        with output_lock(output_dir):
            groups = await self._generate_and_score(examples, lead_model, output_dir, policy_id, step=step)
        rollouts = []
        for example, (prompt, answers, rewards) in zip(examples, groups):
            advantages = group_advantages(rewards, normalize_std=self.config.normalize_std)
            signal = has_signal(advantages)
            samples = [
                HandoffSample(prompt, answer.text, advantage, {
                    "example_id": example.example_id, "worker_index": 0, "candidate_index": index,
                    "finish_reason": answer.finish_reason, "completion_tokens": answer.tokens,
                })
                for index, (answer, advantage) in enumerate(zip(answers, advantages))
            ] if signal else []
            rollouts.append(Rollout(example.example_id, samples, rewards, int(signal)))
        return rollouts

    async def evaluate(
        self, examples: Sequence[MultiDocExample], *, lead_model: str, output_dir: Path, policy_id: str,
    ) -> Pass1Result:
        with output_lock(output_dir):
            groups = await self._generate_and_score(examples, lead_model, output_dir, policy_id)
            result = Pass1Result(len(groups), sum(rewards[0] for _, _, rewards in groups))
            atomic_write(output_dir / "summary.json", json.dumps({
                **asdict(result), "pass_at_1": result.accuracy,
            }, indent=2) + "\n")
            return result

    async def _generate_and_score(
        self, examples: Sequence[MultiDocExample], lead_model: str, path: Path, policy_id: str,
        *, step: int | None = None,
    ) -> list[tuple[list[Message], list[Completion], list[int]]]:
        ids = sorted(example.example_id for example in examples)
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("lead generation requires a nonempty set of unique example IDs")
        check_settings(path / "settings.json", {
            "policy": policy_id, "step": step, "example_ids": ids, "worker_model": self.worker_model,
            "config": {key: value for key, value in asdict(self.config).items() if key != "steps"},
            "clients": self.client_settings, "scoring": self.scoring_settings,
        })
        candidates = self.config.candidates if step is not None else 1
        temperature = self.config.temperature if step is not None else 0.0
        answers = ExampleCheckpoint(path / "answers.jsonl")
        scores = ExampleCheckpoint(path / "scores.jsonl")
        capacity = asyncio.Semaphore(self.parallel_examples)

        async def run(example: MultiDocExample) -> tuple[list[Message], list[Completion], list[int]]:
            async with capacity:
                key = example.example_id
                fingerprint = example_fingerprint(example)
                reports = await self.handoffs.get_or_generate(example)
                prompt = orchestrator_messages(example, [report.text for report in reports])
                answer_row = answers.get(key, fingerprint)
                if answer_row is None:
                    seed = random.Random(f"{self.config.seed}:lead:{step}:{key}").randrange(2**31)
                    result = await self.lead.complete(
                        prompt, model=lead_model, max_tokens=self.config.answer_tokens,
                        n=candidates, temperature=temperature, seed=seed,
                    )
                    answer_row = answers.append(key, fingerprint, {"answers": [asdict(choice) for choice in result.choices]})
                completions = [Completion(**choice) for choice in answer_row["answers"]]
                score_row = scores.get(key, fingerprint)
                if score_row is None:
                    results = await gather(self.evaluator.score(example, strip_thinking(choice.text)) for choice in completions)
                    score_row = scores.append(key, fingerprint, {"rewards": [score.correct for score in results]})
                return prompt, completions, score_row["rewards"]

        return await gather(run(example) for example in examples)


class LeadOnlyTrainer(LoRATrainer):
    config: LeadOnlyConfig

    def __init__(
        self, config: LeadOnlyConfig, *, model: str, output_dir: Path, client: LoRAClient,
        collector: LeadRolloutCollector,
    ) -> None:
        if collector.config != config or collector.output_dir != output_dir.resolve():
            raise ValueError("lead collection and training must share the config and output directory")
        super().__init__(config, model=model, output_dir=output_dir, client=client,
                         client_settings=collector.client_settings)
        self.collector = collector

    async def _collect_training(
        self, examples: Sequence[MultiDocExample], tokenizer: HandoffTokenizer, step: int, policy_id: str,
    ) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
        rollouts = await self.collector.collect(
            examples, step=step, lead_model=self.adapter.model,
            output_dir=self.output_dir / "rollouts" / f"step_{step:04d}", policy_id=policy_id,
        )
        encoded, metrics = encode_grpo_rollouts(
            rollouts, tokenizer, max_prompt_tokens=self.config.max_train_prompt_tokens,
            token_budget=self.config.answer_tokens, enable_thinking=False if self.config.disable_thinking else None,
        )
        metrics["skipped_long_lead_prompts"] = metrics.pop("skipped_long_worker_prompts")
        return encoded, metrics

    def _optimize(
        self, model: PeftModel, policy: Module, distributed_policy: Module, optimizer: Optimizer,
        samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
        device: torch.device, world_size: int,
    ) -> dict[str, float]:
        return _update_policy(model, policy, distributed_policy, optimizer, samples, dummy, total_tokens,
                              self.config, device, world_size)

    async def _evaluate(self, test: Sequence[MultiDocExample], path: Path, policy_id: str) -> Pass1Result:
        return await self.collector.evaluate(test, lead_model=self.adapter.model, output_dir=path, policy_id=policy_id)

    def _settings(
        self, train: Sequence[MultiDocExample], test: Sequence[MultiDocExample], world_size: int,
    ) -> dict[str, Any]:
        return {**super()._settings(train, test, world_size), "baseline": "lead_only",
                "worker_model": self.collector.worker_model, "scoring": self.collector.scoring_settings}
