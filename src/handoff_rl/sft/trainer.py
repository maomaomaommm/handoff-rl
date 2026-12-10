from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from ..data.types import MultiDocExample
from ..llm.client import LLMClient, LoRAClient
from ..rl.config import TrainingConfig
from ..rl.eval_pass1 import Pass1Evaluator, Pass1Result
from ..rl.greedy_handoffs import GreedyHandoffCache
from ..rl.loss import EncodedHandoff, HandoffTokenizer, completion_logprobs, encode_completion, encode_prompt
from ..rl.rollout import handoff_prompts
from ..rl.trainer import LoRATrainer

if TYPE_CHECKING:
    import torch
    from peft import PeftModel
    from torch.nn import Module
    from torch.optim import Optimizer


@dataclass(frozen=True)
class SFTConfig(TrainingConfig):
    lr: float = 5e-5


def encode_teacher_handoffs(
    examples: Sequence[MultiDocExample], cache: GreedyHandoffCache, tokenizer: HandoffTokenizer,
    config: SFTConfig, *, worker_disable_thinking: bool = True,
) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
    encoded = []
    skipped_prompt = skipped_empty = 0
    thinking = config.worker_thinking if config.worker_thinking or worker_disable_thinking else None
    for example in examples:
        for messages, report in zip(handoff_prompts(example, config.agents), cache.reports(example)):
            if not report.text:
                skipped_empty += 1
                continue
            prompt = encode_prompt(tokenizer, messages, enable_thinking=thinking)
            if len(prompt) > config.max_train_prompt_tokens:
                skipped_prompt += 1
                continue
            completion = encode_completion(tokenizer, report.text, report.finish_reason)
            if completion:
                encoded.append(EncodedHandoff(prompt, completion, 0.0))
            else:
                skipped_empty += 1
    return encoded, {
        "train_examples": len(examples), "training_samples": len(encoded),
        "skipped_long_worker_prompts": skipped_prompt, "skipped_empty_completion": skipped_empty,
        "completion_tokens": sum(len(sample.completion_ids) for sample in encoded),
    }


def update_sft(
    distributed_policy: Module, optimizer: Optimizer,
    local_samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
    device: torch.device, world_size: int,
) -> dict[str, float]:
    import torch
    import torch.distributed as dist

    if not total_tokens:
        return {"loss": 0.0}
    assert dummy is not None
    samples = local_samples or [dummy]
    distributed_policy.train()
    optimizer.zero_grad(set_to_none=True)
    nll = torch.zeros((), device=device, dtype=torch.float32)
    # DDP averages gradients. Empty ranks backpropagate a dummy with zero weight.
    gradient_scale = world_size / total_tokens if local_samples else 0.0
    for index, sample in enumerate(samples):
        ids = torch.tensor([sample.prompt_ids + sample.completion_ids], device=device)
        length = len(sample.completion_ids)
        context = distributed_policy.no_sync() if world_size > 1 and index < len(samples) - 1 else nullcontext()
        with context:
            loss = -completion_logprobs(distributed_policy, ids, length, temperature=1.0).sum()
            (loss * gradient_scale).backward()
        if local_samples:
            nll += loss.detach()
    torch.nn.utils.clip_grad_norm_([p for p in distributed_policy.parameters() if p.requires_grad], max_norm=1.0)
    optimizer.step()
    if world_size > 1:
        dist.all_reduce(nll)
    return {"loss": nll.item() / total_tokens}


class SFTTrainer(LoRATrainer):
    config: SFTConfig

    def __init__(
        self, config: SFTConfig, *, model: str, output_dir: Path, client: LoRAClient, teacher: LLMClient,
        teacher_model: str, evaluator: Pass1Evaluator, client_settings: dict[str, object] | None = None,
        worker_disable_thinking: bool = True, parallel_examples: int = 16,
    ) -> None:
        if evaluator.config != config.pass1:
            raise ValueError("periodic evaluation must use the training handoff protocol")
        super().__init__(config, model=model, output_dir=output_dir, client=client, client_settings=client_settings)
        self.teacher = teacher
        self.teacher_model = teacher_model
        self.evaluator = evaluator
        self.worker_disable_thinking = worker_disable_thinking
        self.parallel_examples = parallel_examples
        self.cache: GreedyHandoffCache

    async def _prepare(self, train: Sequence[MultiDocExample]) -> None:
        self.cache = GreedyHandoffCache(
            self.output_dir / "teacher_handoffs.jsonl", self.teacher, self.teacher_model, self.config.pass1,
        )
        await self.cache.populate(train, parallel_examples=self.parallel_examples)

    async def _collect_training(
        self, examples: Sequence[MultiDocExample], tokenizer: HandoffTokenizer, step: int, policy_id: str,
    ) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
        return encode_teacher_handoffs(examples, self.cache, tokenizer, self.config,
                                       worker_disable_thinking=self.worker_disable_thinking)

    def _optimize(
        self, model: PeftModel, policy: Module, distributed_policy: Module, optimizer: Optimizer,
        samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
        device: torch.device, world_size: int,
    ) -> dict[str, float]:
        return update_sft(distributed_policy, optimizer, samples, dummy, total_tokens, device, world_size)

    async def _evaluate(self, test: Sequence[MultiDocExample], path: Path, policy_id: str) -> Pass1Result:
        return await self.evaluator.run(test, worker_model=self.adapter.model, output_dir=path,
                                        policy_id=policy_id, client_settings=self.client_settings)

    def _settings(
        self, train: Sequence[MultiDocExample], test: Sequence[MultiDocExample], world_size: int,
    ) -> dict[str, Any]:
        scorer = self.evaluator.evaluator
        return {**super()._settings(train, test, world_size), "baseline": "sft", "teacher_model": self.teacher_model,
                "orchestrator_model": self.evaluator.orchestrator_model,
                "worker_disable_thinking": self.worker_disable_thinking,
                "scoring": {"mode": scorer.mode, "max_tokens": scorer.max_tokens, "score_100": scorer.score_100}}
