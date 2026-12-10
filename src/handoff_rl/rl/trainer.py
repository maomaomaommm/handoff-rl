from __future__ import annotations

import json
import os
import random
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Sequence
from uuid import uuid4

from ..checkpoint import atomic_write, check_settings, example_fingerprint, output_lock, sync_directory
from ..data.splits import validate_disjoint
from ..data.types import MultiDocExample
from ..llm.client import LoRAClient
from .config import RLConfig, TrainingConfig
from .eval_pass1 import Pass1Evaluator, Pass1Result
from .loss import (
    EncodedHandoff, HandoffTokenizer, build_completion_policy, completion_logprobs,
    encode_completion, encode_prompt, grpo_loss,
)
from .rollout import Rollout, RolloutCollector, WorkerAdapter

if TYPE_CHECKING:
    import torch
    from peft import PeftModel
    from torch.nn import Module
    from torch.optim import Optimizer
    from .lead_only import LeadOnlyConfig

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def training_batch(
    examples: Sequence[MultiDocExample], step: int, config: RLConfig | TrainingConfig,
) -> list[MultiDocExample]:
    size = config.batch_size * config.gradient_accumulation_steps
    batches = (len(examples) + size - 1) // size
    epoch, batch = divmod(step - 1, batches)
    shuffled = sorted(examples, key=lambda example: example.example_id)
    random.Random(f"{config.seed}:train:{epoch}").shuffle(shuffled)
    return shuffled[batch * size:(batch + 1) * size]


def encode_rollouts(
    rollouts: Sequence[Rollout], tokenizer: HandoffTokenizer, config: RLConfig, *, disable_thinking: bool = True,
) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
    thinking = config.worker_thinking if config.worker_thinking or disable_thinking else None
    return encode_grpo_rollouts(rollouts, tokenizer, max_prompt_tokens=config.max_train_prompt_tokens,
                                token_budget=config.handoff_tokens, enable_thinking=thinking)


def encode_grpo_rollouts(
    rollouts: Sequence[Rollout], tokenizer: HandoffTokenizer, *, max_prompt_tokens: int,
    token_budget: int, enable_thinking: bool | None,
) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
    prompts: dict[tuple[str, int], tuple[int, ...]] = {}
    encoded = []
    skipped_prompt = skipped_completion = skipped_empty = 0
    oversized_prompts: set[tuple[str, int]] = set()
    rewards = [reward for rollout in rollouts for reward in rollout.team_rewards]
    for rollout in rollouts:
        for sample in rollout.samples:
            key = (rollout.example_id, sample.metadata["worker_index"])
            if key not in prompts:
                prompts[key] = encode_prompt(tokenizer, sample.prompt_messages, enable_thinking=enable_thinking)
            prompt = prompts[key]
            if len(prompt) > max_prompt_tokens:
                skipped_prompt += 1
                oversized_prompts.add(key)
                continue
            completion = encode_completion(tokenizer, sample.completion_text, sample.metadata["finish_reason"])
            if len(completion) > token_budget:
                skipped_completion += 1
            elif not completion:
                skipped_empty += 1
            else:
                encoded.append(EncodedHandoff(prompt, completion, sample.advantage))
    return encoded, {
        "train_examples": len(rollouts),
        "team_reward_mean": sum(rewards) / len(rewards),
        "signal_groups": sum(rollout.signal_groups for rollout in rollouts),
        "training_samples": len(encoded),
        "skipped_long_prompt_samples": skipped_prompt,
        "skipped_long_worker_prompts": len(oversized_prompts),
        "skipped_completion_budget": skipped_completion,
        "skipped_empty_completion": skipped_empty,
        "completion_tokens": sum(len(sample.completion_ids) for sample in encoded),
    }


def _update_policy(
    model: PeftModel, policy: Module, distributed_policy: Module, optimizer: Optimizer,
    local_samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
    config: RLConfig | LeadOnlyConfig, device: torch.device, world_size: int,
) -> dict[str, float]:
    import torch
    import torch.distributed as dist

    if not total_tokens:
        return {"loss": 0.0, "kl": 0.0}
    assert dummy is not None
    samples = local_samples or [dummy]
    logprobs = []
    model.eval()
    for sample in samples:
        ids = torch.tensor([sample.prompt_ids + sample.completion_ids], device=device)
        length = len(sample.completion_ids)
        with torch.no_grad():
            old = completion_logprobs(policy, ids, length, temperature=config.temperature)
            with model.disable_adapter():
                ref = completion_logprobs(policy, ids, length, temperature=config.temperature)
        logprobs.append((old.cpu(), ref.cpu()))
    model.train()

    stats = torch.zeros(2, device=device, dtype=torch.float32)
    # DDP averages gradients; the factor below makes the result a global token mean.
    gradient_scale = world_size / total_tokens
    for _ in range(config.policy_epochs):
        optimizer.zero_grad(set_to_none=True)
        for index, (sample, (old, ref)) in enumerate(zip(samples, logprobs)):
            ids = torch.tensor([sample.prompt_ids + sample.completion_ids], device=device)
            length = len(sample.completion_ids)
            synchronize = index == len(samples) - 1
            sync_context = distributed_policy.no_sync() if world_size > 1 and not synchronize else nullcontext()
            with sync_context:
                current = completion_logprobs(distributed_policy, ids, length, temperature=config.temperature)
                loss, kl = grpo_loss(current, old.to(device), ref.to(device), sample.advantage,
                                     clip_eps=config.clip_eps, kl_beta=config.kl_beta)
                weight = length if local_samples else 0
                (loss * (weight * gradient_scale)).backward()
            stats += torch.stack((loss.detach(), kl.detach())) * weight
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
        optimizer.step()

    if world_size > 1:
        dist.all_reduce(stats)
    loss, kl = (stats / (total_tokens * config.policy_epochs)).tolist()
    return {"loss": loss, "kl": kl}


class LoRATrainer(ABC):
    def __init__(
        self, config: RLConfig | TrainingConfig, *, model: str, output_dir: Path, client: LoRAClient,
        client_settings: dict[str, object] | None = None,
    ) -> None:
        self.config = config
        self.model = model
        self.output_dir = output_dir.resolve()
        self.adapter = WorkerAdapter(client, self.model)
        self.client_settings = client_settings or {}

    async def _prepare(self, train: Sequence[MultiDocExample]) -> None:
        pass

    @abstractmethod
    async def _collect_training(
        self, examples: Sequence[MultiDocExample], tokenizer: HandoffTokenizer, step: int, policy_id: str,
    ) -> tuple[list[EncodedHandoff], dict[str, int | float]]: ...

    @abstractmethod
    def _optimize(
        self, model: PeftModel, policy: Module, distributed_policy: Module, optimizer: Optimizer,
        samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
        device: torch.device, world_size: int,
    ) -> dict[str, float]: ...

    @abstractmethod
    async def _evaluate(self, test: Sequence[MultiDocExample], path: Path, policy_id: str) -> Pass1Result: ...

    async def run(
        self, train: Sequence[MultiDocExample], test: Sequence[MultiDocExample], *, resume_from: Path | None = None,
    ) -> None:
        rank = int(os.environ.get("RANK", "0"))
        if rank == 0:
            validate_disjoint([example.example_id for example in train], [example.example_id for example in test])
        try:
            import torch
            import torch.distributed as dist
            from peft import LoraConfig, PeftModel, TaskType, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install Stage 2 training dependencies with pip install -e '.[rl]'") from error
        if not torch.cuda.is_available():
            raise RuntimeError("Stage 2 training requires a CUDA device")

        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
        if world_size > 1:
            dist.init_process_group("nccl", timeout=timedelta(hours=2))
        try:
            with output_lock(self.output_dir) if rank == 0 else nullcontext():
                config = self.config
                checkpoint: list[Any] = [None]
                settings = {}
                if rank == 0:
                    settings = self._settings(train, test, world_size)
                    checkpoint[0] = self._resume_checkpoint(resume_from)
                if world_size > 1:
                    dist.broadcast_object_list(checkpoint)
                source: Path | None = checkpoint[0]
                state = torch.load(source / "trainer_state.pt", map_location="cpu", weights_only=True) if source else None
                if rank == 0 and state is not None and state["settings"] != settings:
                    raise ValueError("checkpoint settings or train/test data changed")
                step = state["step"] if state is not None else 0
                if step > config.steps:
                    raise ValueError("--steps must be at least the checkpoint step")
                if rank == 0:
                    check_settings(self.output_dir / "run_config.json", settings)
                policy_id = state["policy_id"] if state is not None else "base"
                history = state["metrics"] if state is not None else []

                torch.manual_seed(config.seed + rank)
                tokenizer = AutoTokenizer.from_pretrained(self.model)
                base = AutoModelForCausalLM.from_pretrained(
                    self.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                ).to(device)
                base.config.use_cache = False
                base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if source is None:
                    model = get_peft_model(base, LoraConfig(
                        task_type=TaskType.CAUSAL_LM, r=config.lora_rank, lora_alpha=config.lora_alpha,
                        target_modules=list(LORA_TARGETS), lora_dropout=0.0,
                    ))
                else:
                    model = PeftModel.from_pretrained(base, source, is_trainable=True)
                policy = build_completion_policy(model)
                distributed_policy = torch.nn.parallel.DistributedDataParallel(
                    policy, device_ids=[local_rank], broadcast_buffers=False,
                ) if world_size > 1 else policy
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.lr)
                if state is not None:
                    optimizer.load_state_dict(state["optimizer"])
                    cpu_rng, cuda_rng = state["rng"][rank]
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(cuda_rng, device)
                    del state

                try:
                    if rank == 0:
                        if source is not None:
                            await self.adapter.swap(source)
                        await self._record_metrics(test, step, policy_id, history)
                        if step < config.steps:
                            await self._prepare(train)
                    for step in range(step + 1, config.steps + 1):
                        shards = None
                        if rank == 0:
                            encoded, metrics = await self._collect_training(
                                training_batch(train, step, config), tokenizer, step, policy_id,
                            )
                            total_tokens = int(metrics["completion_tokens"])
                            # Empty ranks still participate in DDP's final gradient reduction.
                            dummy = EncodedHandoff(encoded[0].prompt_ids[:1], encoded[0].completion_ids[:1], 0.0) if encoded else None
                            shards = [(encoded[i::world_size], dummy, total_tokens) for i in range(world_size)]
                        if world_size > 1:
                            local: list[Any] = [None]
                            dist.scatter_object_list(local, shards)
                            samples, dummy, total_tokens = local[0]
                        else:
                            assert shards is not None
                            samples, dummy, total_tokens = shards[0]
                        update = self._optimize(
                            model, policy, distributed_policy, optimizer, samples, dummy, total_tokens,
                            device, world_size,
                        )
                        rng = (torch.get_rng_state(), torch.cuda.get_rng_state(device))
                        all_rng = [rng] * world_size if rank == 0 else None
                        if world_size > 1:
                            dist.gather_object(rng, all_rng)
                        if rank == 0:
                            history.append({"step": step, **metrics, **update})
                            policy_id = uuid4().hex
                            saved = self._save_checkpoint(step, model, {
                                "step": step, "policy_id": policy_id, "optimizer": optimizer.state_dict(),
                                "rng": all_rng, "settings": settings, "metrics": history,
                            })
                            await self.adapter.swap(saved)
                            await self._record_metrics(test, step, policy_id, history)
                            print(json.dumps(history[-1]), flush=True)
                finally:
                    if rank == 0:
                        await self.adapter.close()
        finally:
            if world_size > 1:
                dist.destroy_process_group()

    def _settings(
        self, train: Sequence[MultiDocExample], test: Sequence[MultiDocExample], world_size: int,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1, "model": self.model, "world_size": world_size,
            "config": {key: value for key, value in asdict(self.config).items() if key != "steps"},
            "clients": self.client_settings,
            "train": {example.example_id: example_fingerprint(example) for example in train},
            "test": {example.example_id: example_fingerprint(example) for example in test},
        }

    def _resume_checkpoint(self, resume_from: Path | None) -> Path | None:
        def latest(root: Path) -> Path | None:
            return max(
                (path for path in (root / "adapters").glob("step_*") if (path / "trainer_state.pt").is_file()),
                key=lambda path: int(path.name.removeprefix("step_")), default=None,
            )

        current = latest(self.output_dir)
        if resume_from is None:
            if current is not None:
                raise ValueError("output already contains a checkpoint; use --resume-from")
            return None
        source = resume_from.resolve()
        if source.is_file():
            if source.name != "trainer_state.pt":
                raise ValueError("--resume-from file must be trainer_state.pt")
            source = source.parent
        if not (source / "trainer_state.pt").is_file():
            source = latest(source)
        if source is None:
            raise ValueError(f"no trainer checkpoint found at {resume_from}")
        if current is not None and source != current:
            raise ValueError("resume from the latest checkpoint or use an empty output directory")
        return source

    def _save_checkpoint(self, step: int, model: PeftModel, state: dict[str, Any]) -> Path:
        import torch

        adapters = self.output_dir / "adapters"
        adapters.mkdir(exist_ok=True)
        checkpoint = adapters / f"step_{step:04d}"
        with TemporaryDirectory(prefix=".saving-", dir=adapters) as staging:
            saved = Path(staging) / "checkpoint"
            model.save_pretrained(saved)
            torch.save(state, saved / "trainer_state.pt")
            for root, _, files in os.walk(saved, topdown=False):
                for name in files:
                    with (Path(root) / name).open("rb") as source:
                        os.fsync(source.fileno())
                sync_directory(Path(root))
            saved.rename(checkpoint)
            sync_directory(adapters)
            sync_directory(self.output_dir)
        return checkpoint

    async def _record_metrics(
        self, test: Sequence[MultiDocExample], step: int, policy_id: str, history: list[dict[str, Any]],
    ) -> None:
        path = self.output_dir / "eval" / f"step_{step:04d}"
        if not history:
            history.append({"step": 0})
        if step % self.config.eval_every == 0 or step == self.config.steps or path.exists():
            result = await self._evaluate(test, path, policy_id)
            history[-1].update(test_pass_at_1=result.accuracy, test_examples=result.examples)
        atomic_write(self.output_dir / "metrics.jsonl", "".join(json.dumps(row) + "\n" for row in history))


class GRPOTrainer(LoRATrainer):
    config: RLConfig

    def __init__(
        self, config: RLConfig, *, model: str, output_dir: Path, client: LoRAClient,
        collector: RolloutCollector, evaluator: Pass1Evaluator,
        client_settings: dict[str, object] | None = None,
        worker_disable_thinking: bool = True,
    ) -> None:
        if evaluator.orchestrator_model != collector.base_model or evaluator.config != config.pass1:
            raise ValueError("periodic evaluation must use the frozen base and training handoff protocol")
        super().__init__(config, model=model, output_dir=output_dir, client=client, client_settings=client_settings)
        self.collector = collector
        self.evaluator = evaluator
        self.worker_disable_thinking = worker_disable_thinking

    async def _collect_training(
        self, examples: Sequence[MultiDocExample], tokenizer: HandoffTokenizer, step: int, policy_id: str,
    ) -> tuple[list[EncodedHandoff], dict[str, int | float]]:
        rollouts = await self.collector.collect(
            examples, step=step, worker_model=self.adapter.model,
            output_dir=self.output_dir / "rollouts" / f"step_{step:04d}", policy_id=policy_id,
        )
        return encode_rollouts(rollouts, tokenizer, self.config, disable_thinking=self.worker_disable_thinking)

    def _optimize(
        self, model: PeftModel, policy: Module, distributed_policy: Module, optimizer: Optimizer,
        samples: list[EncodedHandoff], dummy: EncodedHandoff | None, total_tokens: int,
        device: torch.device, world_size: int,
    ) -> dict[str, float]:
        return _update_policy(model, policy, distributed_policy, optimizer, samples, dummy, total_tokens,
                              self.config, device, world_size)

    async def _evaluate(self, test: Sequence[MultiDocExample], path: Path, policy_id: str) -> Pass1Result:
        return await self.evaluator.run(test, worker_model=self.adapter.model, output_dir=path,
                                        policy_id=policy_id, client_settings=self.client_settings)

    def _settings(
        self, train: Sequence[MultiDocExample], test: Sequence[MultiDocExample], world_size: int,
    ) -> dict[str, Any]:
        scorer = self.collector.evaluator
        return {**super()._settings(train, test, world_size), "base_model": self.collector.base_model,
                "scoring": {"mode": scorer.mode, "max_tokens": scorer.max_tokens, "score_100": scorer.score_100}}
