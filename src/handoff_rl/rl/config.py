from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Literal

Algorithm = Literal["handoff_grpo", "shared_grpo", "judge_gated_grpo"]
ALGORITHMS = ("handoff_grpo", "shared_grpo", "judge_gated_grpo")
PairingMode = Literal["counterfactual", "latin"]
PAIRING_MODES = ("counterfactual", "latin")


@dataclass(frozen=True)
class Pass1Config:
    agents: int = 4
    handoff_tokens: int = 200
    answer_tokens: int = 1024
    seed: int = 0
    worker_thinking: bool = False

    def __post_init__(self) -> None:
        if min(self.agents, self.handoff_tokens, self.answer_tokens) < 1:
            raise ValueError("agents and token budgets must be positive")

    @property
    def pass1(self) -> Pass1Config:
        return Pass1Config(self.agents, self.handoff_tokens, self.answer_tokens, self.seed, self.worker_thinking)


@dataclass(frozen=True)
class RLConfig(Pass1Config):
    algo: Algorithm = "handoff_grpo"
    candidates: int = 8
    rounds: int = 3
    temperature: float = 0.9
    normalize_std: bool = False
    length_overflow_penalty: float = 0.0
    lr: float = 1e-5
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    batch_size: int = 1
    gradient_accumulation_steps: int = 1
    policy_epochs: int = 2
    steps: int = 100
    max_train_prompt_tokens: int = 32768
    eval_every: int = 10
    lora_rank: int = 32
    lora_alpha: int = 64
    pairing_mode: PairingMode = "counterfactual"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.algo not in ALGORITHMS:
            raise ValueError(f"unknown algorithm {self.algo!r}")
        if self.pairing_mode not in PAIRING_MODES:
            raise ValueError(f"unknown pairing_mode {self.pairing_mode!r}")
        if self.candidates < 2:
            raise ValueError("GRPO requires at least two candidates")
        if min(
            self.rounds, self.batch_size, self.gradient_accumulation_steps, self.policy_epochs,
            self.steps, self.max_train_prompt_tokens, self.eval_every, self.lora_rank, self.lora_alpha,
        ) < 1:
            raise ValueError("round, batch, step, prompt, evaluation, and LoRA settings must be positive")
        if not all(isfinite(value) for value in (
            self.temperature, self.length_overflow_penalty, self.lr, self.kl_beta, self.clip_eps,
        )):
            raise ValueError("temperature, penalty, learning rate, beta, and clipping must be finite")
        if self.temperature <= 0 or self.lr <= 0 or self.kl_beta < 0 or self.length_overflow_penalty < 0:
            raise ValueError("temperature and lr must be positive, and beta and overflow penalty nonnegative")
        if not 0 < self.clip_eps < 1:
            raise ValueError("clip_eps must be between zero and one")


@dataclass(frozen=True)
class TrainingConfig(Pass1Config):
    lr: float = RLConfig.lr
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    steps: int = 125
    max_train_prompt_tokens: int = RLConfig.max_train_prompt_tokens
    eval_every: int = 25
    lora_rank: int = RLConfig.lora_rank
    lora_alpha: int = RLConfig.lora_alpha

    def __post_init__(self) -> None:
        super().__post_init__()
        if min(self.batch_size, self.gradient_accumulation_steps, self.steps, self.max_train_prompt_tokens,
               self.eval_every, self.lora_rank, self.lora_alpha) < 1:
            raise ValueError("batch, step, prompt, evaluation, and LoRA settings must be positive")
        if not isfinite(self.lr) or self.lr <= 0:
            raise ValueError("learning rate must be finite and positive")
