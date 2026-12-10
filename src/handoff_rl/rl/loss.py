from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from ..llm.client import Message

if TYPE_CHECKING:
    from torch import Tensor, nn


class HandoffTokenizer(Protocol):
    eos_token_id: int | None

    def apply_chat_template(
        self, conversation: list[Message], *, tokenize: bool, add_generation_prompt: bool,
        return_dict: bool, **kwargs: bool,
    ) -> list[int]: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


@dataclass(frozen=True)
class EncodedHandoff:
    prompt_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    advantage: float


def encode_prompt(
    tokenizer: HandoffTokenizer, messages: list[Message], *, enable_thinking: bool | None = False,
) -> tuple[int, ...]:
    kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    try:
        ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False, **kwargs,
        )
    except TypeError:
        if enable_thinking is not False:
            raise
        ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    prompt = tuple(ids)
    if not prompt:
        raise ValueError("the chat template returned an empty prompt")
    return prompt


def encode_completion(tokenizer: HandoffTokenizer, text: str, finish_reason: str | None) -> tuple[int, ...]:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if finish_reason == "stop":
        if tokenizer.eos_token_id is None:
            raise ValueError("the worker tokenizer must define an EOS token")
        ids.append(tokenizer.eos_token_id)
    return tuple(ids)


def build_completion_policy(model: nn.Module) -> nn.Module:
    """Wrap the PEFT CausalLM so DDP sees a forward returning completion logits only."""
    from torch import nn

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    parameters = inspect.signature(base.forward).parameters
    keep_arg = next((name for name in ("logits_to_keep", "num_logits_to_keep") if name in parameters), None)
    decoder = base.base_model if keep_arg is None else None
    if keep_arg is None and (decoder is base or base.get_output_embeddings() is None):
        raise ValueError("the model must support sliced logits or expose a separate decoder and language-model head")

    class CompletionPolicy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Tensor, completion_len: int) -> Tensor:
            if not 0 < completion_len < input_ids.shape[-1]:
                raise ValueError("expected a nonempty prompt and completion")
            if keep_arg is not None:
                out = self.model(input_ids=input_ids, use_cache=False, **{keep_arg: completion_len + 1})
                return out.logits[:, :-1, :]
            # LoRA is injected into the decoder and head themselves.
            hidden = decoder(input_ids=input_ids, use_cache=False, return_dict=True).last_hidden_state
            return base.get_output_embeddings()(hidden[:, -(completion_len + 1):-1, :])

    return CompletionPolicy()


def completion_logprobs(
    policy: nn.Module, input_ids: Tensor, completion_len: int, *, temperature: float = 1.0,
) -> Tensor:
    """Return log p(y_t | prompt, y_<t) with no prompt tokens in the loss."""
    logits = policy(input_ids, completion_len).float() / temperature
    targets = input_ids[:, -completion_len:].unsqueeze(-1)
    selected = logits.gather(-1, targets).squeeze(-1)
    return selected - logits.logsumexp(dim=-1)


def grpo_loss(
    new_logprobs: Tensor, old_logprobs: Tensor, ref_logprobs: Tensor, advantage: Tensor | float,
    *, clip_eps: float, kl_beta: float,
) -> tuple[Tensor, Tensor]:
    """Return the mean clipped GRPO loss and mean Schulman KL over completion tokens."""
    import torch

    ratio = (new_logprobs - old_logprobs).clamp(-20.0, 20.0).exp()
    log_ref_ratio = (ref_logprobs - new_logprobs).clamp(-10.0, 10.0)
    kl = log_ref_ratio.expm1() - log_ref_ratio
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip_eps, 1 + clip_eps) * advantage)
    return (kl_beta * kl - surrogate).mean(), kl.mean()
