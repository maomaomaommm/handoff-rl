from __future__ import annotations

import math
import unittest
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Iterator

from handoff_rl.llm.client import Message
from handoff_rl.rl.config import RLConfig
from handoff_rl.rl.loss import (
    EncodedHandoff, build_completion_policy, completion_logprobs, encode_completion, encode_prompt, grpo_loss,
)
from handoff_rl.rl.rollout import HandoffSample, Rollout
from handoff_rl.rl.trainer import _update_policy, encode_rollouts

try:
    import torch
except ImportError:
    torch = None


class StubTokenizer:
    eos_token_id = 17

    def __init__(self) -> None:
        self.chat_calls: list[tuple[list[Message], dict[str, bool]]] = []

    def apply_chat_template(self, messages: list[Message], **kwargs: bool) -> list[int]:
        self.chat_calls.append((messages, kwargs))
        return [1, *[2 for word in messages[-1]["content"].split()], 3]

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [5 for word in text.split()]


class EncodingTests(unittest.TestCase):
    def test_tokenizes_prompt_and_completion_independently_and_adds_eos_only_on_stop(self) -> None:
        messages: list[Message] = [{"role": "user", "content": "question goes here"}]
        tokenizer = StubTokenizer()
        self.assertEqual(encode_prompt(tokenizer, messages), (1, 2, 2, 2, 3))
        self.assertEqual(tokenizer.chat_calls, [(messages, {
            "tokenize": True, "add_generation_prompt": True, "return_dict": False, "enable_thinking": False,
        })])
        self.assertEqual(encode_completion(tokenizer, "report here", "stop"), (5, 5, 17))
        self.assertEqual(encode_completion(tokenizer, "report here", "length"), (5, 5))
        self.assertEqual(encode_completion(tokenizer, "", "stop"), (17,))

    def test_long_worker_prompt_is_skipped_without_dropping_other_workers(self) -> None:
        def sample(worker: int, prompt: str, report: str, reason: str, candidate: int = 0) -> HandoffSample:
            return HandoffSample([{"role": "user", "content": prompt}], report, 0.5, {
                "example_id": "train", "worker_index": worker, "candidate_index": candidate,
                "finish_reason": reason, "completion_tokens": None,
            })

        rollouts = [Rollout("train", [
            sample(0, "here is some more evidence", "report", "stop"),
            sample(0, "here is some more evidence", "report", "stop", 1),
            sample(1, "short", "report", "stop"),
            sample(1, "short", "report exceeds budget", "length", 1),
            sample(1, "short", "", "length", 2),
        ], [0, 1], 2)]
        tokenizer = StubTokenizer()
        samples, metrics = encode_rollouts(rollouts, tokenizer, RLConfig(max_train_prompt_tokens=3, handoff_tokens=2))
        self.assertEqual(samples, [EncodedHandoff((1, 2, 3), (5, 17), 0.5)])
        self.assertEqual(len(tokenizer.chat_calls), 2)
        self.assertEqual(metrics["skipped_long_worker_prompts"], 1)
        self.assertEqual(metrics["skipped_long_prompt_samples"], 2)
        self.assertEqual(metrics["skipped_completion_budget"], 1)
        self.assertEqual(metrics["skipped_empty_completion"], 1)


def scalar_objective(ratio: float, ref_ratio: float, advantage: float, eps: float, beta: float) -> tuple[float, float]:
    kl = ref_ratio - math.log(ref_ratio) - 1
    return beta * kl - min(ratio * advantage, max(1 - eps, min(ratio, 1 + eps)) * advantage), kl


class ScalarExamples(unittest.TestCase):
    def test_clipping_and_schulman_formula(self) -> None:
        for ratio, advantage, objective in ((1.5, 1.0, -1.2), (1.5, -1.0, 1.5),
                                             (0.5, 1.0, -0.5), (0.5, -1.0, 0.8)):
            with self.subTest(ratio=ratio, advantage=advantage):
                loss, kl = scalar_objective(ratio, 1.0, advantage, 0.2, 0.3)
                self.assertAlmostEqual(loss, objective)
                self.assertEqual(kl, 0)
        for ref_ratio in (0.5, 1.0, 2.0):
            self.assertGreaterEqual(scalar_objective(1.0, ref_ratio, 0.0, 0.2, 0.3)[1], 0)


@unittest.skipUnless(torch is not None, "PyTorch is optional; running offline scalar and tokenization tests")
class TorchLossTests(unittest.TestCase):
    def test_clipping_kl_and_gradients(self) -> None:
        ratios = [1.5, 1.5, 0.5, 0.5]
        ref_ratios = [0.5, 2.0, 1.0, 1.0]
        advantages = [1.0, -1.0, 1.0, -1.0]
        new = torch.tensor([math.log(ratio) - 2.0 for ratio in ratios], requires_grad=True)
        old = torch.full_like(new, -2.0)
        ref = new.detach() + torch.tensor([math.log(ratio) for ratio in ref_ratios])
        expected = [scalar_objective(r, q, a, 0.2, 0.3) for r, q, a in zip(ratios, ref_ratios, advantages)]
        loss, kl = grpo_loss(new, old, ref, torch.tensor(advantages), clip_eps=0.2, kl_beta=0.3)
        self.assertAlmostEqual(loss.item(), sum(item[0] for item in expected) / 4, places=6)
        self.assertAlmostEqual(kl.item(), sum(item[1] for item in expected) / 4, places=6)
        self.assertGreaterEqual(kl.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(new.grad, torch.tensor([0.15, 1.2, -0.5, 0.0]) / 4)

    def test_native_and_decoder_slicing_match_full_causal_logits(self) -> None:
        class Decoder(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed = torch.nn.Embedding(16, 5)

            def forward(self, input_ids: torch.Tensor, **kwargs: bool) -> SimpleNamespace:
                return SimpleNamespace(last_hidden_state=self.embed(input_ids).cumsum(dim=1))

        class CausalLM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.base_model = Decoder()
                self.head = torch.nn.Linear(5, 16)
                self.projected = []
                self.head.register_forward_pre_hook(lambda _module, args: self.projected.append(args[0].shape[1]))

            def get_output_embeddings(self) -> torch.nn.Module:
                return self.head

            def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> SimpleNamespace:
                return SimpleNamespace(logits=self.head(self.base_model(input_ids).last_hidden_state))

        class NativeLM(CausalLM):
            def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int = 0) -> SimpleNamespace:
                hidden = self.base_model(input_ids).last_hidden_state
                return SimpleNamespace(logits=self.head(hidden[:, -logits_to_keep:, :]))

        ids = torch.tensor([[1, 6, 2, 4, 3, 5, 8]])
        for model, positions in ((CausalLM(), 2), (NativeLM(), 3)):
            with self.subTest(model=type(model).__name__):
                full = model(ids).logits[:, 4:6].log_softmax(-1).gather(-1, ids[:, -2:, None]).squeeze(-1)
                actual = completion_logprobs(build_completion_policy(model), ids, 2)
                torch.testing.assert_close(actual, full)
                self.assertEqual(model.projected, [7, positions])
                actual.sum().backward()
                self.assertIsNotNone(model.head.weight.grad)

    def test_policy_accumulates_rollouts_and_reads_reference_with_adapters_disabled(self) -> None:
        class Policy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.adapter = torch.nn.Parameter(torch.tensor(0.0))
                self.enabled = True
                self.calls = []

            @contextmanager
            def disable_adapter(self) -> Iterator[None]:
                self.enabled = False
                try:
                    yield
                finally:
                    self.enabled = True

            def forward(self, ids: torch.Tensor, completion_len: int) -> torch.Tensor:
                self.calls.append((self.enabled, torch.is_grad_enabled()))
                logits = torch.stack((self.adapter, -self.adapter)) if self.enabled else torch.zeros(2)
                return logits.expand(1, completion_len, 2)

        model = Policy()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        samples = [EncodedHandoff((0,), (0, 0), 1.0), EncodedHandoff((0,), (1,), -1.0)]
        config = RLConfig(temperature=1.0)
        before = model.adapter.item()
        self.assertEqual(_update_policy(model, model, model, optimizer, [], None, 0, config, torch.device("cpu"), 1),
                         {"loss": 0.0, "kl": 0.0})
        self.assertEqual(model.calls, [])
        metrics = _update_policy(model, model, model, optimizer, samples, samples[0], 3,
                                 replace(config, policy_epochs=1), torch.device("cpu"), 1)
        self.assertAlmostEqual(metrics["loss"], -1 / 3)
        self.assertAlmostEqual(metrics["kl"], 0.0)
        self.assertAlmostEqual(model.adapter.item() - before, 0.1, places=5)
        self.assertEqual(model.calls, [(True, False), (False, False)] * 2 + [(True, True)] * 2)
