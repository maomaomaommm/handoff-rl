from __future__ import annotations

import unittest
from contextlib import AsyncExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from scripts import train_rl

from handoff_rl.data.types import DocumentItem, MultiDocExample
from handoff_rl.diagnostic.evaluator import Evaluator
from handoff_rl.llm.client import ChatRequest, Message, MockLLMClient
from handoff_rl.rl.cli import make_clients, worker_disables_thinking
from handoff_rl.rl.greedy_handoffs import GreedyHandoffCache
from handoff_rl.rl.lead_only import LeadOnlyConfig, LeadRolloutCollector
from handoff_rl.rl.loss import encode_prompt
from handoff_rl.search import (
    BM25Retriever, SearchDocument, SingleAgentSearchConfig, SingleAgentSearchEvaluator, extract_final_answer,
)
from handoff_rl.sft.trainer import SFTConfig, encode_teacher_handoffs


class _StrictTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def apply_chat_template(
        self, conversation: list[Message], *, tokenize: bool, add_generation_prompt: bool, return_dict: bool,
    ) -> list[int]:
        self.calls.append({"len": len(conversation), "gen": add_generation_prompt})
        return [10, 11, 12]

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return [ord(ch) for ch in text]


class BackboneFlagTests(unittest.IsolatedAsyncioTestCase):
    async def test_no_worker_disable_thinking_omits_template_kwargs_and_tokenizer_fallback(self) -> None:
        parser = train_rl._parser()
        args = parser.parse_args([
            "--input", "train.jsonl", "--output-dir", "out", "--test-limit", "1",
            "--model", "meta-llama/Llama-3.1-8B-Instruct", "--no-worker-disable-thinking",
            "--orchestrator-model", "Qwen/Qwen3-32B", "--orchestrator-base-url", "http://127.0.0.1:8001/v1",
            "--eval-mode", "exact",
        ])
        self.assertFalse(worker_disables_thinking(args))
        sdk = SimpleNamespace(close=AsyncMock())
        with patch.dict("sys.modules", {"openai": SimpleNamespace(AsyncOpenAI=Mock(return_value=sdk))}):
            async with AsyncExitStack() as stack:
                worker, orchestrator, _, _, _, settings = make_clients(args, stack)
        self.assertIsNone(worker._template_kwargs)
        self.assertEqual(orchestrator._template_kwargs, {"enable_thinking": False})
        self.assertEqual(settings["worker"], {
            "url": "http://localhost:8000/v1", "model": "meta-llama/Llama-3.1-8B-Instruct", "disable_thinking": False,
        })

        tokenizer = _StrictTokenizer()
        self.assertEqual(encode_prompt(tokenizer, [{"role": "user", "content": "hi"}], enable_thinking=False), (10, 11, 12))
        self.assertEqual(encode_prompt(tokenizer, [{"role": "user", "content": "hi"}], enable_thinking=None), (10, 11, 12))
        with self.assertRaises(TypeError):
            encode_prompt(tokenizer, [{"role": "user", "content": "hi"}], enable_thinking=True)


class SFTAndLeadOnlyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.examples = [
            MultiDocExample(
                "ex1", "Who won?", "Alice",
                (DocumentItem("d1", "Doc 1", "Alice scored 10."), DocumentItem("d2", "Doc 2", "Bob scored 8.")),
                task="comparison", level=2,
            ),
            MultiDocExample(
                "ex2", "Always easy?", "Yes",
                (DocumentItem("d3", "Doc 3", "Yes indeed."), DocumentItem("d4", "Doc 4", "Confirmed.")),
                task="comparison", level=2,
            ),
        ]

    async def test_teacher_handoff_cache_and_sft_encoding_resume(self) -> None:
        teacher = MockLLMClient(lambda req: ["<think>draft</think> concise fact"])
        config = SFTConfig(agents=2, handoff_tokens=32, answer_tokens=64)
        cache_path = self.root / "teacher_handoffs.jsonl"
        cache = GreedyHandoffCache(cache_path, teacher, "Qwen/Qwen3-32B", config.pass1)
        await cache.populate(self.examples, parallel_examples=2)
        self.assertEqual(len(teacher.requests), 4)

        # Resume populates with zero extra calls.
        untouched = MockLLMClient(lambda req: (_ for _ in ()).throw(AssertionError("unexpected teacher call")))
        resumed = GreedyHandoffCache(cache_path, untouched, "Qwen/Qwen3-32B", config.pass1)
        await resumed.populate(self.examples, parallel_examples=2)

        tokenizer = _StrictTokenizer()
        encoded, metrics = encode_teacher_handoffs(
            self.examples, resumed, tokenizer, config, worker_disable_thinking=False,
        )
        self.assertEqual(len(encoded), 4)
        self.assertEqual(metrics["training_samples"], 4)
        self.assertTrue(all(sample.completion_ids[-1] == tokenizer.eos_token_id for sample in encoded))

    async def test_lead_only_rollout_collector_and_zero_call_resume(self) -> None:
        worker = MockLLMClient(lambda req: ["frozen note"])

        def lead_reply(req: ChatRequest) -> list[str]:
            user = req.messages[-1]["content"]
            if "Always easy?" in user:
                return ["Yes"] * req.n
            if req.n == 1:
                return ["Alice"]
            return ["Alice", "Bob", "Bob", "Alice"]

        lead = MockLLMClient(lead_reply)
        config = LeadOnlyConfig(agents=2, handoff_tokens=32, answer_tokens=64, candidates=4, normalize_std=True)
        collector = LeadRolloutCollector(
            worker, lead, Evaluator("exact"), config, worker_model="worker-8b", output_dir=self.root / "lead",
        )
        rollouts = await collector.collect(
            self.examples, step=1, lead_model="lead-lora", output_dir=self.root / "lead" / "step_1", policy_id="p1",
        )
        self.assertEqual(len(worker.requests), 4)
        self.assertEqual(rollouts[0].signal_groups, 1)
        self.assertEqual(len(rollouts[0].samples), 4)
        self.assertEqual(rollouts[1].signal_groups, 0)
        self.assertEqual(rollouts[1].samples, [])

        eval_res = await collector.evaluate(
            self.examples, lead_model="lead-lora", output_dir=self.root / "lead" / "eval_1", policy_id="p1",
        )
        self.assertEqual((eval_res.examples, eval_res.correct), (2, 2))

        # Resume evaluation with zero new worker or lead calls.
        dead = MockLLMClient(lambda req: (_ for _ in ()).throw(AssertionError("unexpected call")))
        cached = LeadRolloutCollector(
            dead, dead, Evaluator("exact"), config, worker_model="worker-8b", output_dir=self.root / "lead",
        )
        resumed = await cached.evaluate(
            self.examples, lead_model="lead-lora", output_dir=self.root / "lead" / "eval_1", policy_id="p1",
        )
        self.assertEqual(resumed, eval_res)


class SingleAgentSearchTests(unittest.IsolatedAsyncioTestCase):
    def test_extract_final_answer(self) -> None:
        self.assertEqual(extract_final_answer("<think>x</think><answer> 1970 </answer>"), "1970")
        self.assertEqual(extract_final_answer("Plain answer"), "Plain answer")

    async def test_multihop_and_budget_exhaustion_and_resume(self) -> None:
        corpus = [
            SearchDocument("d1", "Film A", "Amber was directed by Alice Alder."),
            SearchDocument("d2", "Alice Alder", "Alice Alder was born in 1970."),
        ]
        retriever = BM25Retriever(corpus, backend="python")
        queries = [
            {
                "example_id": "q1", "question": "When was the director of Amber born?", "answer": "1970",
                "task": "2wiki_compositional", "level": 2, "instruction": "Exact answer only.",
                "metadata": {"gold_titles": ["Film A", "Alice Alder"]},
            },
            {
                "example_id": "q2", "question": "Exhaust budget?", "answer": "forced",
                "task": "2wiki_inference", "level": 2, "instruction": "Exact answer only.",
                "metadata": {"gold_titles": ["Film A"]},
            },
        ]

        def agent_reply(req: ChatRequest) -> list[str]:
            last = req.messages[-1]["content"]
            full = "\n".join(m["content"] for m in req.messages)
            if "Search budget reached" in last:
                return ["<answer>forced</answer>"]
            if "Exhaust budget?" in full:
                return ["<search>Film A"]
            if "1970" in full:
                return ["<answer>1970</answer>"]
            if "Alice Alder" in full:
                return ["<search>Alice Alder"]
            return ["<search>Film A"]

        with TemporaryDirectory() as directory:
            out = Path(directory) / "single"
            client = MockLLMClient(agent_reply)
            config = SingleAgentSearchConfig(max_turns=3, top_k=1)
            runner = SingleAgentSearchEvaluator(client, retriever, Evaluator("exact"), config, out)
            summary = await runner.run(queries)
            overall = summary["overall"]
            self.assertEqual(overall["examples"], 2)
            self.assertEqual(overall["correct"], 2)
            self.assertEqual(overall["pass_at_1"], 1.0)
            self.assertEqual(overall["avg_search_turns"], 2.5)
            self.assertEqual(overall["all_gold_hit_rate"], 1.0)

            dead = MockLLMClient(lambda req: (_ for _ in ()).throw(AssertionError("unexpected call")))
            resumed = SingleAgentSearchEvaluator(dead, retriever, Evaluator("exact"), config, out)
            self.assertEqual((await resumed.run(queries))["overall"]["correct"], 2)
