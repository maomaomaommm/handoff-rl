from __future__ import annotations

import asyncio
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from handoff_rl.data.types import DocumentItem, MultiDocExample
from handoff_rl.diagnostic.evaluator import Evaluator
from handoff_rl.diagnostic.prompts import ORCHESTRATOR, WORKER
from handoff_rl.llm.client import ChatRequest, Completion, MockLLMClient, VLLMClient
from handoff_rl.rl.config import RLConfig
from handoff_rl.rl.eval_pass1 import Pass1Evaluator
from handoff_rl.rl.rollout import REPORT_JUDGE, RolloutCollector, WorkerAdapter
from handoff_rl.rl.trainer import GRPOTrainer, encode_rollouts, training_batch
from tests.test_rl_loss import StubTokenizer

BASE = "frozen-base"


def example(example_id: str) -> MultiDocExample:
    return MultiDocExample(example_id, f"Question {example_id}?", "solution", (
        DocumentItem("a", "", "alpha raw evidence"),
        DocumentItem("b", "", "beta raw evidence"),
    ))


def respond(request: ChatRequest) -> list[str | Completion]:
    system, user = (message["content"] for message in request.messages)
    if system == WORKER:
        alpha = "alpha raw" in user
        assert alpha != ("beta raw" in user)
        if request.n == 1:
            return ["missing" if request.model == BASE else ("alpha useful" if alpha else "beta useful")]
        assert request.n == 3
        if alpha:
            return ["alpha useful", Completion("alpha filler", request.max_tokens, "length"), "alpha useful again"]
        return ["beta useful", "beta useful again", "beta filler"]
    if system == ORCHESTRATOR:
        assert request.model in (BASE, "other-orchestrator")
        assert "raw evidence" not in user
        return ["solution" if "alpha useful" in user and "beta useful" in user else "wrong"]
    raise AssertionError(f"unexpected system prompt {system!r}")


def utility(request: ChatRequest) -> list[str]:
    assert request.messages[0]["content"] == REPORT_JUDGE
    prompt = json.loads(request.messages[1]["content"])
    assert set(prompt) == {"question", "report"}
    assert "raw evidence" not in prompt["report"]
    assert "Worker" not in prompt["report"]
    return [json.dumps({"correct": int("useful" in prompt["report"])})]


class RolloutEndToEnd(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name).resolve()
        self.config = RLConfig(agents=2, candidates=3, rounds=3, handoff_tokens=7, answer_tokens=29)
        self.train, self.test = example("train"), example("test")

    def stage(self, output: Path, filename: str) -> list[dict]:
        return [json.loads(line) for line in (output / filename).read_text(encoding="utf-8").splitlines()]

    async def test_three_algorithms_use_batched_worker_requests_and_frozen_base_synthesis(self) -> None:
        cases = (
            ("handoff_grpo", "counterfactual", None),
            ("handoff_grpo", "latin", 9),
            ("shared_grpo", "counterfactual", 3),
            ("judge_gated_grpo", "counterfactual", 3),
        )
        sampled = []
        for algo, pairing_mode, teams_expected in cases:
            label = f"{algo}_{pairing_mode}"
            with self.subTest(algo=algo, pairing_mode=pairing_mode):
                client = MockLLMClient(respond, model=BASE)
                judge = MockLLMClient(utility)
                config = replace(self.config, algo=algo, pairing_mode=pairing_mode)
                directory = self.output / label
                collector = RolloutCollector(client, Evaluator("exact"), config, base_model=BASE, utility_judge=judge)
                result, = await collector.collect(
                    [self.train], step=1, worker_model="worker-lora", output_dir=directory, policy_id="one",
                )
                self.assertEqual(result.example_id, "train")
                worker, synthesis = client.requests[:2], client.requests[2:]
                if teams_expected is not None:
                    self.assertEqual(len(synthesis), teams_expected)
                else:
                    self.assertLessEqual(len(synthesis), 3 * 3)
                for request in worker:
                    self.assertEqual((request.model, request.n, request.max_tokens, request.temperature),
                                     ("worker-lora", 3, 7, 0.9))
                for request in synthesis:
                    self.assertEqual((request.model, request.n, request.max_tokens, request.temperature),
                                     (BASE, 1, 29, 0.0))
                sampled.append(worker)
                teams = self.stage(directory, "team_answers.jsonl")[0]["teams"]
                if algo == "handoff_grpo" and pairing_mode == "latin":
                    for group in zip(*teams):
                        self.assertEqual(Counter(group), {0: 3, 1: 3, 2: 3})
                elif algo != "handoff_grpo":
                    self.assertEqual(teams, [[0, 0], [1, 1], [2, 2]])
                    self.assertEqual(result.team_rewards, [1, 0, 0])
                    self.assertEqual(len(result.samples), 6)
                self.assertEqual(len(judge.requests), 6 if algo == "judge_gated_grpo" else 0)
                if algo == "judge_gated_grpo":
                    self.assertEqual({json.loads(r.messages[1]["content"])["question"] for r in judge.requests},
                                     {self.train.question})
                    expected = [2/3, -1/3, 0, 2/3, 0, -1/3]
                    for sample, advantage in zip(result.samples, expected):
                        self.assertAlmostEqual(sample.advantage, advantage)

                before = len(client.requests), len(judge.requests)
                self.assertEqual(await collector.collect(
                    [self.train], step=1, worker_model="reloaded-worker", output_dir=directory, policy_id="one",
                ), [result])
                self.assertEqual((len(client.requests), len(judge.requests)), before)
        for other in sampled[1:]:
            self.assertEqual(sampled[0], other)

    async def test_overflow_penalty_applies_only_to_length_and_failed_judge_resumes(self) -> None:
        config = replace(self.config, algo="judge_gated_grpo", length_overflow_penalty=0.25)
        client = MockLLMClient(respond)
        directory = self.output / "rollout"
        kwargs = dict(step=1, worker_model=BASE, output_dir=directory, policy_id="base")
        collector = RolloutCollector(
            client, Evaluator("exact"), config, base_model=BASE,
            utility_judge=MockLLMClient(lambda request: ["bad score"]),
        )
        with self.assertRaisesRegex(ValueError, "invalid judge"):
            await collector.collect([self.train], **kwargs)
        self.assertEqual(len(client.requests), 5)
        self.assertEqual(self.stage(directory, "report_utilities.jsonl"), [])
        collector.utility_judge = MockLLMClient(utility)
        result, = await collector.collect([self.train], **kwargs)
        self.assertEqual(len(client.requests), 5)
        expected = [2/3, -1/3 - 0.25, 0, 2/3, 0, -1/3]
        for sample, advantage in zip(result.samples, expected):
            self.assertAlmostEqual(sample.advantage, advantage)
        self.assertEqual(result.samples[1].metadata["finish_reason"], "length")

    async def test_all_zero_reward_group_produces_no_training_samples(self) -> None:
        def always_wrong(request: ChatRequest) -> list[str | Completion]:
            return ["wrong"] if request.messages[0]["content"] == ORCHESTRATOR else respond(request)

        for algo in ("handoff_grpo", "shared_grpo", "judge_gated_grpo"):
            collector = RolloutCollector(
                MockLLMClient(always_wrong), Evaluator("exact"), replace(self.config, algo=algo),
                base_model=BASE, utility_judge=MockLLMClient(utility),
            )
            result, = await collector.collect([self.train], step=1, worker_model=BASE,
                                              output_dir=self.output / algo, policy_id="base")
            self.assertEqual(result.signal_groups, 0)
            self.assertEqual(result.samples, [])

    async def test_adapter_swap_fair_pass1_zero_shot_and_prompt_guard(self) -> None:
        config = replace(self.config, algo="shared_grpo", max_train_prompt_tokens=2)
        client = MockLLMClient(respond, model=BASE)
        collector = RolloutCollector(client, Evaluator("exact"), config, base_model=BASE)
        adapter = WorkerAdapter(client, BASE)
        scorer = Evaluator("exact")
        evaluator = Pass1Evaluator(client, client, scorer, config.pass1, orchestrator_model=BASE)
        trainer = GRPOTrainer(config, model=BASE, output_dir=self.output, client=client,
                              collector=collector, evaluator=evaluator)
        trainer.adapter = adapter
        self.addAsyncCleanup(adapter.close)
        history = []
        await trainer._record_metrics([self.test], 0, "base", history)
        self.assertEqual(history, [{"step": 0, "test_pass_at_1": 0.0, "test_examples": 1}])
        rollouts = await collector.collect([self.train], step=1, worker_model=adapter.model,
                                           output_dir=self.output / "rollout", policy_id="base")
        samples, counts = encode_rollouts(rollouts, StubTokenizer(), config)
        self.assertEqual(samples, [])
        self.assertEqual(counts["skipped_long_prompt_samples"], 6)
        self.assertEqual(counts["skipped_long_worker_prompts"], 2)
        first = await adapter.swap(self.output / "first-adapter")
        second = await adapter.swap(self.output / "second-adapter")
        self.assertEqual(client.adapters, {second: str(self.output / "second-adapter")})
        self.assertEqual(client.adapter_events, [("load", first), ("unload", first), ("load", second)])
        before = len(client.requests)
        history.append({"step": config.eval_every, **counts})
        await trainer._record_metrics([self.test], config.eval_every, "second", history)
        self.assertEqual(history[-1]["test_pass_at_1"], 1.0)
        self.assertEqual([row["step"] for row in self.stage(self.output, "metrics.jsonl")], [0, 10])
        requests = client.requests[before:]
        self.assertEqual(len(requests), 3)
        for request in requests[:2]:
            self.assertEqual((request.model, request.temperature, request.n, request.max_tokens), (second, 0.0, 1, 7))
            self.assertIn(self.test.question, request.messages[1]["content"])
        self.assertEqual((requests[2].model, requests[2].temperature, requests[2].n), (BASE, 0.0, 1))
        self.assertTrue(all(self.test.question not in req.messages[1]["content"] for req in client.requests[3:8]))

        other = MockLLMClient(respond, model="external-default")
        transfer = Pass1Evaluator(client, other, scorer, config.pass1, orchestrator_model="other-orchestrator")
        directory = self.output / "transfer"
        before = len(client.requests)
        result = await transfer.run([self.test], worker_model=second, output_dir=directory, policy_id="second")
        self.assertEqual((result.examples, result.accuracy), (1, 1.0))
        self.assertEqual(len(client.requests) - before, 2)
        self.assertEqual([(request.model, request.n, request.temperature) for request in other.requests],
                         [("other-orchestrator", 1, 0.0)])
        self.assertEqual(await transfer.run(
            [self.test], worker_model="renamed", output_dir=directory, policy_id="second",
        ), result)
        self.assertEqual(len(other.requests), 1)
        self.assertEqual(len(client.requests) - before, 2)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            await transfer.run([self.test], worker_model="renamed", output_dir=directory, policy_id="different")
        await adapter.close()
        self.assertEqual(client.adapters, {})

    async def test_pass1_reuses_handoffs_and_answer_if_scoring_failed(self) -> None:
        client = MockLLMClient(respond)
        directory = self.output / "evaluation"
        bad_judge = MockLLMClient(lambda request: ["bad score"])
        evaluator = Pass1Evaluator(client, client, Evaluator("judge", bad_judge), self.config.pass1, orchestrator_model=BASE)
        with self.assertRaisesRegex(ValueError, "invalid judge"):
            await evaluator.run([self.test], worker_model=BASE, output_dir=directory, policy_id="base")
        self.assertEqual(len(client.requests), 3)
        judge = MockLLMClient(lambda request: ['{"correct":0}'])
        resumed = Pass1Evaluator(client, client, Evaluator("judge", judge), self.config.pass1, orchestrator_model=BASE)
        self.assertEqual((await resumed.run(
            [self.test], worker_model=BASE, output_dir=directory, policy_id="base",
        )).accuracy, 0.0)
        self.assertEqual(len(client.requests), 3)
        self.assertEqual(len(judge.requests), 1)
        self.assertEqual(self.stage(directory, "scores.jsonl")[0]["example_id"], "test")

    async def test_eval_cli_loads_only_selected_examples_and_routes_transfer(self) -> None:
        dataset = self.output / "examples.jsonl"
        dataset.write_text(
            json.dumps({"id": self.train.example_id}) + "\n" + json.dumps({
                "id": self.test.example_id, "question": self.test.question, "answer": self.test.answer,
                "documents": [doc.content for doc in self.test.documents],
            }) + "\n",
            encoding="utf-8",
        )
        ids = self.output / "ids.txt"
        ids.write_text("test\n", encoding="utf-8")
        adapter_dir = self.output / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"mock adapter")
        clients = {}

        class Client(MockLLMClient):
            def __init__(self, *, base_url: str, model: str, **kwargs: object) -> None:
                super().__init__(respond, model=model)
                clients[base_url] = self

            async def close(self) -> None:
                pass

        from scripts import eval_handoff as cli

        args = cli._parser().parse_args([
            "--dataset", "generic", "--input", str(dataset), "--test-ids", str(ids),
            "--output-dir", str(self.output / "cli"), "--model", BASE, "--agents", "2", "--eval-mode", "exact",
            "--adapter-path", str(adapter_dir), "--orchestrator-base-url", "http://other.example/v1",
            "--orchestrator-model", "other-orchestrator",
        ])
        with patch("handoff_rl.rl.cli.VLLMClient", Client), redirect_stdout(StringIO()) as output:
            await cli._run(args)
        self.assertEqual(json.loads(output.getvalue()), {"examples": 1, "correct": 1, "pass_at_1": 1.0})
        worker = clients["http://localhost:8000/v1"]
        other = clients["http://other.example/v1"]
        load, unload = worker.adapter_events
        self.assertEqual((load[0], unload[0], load[1]), ("load", "unload", unload[1]))
        self.assertEqual([request.model for request in worker.requests], [load[1], load[1]])
        self.assertEqual([request.model for request in other.requests], ["other-orchestrator"])

    def test_training_epoch_order_and_checkpoint_selection(self) -> None:
        config = replace(self.config, batch_size=1, gradient_accumulation_steps=2)
        examples = [example(key) for key in ("e", "a", "c")]
        first = training_batch(examples, 1, config)
        second = training_batch(examples, 2, config)
        self.assertEqual((len(first), len(second)), (2, 1))
        self.assertCountEqual(first + second, examples)
        self.assertEqual(training_batch(examples[::-1], 1, config), first)
        client = MockLLMClient(respond)
        collector = RolloutCollector(client, Evaluator("exact"), config, base_model=BASE)
        evaluator = Pass1Evaluator(client, client, Evaluator("exact"), config.pass1, orchestrator_model=BASE)
        trainer = GRPOTrainer(config, model=BASE, output_dir=self.output, client=client,
                              collector=collector, evaluator=evaluator)
        self.assertIsNone(trainer._resume_checkpoint(None))
        directories = [self.output / "adapters" / f"step_{step}" for step in ("9999", "10000")]
        for directory in directories:
            directory.mkdir(parents=True)
            (directory / "trainer_state.pt").touch()
        self.assertEqual(trainer._resume_checkpoint(self.output), directories[-1])
        self.assertEqual(trainer._resume_checkpoint(directories[-1] / "trainer_state.pt"), directories[-1])
        with self.assertRaisesRegex(ValueError, "use --resume-from"):
            trainer._resume_checkpoint(None)
        with self.assertRaisesRegex(ValueError, "latest checkpoint"):
            trainer._resume_checkpoint(directories[0])


class AdapterHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_vllm_runtime_adapter_endpoints_and_per_call_model_override(self) -> None:
        answer = SimpleNamespace(
            index=0, message=SimpleNamespace(content="test"), finish_reason="stop", logprobs=None,
        )
        create = AsyncMock(return_value=SimpleNamespace(choices=[answer], usage=None))
        post = AsyncMock(side_effect=["loaded", {"count": 5, "max_model_len": 99}, "unloaded"])
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), post=post)
        with patch.dict("sys.modules", {"openai": SimpleNamespace(AsyncOpenAI=lambda **kwargs: sdk)}):
            client = VLLMClient(base_url="http://vllm.example/v1/", api_key="EMPTY", model=BASE,
                                semaphore=asyncio.Semaphore(1))
        messages = [{"role": "user", "content": "test"}]
        await client.load_lora_adapter("worker", Path("/shared/adapter"))
        await client.complete(messages, max_tokens=3, model="worker")
        await client.complete(messages, max_tokens=4)
        await client.count_prompt(messages, model="worker")
        await client.unload_lora_adapter("worker")
        self.assertEqual([call.kwargs["model"] for call in create.await_args_list], ["worker", BASE])
        self.assertEqual([call.args[0] for call in post.await_args_list], [
            "http://vllm.example/v1/load_lora_adapter",
            "http://vllm.example/tokenize",
            "http://vllm.example/v1/unload_lora_adapter",
        ])
        self.assertEqual([call.kwargs["body"] for call in post.await_args_list], [
            {"lora_name": "worker", "lora_path": "/shared/adapter"},
            {"model": "worker", "messages": messages, "chat_template_kwargs": {"enable_thinking": False}},
            {"lora_name": "worker"},
        ])
