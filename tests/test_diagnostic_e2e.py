from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
import unittest
from unittest.mock import AsyncMock, Mock, patch

from handoff_rl.data.generic_jsonl import load_generic_jsonl
from handoff_rl.data.types import MultiDocExample
from handoff_rl.diagnostic.evaluator import Evaluator, exact_match, parse_judge_score
from handoff_rl.diagnostic.prompts import ORCHESTRATOR, WORKER
from handoff_rl.diagnostic.runner import CHECKPOINTS, DiagnosticRunner, RunConfig
from handoff_rl.llm.client import ChatRequest, Message, MockLLMClient, VLLMClient, strip_thinking


def _respond(request: ChatRequest) -> list[str]:
    system, user = (message["content"] for message in request.messages)
    mixed = "MIXED" in user
    never = "NEVER" in user
    if system == WORKER:
        alpha = "alpha evidence" in user
        if never:
            return ["missing"] * request.n
        if mixed and alpha:
            return ["missing"] if request.temperature == 0 else ["alpha kept", *(["missing"] * (request.n - 1))]
        return ["alpha kept" if alpha else "beta kept"] * request.n
    if system == ORCHESTRATOR:
        if "Worker 1 handoff" in user:
            correct = "alpha kept" in user and "beta kept" in user
        else:
            if "alpha evidence" not in user or "beta evidence" not in user:
                raise AssertionError("the raw arm must see all documents")
            correct = not never
        return ["solution" if correct else "wrong"]
    raise AssertionError(f"unexpected system prompt {system!r}")


class DiagnosticTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.output = root / "output"
        path = root / "examples.jsonl"
        rows = [
            {
                "id": kind.lower(),
                "question": kind,
                "answer": "Solution",
                "documents": ["alpha evidence", "beta evidence"],
                "instruction": "Give the exact result.",
                "prompt_template": "{docs}\n\n{instruction}\n{question}",
                "task": task,
                "level": level,
            }
            for kind, task, level in [("MIXED", "comparison", 2), ("ALWAYS", "comparison", 2), ("NEVER", "search", 1)]
        ]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.examples = load_generic_jsonl(path)
        self.config = RunConfig(agents=2, candidates=3, rounds=1, handoff_tokens=17, answer_tokens=40, seed=4)

    def rows(self, stage: int) -> dict[str, dict[str, Any]]:
        lines = (self.output / CHECKPOINTS[stage - 1]).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines]
        self.assertEqual(len({row["example_id"] for row in rows}), len(rows))
        return {row["example_id"]: row for row in rows}

    async def test_exact_diagnostic_end_to_end_and_zero_call_resume(self) -> None:
        client = MockLLMClient(_respond)
        progress = Mock()
        runner = DiagnosticRunner(client, Evaluator("exact"), self.config, self.output)
        summary = await runner.run(self.examples, on_example=progress)
        self.assertEqual(progress.call_count, 3)
        self.assertEqual(len(client.tokenize_requests), 3)
        self.assertEqual(len(client.requests), 27)
        default_workers = [
            request for request in client.requests
            if request.messages[0]["content"] == WORKER and request.temperature == 0
        ]
        resampled_workers = [request for request in client.requests if request.n == 3]
        self.assertEqual(len(default_workers), 6)
        self.assertEqual(len(resampled_workers), 6)
        for request in resampled_workers:
            baseline, = [default for default in default_workers if default.messages == request.messages]
            self.assertEqual(baseline.max_tokens, 17)
            self.assertEqual(baseline.n, 1)
            self.assertEqual(request.temperature, 0.9)
            self.assertEqual(request.max_tokens, 17)
            self.assertIsNotNone(request.seed)
            evidence = request.messages[1]["content"]
            self.assertIn("Give the exact result.", evidence)
            self.assertNotEqual("alpha evidence" in evidence, "beta evidence" in evidence)
        for stage in range(1, 6):
            self.assertEqual(set(self.rows(stage)), {"mixed", "always", "never"})
        self.assertEqual(len(self.rows(1)["mixed"]["handoffs"]), 2)
        self.assertEqual(self.rows(1)["mixed"]["worker_documents"], [["1"], ["2"]])
        raw = self.rows(2)["mixed"]
        self.assertEqual(raw["input_tokens"], raw["answer_usage"]["prompt_tokens"])
        self.assertGreater(raw["input_chars"], raw["input_tokens"])
        self.assertEqual(raw["answer"], "solution")
        self.assertTrue(all(len(result["choices"]) == 3 for result in self.rows(3)["mixed"]["handoffs"]))
        self.assertEqual(len(self.rows(4)["mixed"]["teams"]), 3)
        mixed = self.rows(5)["mixed"]
        self.assertEqual(sorted(mixed["pairing_scores"]), [0, 0, 1])
        self.assertEqual(mixed["candidate_values"][0], [1.0, 0.0, 0.0])
        self.assertTrue(mixed["example_has_signal"])
        self.assertEqual(mixed["agent_has_signal"], [True, True])
        self.assertFalse(self.rows(5)["always"]["example_has_signal"])
        self.assertEqual(self.rows(5)["never"]["agent_has_signal"], [False, False])
        overall = summary["overall"]
        self.assertAlmostEqual(overall["default_accuracy"], 1 / 3)
        self.assertAlmostEqual(overall["raw_dump_accuracy"], 2 / 3)
        self.assertAlmostEqual(overall["oracle_accuracy"], 2 / 3)
        self.assertAlmostEqual(overall["handoff_gap"], 1 / 3)
        self.assertAlmostEqual(overall["example_signal_yield"], 1 / 3)
        self.assertAlmostEqual(overall["agent_signal_yield"], 1 / 3)
        self.assertEqual(summary["by_task"]["comparison"]["oracle_accuracy"], 1)
        self.assertEqual(summary["by_level"]["1"]["default_accuracy"], 0)
        self.assertEqual(json.loads((self.output / "summary.json").read_text()), summary)
        self.assertIn("| Level · 2 |", (self.output / "summary.md").read_text(encoding="utf-8"))

        resumed = MockLLMClient(self.unexpected_request)
        cached = DiagnosticRunner(resumed, Evaluator("exact"), self.config, self.output)
        self.assertEqual(await cached.run(self.examples), summary)
        self.assertEqual(resumed.tokenize_requests, [])
        subset = await cached.run(self.examples[:1])
        self.assertEqual(subset["overall"]["examples"], 1)
        self.assertEqual(subset["overall"]["default_accuracy"], 0)
        self.assertEqual(len(self.rows(5)), 3)

    async def test_failed_judge_stage_resumes_and_repairs_torn_checkpoint(self) -> None:
        client = MockLLMClient(_respond)
        bad_judge = MockLLMClient(lambda request: ['{"correct":'])
        example = self.examples[:1]
        runner = DiagnosticRunner(client, Evaluator("judge", bad_judge, score_100=True), self.config, self.output)
        with self.assertRaisesRegex(ValueError, "invalid judge score"):
            await runner.run(example)
        for stage in range(1, 5):
            self.assertEqual(set(self.rows(stage)), {"mixed"})
        self.assertEqual(self.rows(5), {})
        with (self.output / CHECKPOINTS[4]).open("ab") as sink:
            sink.write(b'{"example_id":"\xe4')

        async def judge(request: ChatRequest) -> list[str]:
            await asyncio.sleep(0)
            payload = json.loads(request.messages[1]["content"])
            correct = int(payload["prediction"] == "solution")
            self.assertEqual(payload["reference"], "Solution")
            self.assertIn("MIXED", payload["task"])
            self.assertNotIn("alpha evidence", payload["task"])
            return [json.dumps({"correct": correct, "score_100": 100 if correct else 15})]

        resumed = MockLLMClient(self.unexpected_request)
        good_judge = MockLLMClient(judge)
        runner = DiagnosticRunner(resumed, Evaluator("judge", good_judge, score_100=True), self.config, self.output)
        summary = await runner.run(example)
        self.assertEqual(len(good_judge.requests), 5)
        self.assertEqual(resumed.tokenize_requests, [])
        self.assertEqual(resumed.requests, [])
        self.assertEqual(summary["overall"]["oracle_accuracy"], 1)
        evaluation = self.rows(5)["mixed"]
        self.assertEqual(evaluation["scores_100"]["default"], 15)
        self.assertEqual(evaluation["scores_100"]["raw_dump"], 100)
        self.assertEqual(sorted(evaluation["scores_100"]["pairings"]), [15, 15, 100])

    async def test_raw_context_overflow_records_zero_and_continues_handoff(self) -> None:
        mock = MockLLMClient(_respond, context_limit=45)
        runner = DiagnosticRunner(mock, Evaluator("exact"), self.config, self.output)
        summary = await runner.run(self.examples[:1])
        self.assertEqual(len(mock.tokenize_requests), 1)
        self.assertTrue(self.rows(2)["mixed"]["overflow"])
        self.assertEqual(self.rows(2)["mixed"]["answer"], "")
        self.assertTrue(self.rows(5)["mixed"]["raw_overflow"])
        self.assertEqual(self.rows(5)["mixed"]["raw_dump_score"], 0)
        self.assertEqual(self.rows(5)["mixed"]["oracle_score"], 1)
        self.assertEqual(summary["overall"]["raw_overflow_rate"], 1.0)
        self.assertEqual(summary["overall"]["oracle_accuracy"], 1.0)

    async def test_checkpoint_settings_and_frozen_input_checks(self) -> None:
        client = MockLLMClient(_respond)
        runner = DiagnosticRunner(client, Evaluator("exact"), self.config, self.output)
        await runner.run(self.examples[:1])
        untouched = MockLLMClient(self.unexpected_request)
        different = DiagnosticRunner(untouched, Evaluator("exact"), replace(self.config, rounds=2), self.output)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            await different.run(self.examples[:1])
        same = DiagnosticRunner(untouched, Evaluator("exact"), self.config, self.output)
        changed: MultiDocExample = replace(self.examples[0], documents=self.examples[0].documents[:1])
        with self.assertRaisesRegex(ValueError, "dataset changed"):
            await same.run([changed])
        with self.assertRaisesRegex(ValueError, "unique example IDs"):
            await same.run([self.examples[0]] * 2)
        self.assertEqual(untouched.tokenize_requests, [])

    @staticmethod
    def unexpected_request(request: ChatRequest) -> list[str]:
        raise AssertionError(f"unexpected request {request}")


class EvaluationTests(unittest.TestCase):
    def test_exact_mode(self) -> None:
        self.assertEqual(exact_match("  CAFE\u0301  Fees ", "café fees"), 1)
        self.assertEqual(exact_match("120", "20"), 0)
        self.assertEqual(exact_match('{"b":2,"a":[1,2]}', {"a": [1, 2], "b": 2}), 1)
        self.assertEqual(exact_match("[2,1]", [1, 2]), 0)
        self.assertEqual(exact_match("true", 1), 0)

    def test_judge_score_validation_and_thinking_tags(self) -> None:
        self.assertEqual(parse_judge_score('{"correct": 1}').correct, 1)
        self.assertEqual(parse_judge_score('```json\n{"correct": 0, "score_100": 30}\n```', True).score_100, 30)
        for text in ('{"correct": 2}', '{"correct": true}', '{"correct": 1}', '{"correct": 1, "score_100": 101}'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "invalid judge score"):
                parse_judge_score(text, True)
        self.assertEqual(strip_thinking("<think>step 1\nstep 2</think> result"), "result")
        self.assertEqual(strip_thinking("continuation</think> result"), "result")
        self.assertEqual(strip_thinking("<think>unfinished"), "")
        self.assertEqual(strip_thinking(" result "), "result")


class ClientContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_vllm_adapter_batches_and_counts_without_network(self) -> None:
        def choice(index: int, text: str) -> SimpleNamespace:
            return SimpleNamespace(
                index=index, message=SimpleNamespace(content=text), finish_reason="stop",
                logprobs=SimpleNamespace(content=[None] * (index + 1)),
            )

        response = SimpleNamespace(
            choices=[choice(1, "<think>internal</think> second"), choice(0, "first")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3),
        )
        create = AsyncMock(return_value=response)
        post = AsyncMock(return_value={"count": 10, "max_model_len": 512})
        sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)), post=post, close=AsyncMock())
        constructor = Mock(return_value=sdk)
        with patch.dict("sys.modules", {"openai": SimpleNamespace(AsyncOpenAI=constructor)}):
            client = VLLMClient(
                base_url="http://example.test/v1/", model="model", api_key="EMPTY",
                semaphore=asyncio.Semaphore(1), retries=4, strip_thinking_tags=True,
            )
        messages: list[Message] = [{"role": "user", "content": "evidence"}]
        result = await client.complete(messages, max_tokens=7, temperature=0.9, n=2, seed=9)
        usage = await client.count_prompt(messages)
        await client.close()
        self.assertEqual(constructor.call_args.kwargs["max_retries"], 4)
        create.assert_awaited_once_with(
            model="model", messages=messages, max_tokens=7, temperature=0.9, n=2, seed=9, logprobs=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_logprobs": 0},
        )
        self.assertEqual([choice.text for choice in result.choices], ["first", "second"])
        self.assertEqual([choice.tokens for choice in result.choices], [1, 2])
        self.assertEqual(result.completion_tokens, 3)
        post.assert_awaited_once_with(
            "http://example.test/tokenize", cast_to=object,
            body={"model": "model", "messages": messages, "chat_template_kwargs": {"enable_thinking": False}},
        )
        self.assertEqual((usage.tokens, usage.context_limit), (10, 512))
        sdk.close.assert_awaited_once()
