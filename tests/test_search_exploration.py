from __future__ import annotations

import io
import json
import unittest
from collections import Counter
from contextlib import AsyncExitStack, redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from scripts import explore_search, prepare_2wiki_search, train_rl

from handoff_rl.data.generic_jsonl import load_generic_jsonl, read_jsonl
from handoff_rl.diagnostic.evaluator import Evaluator
from handoff_rl.diagnostic.runner import DiagnosticRunner, RunConfig
from handoff_rl.llm.client import ChatRequest, MockLLMClient
from handoff_rl.rl.cli import make_clients
from handoff_rl.rl.config import RLConfig
from handoff_rl.rl.eval_pass1 import Pass1Evaluator
from handoff_rl.rl.rollout import RolloutCollector
from handoff_rl.rl.trainer import GRPOTrainer
from handoff_rl.search import (
    BM25Retriever, ExploreConfig, SearchDocument, SearchExplorer, convert_2wiki_row, extract_2wiki_corpus,
    extract_search_query, load_corpus_jsonl, parse_subtasks, stratified_sample, write_corpus_jsonl,
)


class BM25Tests(unittest.TestCase):
    def test_python_ranking_oov_empty_and_index_roundtrip(self) -> None:
        corpus = [
            SearchDocument("low", "Astronomy", "saturn and the gas giants in the solar system"),
            SearchDocument("high", "Saturn", "Saturn has rings"),
            SearchDocument("other", "Kitchen", "Cook dinner"),
        ]
        retriever = BM25Retriever(corpus, backend="python")
        hits = retriever.search("the SATURN!")
        self.assertEqual([hit.doc_id for hit in hits], ["high", "low"])
        self.assertGreater(hits[0].score, hits[1].score)
        self.assertEqual(retriever.search("Saturn", top_k=1), hits[:1])
        self.assertEqual(retriever.search("Saturn", top_k=0), [])
        for query in ("", "the and by", "???", "zzzz"):
            with self.subTest(query=query):
                self.assertEqual(retriever.search(query), [])
        self.assertEqual(BM25Retriever([], backend="python").search("Saturn"), [])
        with TemporaryDirectory() as directory:
            index = Path(directory)
            retriever.save(index)
            retriever.save(index)
            restored = BM25Retriever.load(index)
            self.assertEqual(restored.settings, retriever.settings)
            self.assertEqual(restored.search("saturn"), hits)
            other_corpus = index / "other.jsonl"
            write_corpus_jsonl(other_corpus, [replace(corpus[0], text="changed"), *corpus[1:]])
            with self.assertRaisesRegex(ValueError, "corpus does not match"):
                BM25Retriever.load(index, other_corpus)

    def test_native_retrieve_works_with_or_without_vocab_dict(self) -> None:
        class Native:
            def retrieve(
                self, tokens: list[list[str]], *, k: int, show_progress: bool,
            ) -> tuple[list[list[int]], list[list[float]]]:
                self.tokens = tokens
                return [[0]], [[1.0]]

        retriever = BM25Retriever([SearchDocument("planet", "Saturn", "rings")], backend="python")
        native = Native()
        retriever.backend = "bm25s"
        retriever._native = native
        self.assertEqual(retriever.search("Saturn")[0].doc_id, "planet")
        self.assertEqual(native.tokens, [["saturn"]])
        native.vocab_dict = {"saturn": 0}
        self.assertEqual(retriever.search("unknown"), [])
        self.assertEqual(native.tokens, [["saturn"]])


class CorpusTests(unittest.TestCase):
    def test_convert_and_extract_both_2wiki_schemas(self) -> None:
        framolfese = {
            "id": "frame", "question": " Which? ", "answer": " Yes ", "type": "bridge_comparison",
            "context": {"title": [" Alpha ", "Beta"], "sentences": [[" Paragraph one. ", "", "Two."], ["Beta."]]},
            "supporting_facts": {"title": [" Alpha ", "Alpha", "Beta"], "sent_id": [0, 1, 0]},
        }
        xanhho = {
            "_id": "xanh", "question": "Which?", "answer": "No", "type": "comparison",
            "context": [["Alpha", ["Paragraph one.", "Two."]], ["Alpha", ["Different passage."]]],
            "supporting_facts": [["Alpha", 0]],
        }
        first, second = convert_2wiki_row(framolfese), convert_2wiki_row(xanhho)
        self.assertEqual((first["example_id"], first["question"], first["answer"]), ("frame", "Which?", "Yes"))
        self.assertEqual((first["task"], first["level"]), ("2wiki_bridge_comparison", 4))
        self.assertEqual(first["metadata"]["gold_titles"], ["Alpha", "Beta"])
        self.assertEqual((second["example_id"], second["task"], second["level"]), ("xanh", "2wiki_comparison", 2))
        self.assertEqual(second["metadata"]["gold_titles"], ["Alpha"])
        self.assertEqual(convert_2wiki_row({**xanhho, "_id": "", "supporting_facts": "[]"}, 7)["example_id"], "2wiki_7")
        self.assertEqual(extract_2wiki_corpus([framolfese, xanhho, {
            **xanhho, "context": json.dumps(xanhho["context"]),
        }]), [
            SearchDocument("wiki_1", "Alpha", "Paragraph one. Two."),
            SearchDocument("wiki_2", "Beta", "Beta."),
            SearchDocument("wiki_3", "Alpha", "Different passage."),
        ])

    def test_stratified_sampling_balances_tasks_and_redistributes_small_strata(self) -> None:
        rows = [
            {"example_id": f"{task}_{i}", "task": task}
            for task, size in (("comparison", 9), ("inference", 2), ("composition", 4), ("compositional", 5))
            for i in range(size)
        ]
        result = stratified_sample(rows, 8, 42)
        self.assertEqual(result, stratified_sample(rows, 8, 42))
        self.assertEqual(len({row["example_id"] for row in result}), 8)
        counts = Counter(row["task"] for row in result)
        self.assertEqual((counts["comparison"], counts["inference"], counts["composition"] + counts["compositional"]),
                         (3, 2, 3))
        self.assertEqual(len(stratified_sample(rows, 99, 42)), len(rows))
        self.assertEqual(stratified_sample(rows, 0, 42), [])
        with self.assertRaises(ValueError):
            stratified_sample(rows, -1, 42)

    def test_prepare_falls_back_to_validation_and_keeps_diagnostic_subset(self) -> None:
        def row(split: str, index: int) -> dict:
            return {
                "id": f"{split}_{index}", "question": "Which film?", "answer": "Film" if split != "test" else "",
                "type": ("comparison", "inference")[index % 2], "context": [[split, [split]]],
            }

        dataset = {split: [row(split, index) for index in range(size)]
                   for split, size in (("train", 2010), ("validation", 520), ("test", 1))}
        load = Mock(side_effect=[ValueError("unavailable"), dataset])
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch.dict(
            "sys.modules", {"datasets": SimpleNamespace(load_dataset=load)},
        ):
            output = Path(directory)
            with patch("sys.argv", ["prepare", "--output-dir", directory, "--skip-index"]):
                prepare_2wiki_search.main()
            self.assertFalse((output / "bm25_index").exists())
            self.assertEqual([doc.title for doc in load_corpus_jsonl(output / "corpus.jsonl")], list(dataset))
            self.assertEqual([call.args[0] for call in load.call_args_list],
                             ["framolfese/2WikiMultihopQA", "xanhho/2WikiMultihopQA"])
            sets = {label: [item for _, item in read_jsonl(output / f"queries_{label}.jsonl")]
                    for label in ("train_2000", "test_500", "diag_200", "rl_2500")}
            self.assertEqual([len(rows) for rows in sets.values()], [2000, 500, 200, 2500])
            self.assertEqual(sets["train_2000"] + sets["test_500"], sets["rl_2500"])
            self.assertTrue({item["example_id"] for item in sets["diag_200"]} <=
                            {item["example_id"] for item in sets["test_500"]})
            self.assertTrue(all(row["example_id"].startswith("validation_") for row in sets["test_500"]))
            load.side_effect = None
            load.return_value = dataset
            with patch("sys.argv", ["prepare", "--output-dir", directory, "--dataset-name", "custom", "--backend", "python"]):
                prepare_2wiki_search.main()
            self.assertEqual(load.call_args.args, ("custom",))
            self.assertEqual(BM25Retriever.load(output / "bm25_index").search("test")[0].title, "test")


class ParserTests(unittest.TestCase):
    def test_parse_subtasks(self) -> None:
        for text in (
            '<think>discard this</think>\n```json\n{"subtasks": ["  First  hop ", "Second hop"]}\n```',
            'Here is the decomposition:\n```json\n{"subtasks": ["First hop", "Second hop"]}\n```\nDone.',
            'Decomposition: {"subtasks": ["First hop", "Second hop"]}',
            '```["First hop", null, "SECOND hop", " second hop ", " Third hop"]```',
            'Plan:\n1.  \n2. First hop\n- Second hop\n3) Third hop',
        ):
            with self.subTest(text=text):
                items, clean = parse_subtasks(text, "What happened?", 2)
                self.assertEqual([item.casefold() for item in items], ["first hop", "second hop"])
                self.assertTrue(clean)
        text = '{"subtasks": ["First hop", " first hop ", "", 42]}'
        items, clean = parse_subtasks(text, "What happened?", 12)
        self.assertFalse(clean)
        self.assertEqual(items[0], "First hop")
        self.assertTrue(all("What happened?" in item for item in items[1:]))
        self.assertEqual(len(set(items)), 12)
        self.assertEqual(parse_subtasks(text, "What happened?", 12), (items, clean))

    def test_extract_search_query_with_thinking_and_stop(self) -> None:
        for text in (
            "<search> Alice\n  Alder </search>",
            "<search> Alice Alder",
            "<think>draft <search>discard</search></think>\n<search>Alice Alder",
            "reasoning without opener</think><search>Alice Alder</search>",
            "<think>reasoning\n<search>Alice Alder",
            "<search>Alice Alder</search><think>unfinished",
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_search_query(text), "Alice Alder")
        for text in ("<done/>", "<search>  \n</search>", "<think><search>hidden</search></think>", "<think>unfinished"):
            with self.subTest(text=text):
                self.assertIsNone(extract_search_query(text))

    def test_config_rejects_nonpositive_budgets(self) -> None:
        for name in ("agents", "max_turns", "top_k", "max_chars_per_hit", "plan_tokens", "step_tokens"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "positive"):
                ExploreConfig(**{name: 0})


class ExplorerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        self.corpus = [
            SearchDocument("film_a", "Film A", "Amber is directed by Alice Alder."),
            SearchDocument("film_b", "Film B", "Cobalt is directed by Bruno Birch."),
            SearchDocument("dir_a", "Director A", "Alice Alder was born in 1970."),
            SearchDocument("dir_b", "Director B", "Bruno Birch was born in 1980."),
        ]
        self.retriever = BM25Retriever(self.corpus, backend="python")
        self.config = ExploreConfig(agents=2, top_k=1, max_chars_per_hit=45, worker_thinking=True)
        self.question = "Which was directed by the older director, Film A or Film B?"
        self.queries = [
            {"example_id": "compare", "question": self.question, "answer": "Film A", "task": "comparison",
             "level": 4, "instruction": "Give the film title.",
             "metadata": {"gold_titles": [" director a ", "DIRECTOR B", "Director A"], "source": "test"}},
            {"id": "single", "question": "Alice Alder born", "answer": "1970", "type": "inference",
             "metadata": {"gold_titles": ["Director A", "Missing"]}},
            {"id": "solo", "question": "Look up both directors.", "answer": "Alice and Bruno", "type": "inference",
             "metadata": {"gold_titles": ["Director A", "DIRECTOR B", "Missing"]}},
            {"id": "unlabeled", "question": "Query without gold titles", "answer": "unknown", "type": "inference"},
        ]

    def _plan(self, request: ChatRequest) -> list[str]:
        self.assertIn('{"subtasks": [...]}', request.messages[0]["content"])
        self.assertEqual((request.model, request.max_tokens, request.temperature, request.stop),
                         ("planner", self.config.plan_tokens, 0.0, None))
        question = request.messages[-1]["content"]
        if question == self.question:
            return ['<think>PLAN ANALYSIS</think>\n```json\n{"subtasks":["Trace Film A","Trace Film B"]}\n```']
        if question == "Look up both directors.":
            return ['{"subtasks":["Compare both directors", "Find other sources"]}']
        return ["1. Search for a nonexistent term"]

    def _search(self, request: ChatRequest) -> list[str]:
        self.assertEqual((request.model, request.stop, request.max_tokens, request.temperature),
                         ("worker", ("</search>",), self.config.step_tokens, 0.0))
        assignment = request.messages[1]["content"].split("Assigned Sub-task: ")[1]
        if assignment == "Compare both directors":
            if len(request.messages) == 2:
                return ["<search>Alice Alder born</search>"]
            if len(request.messages) == 4:
                return ["<search>Bruno Birch born"]
        if assignment not in ("Trace Film A", "Trace Film B"):
            return ["<think>WORKER ANALYSIS</think><done/>"]
        is_a = assignment == "Trace Film A"
        film_query = "Film A amber" if is_a else "Film B cobalt"
        director = "Alice Alder" if is_a else "Bruno Birch"
        if len(request.messages) == 2:
            return [f"<think>WORKER ANALYSIS</think><search>{film_query}</search> discarded"]
        if len(request.messages) == 4:
            self.assertEqual(request.messages[2], {"role": "assistant", "content": f"<search>{film_query}</search>"})
            self.assertEqual(request.messages[3]["role"], "user")
            self.assertIn(director, request.messages[3]["content"])
            self.assertTrue(request.messages[3]["content"].startswith("<information>\n"))
            return [f"<search>{director}\nborn"]
        self.assertIn(f"Title: Director {'A' if is_a else 'B'}", request.messages[-1]["content"])
        return ["<done/>"]

    @staticmethod
    def _unexpected(request: ChatRequest) -> list[str]:
        raise AssertionError(f"Unexpected request to {request.model}")

    async def test_freeze_resume_gold_metrics_and_heterogeneous_diagnostic(self) -> None:
        worker = MockLLMClient(self._search, model="worker")
        planner = MockLLMClient(self._plan, model="planner")
        explorer = SearchExplorer(worker, self.retriever, self.config, self.output, orchestrator_client=planner)
        summary = await explorer.run(self.queries)
        self.assertEqual(len(planner.requests), 4)
        self.assertEqual(len(worker.requests), 14)
        self.assertEqual(len(worker.requests[0].messages), 2)
        frozen_path = self.output / "frozen_examples.jsonl"
        original = frozen_path.read_bytes()
        comparison, fallback, _, unlabeled = [row for _, row in read_jsonl(frozen_path)]
        metadata = comparison["metadata"]
        self.assertEqual(metadata["source"], "test")
        self.assertEqual(metadata["subtasks"], ["Trace Film A", "Trace Film B"])
        self.assertTrue(metadata["plan_parsed_cleanly"])
        self.assertEqual(metadata["search_calls"], 4)
        self.assertEqual(metadata["fallback_calls"], 0)
        self.assertEqual(metadata["worker_hit_titles"], [["Film A", "Director A"], ["Film B", "Director B"]])
        self.assertEqual(metadata["trace_chars"], sum(len(doc["content"]) for doc in comparison["documents"]))
        self.assertEqual(comparison["documents"][0]["content"], (
            "Assigned Sub-task: Trace Film A\n\n"
            "[Turn 1] Search Query: Film A amber\n[Turn 1] Retrieved Wikipedia Passages:\n"
            "[Result 1] Title: Film A\nAmber is directed by Alice Alder.\n\n"
            "[Turn 2] Search Query: Alice Alder born\n[Turn 2] Retrieved Wikipedia Passages:\n"
            "[Result 1] Title: Director A\nAlice Alder was born in 1970."
        ))
        self.assertFalse(fallback["metadata"]["plan_parsed_cleanly"])
        self.assertEqual(fallback["metadata"]["fallback_calls"], 2)
        self.assertEqual(fallback["metadata"]["worker_hit_titles"], [[], ["Director A"]])
        self.assertNotIn("gold_titles", unlabeled["metadata"])
        traces = {row["example_id"]: row for _, row in read_jsonl(self.output / "02_worker_traces.jsonl")}
        self.assertEqual(traces["compare"]["workers"][0][1]["hit_doc_ids"], ["dir_a"])
        self.assertEqual(traces["single"]["workers"][0], [{
            "turn": 1, "query": "Search for a nonexistent term", "fallback": True,
            "hit_doc_ids": [], "hit_titles": [], "formatted_hits": "No matching documents found.",
        }])
        overall = summary["overall"]
        self.assertEqual(overall["gold_evaluated_examples"], 3)
        self.assertEqual(overall["any_gold_hit_rate"], 1)
        self.assertAlmostEqual(overall["all_gold_hit_rate"], 1 / 3)
        self.assertEqual(overall["multi_worker_gold_split_rate"], 0.5)
        self.assertEqual(overall["plan_clean_parse_rate"], 0.5)
        self.assertEqual(overall["avg_search_calls_per_example"], 11 / 4)
        self.assertEqual(overall["avg_search_calls_per_worker"], 11 / 8)
        self.assertEqual(overall["avg_total_trace_chars_per_example"], overall["avg_trace_chars_per_worker"] * 2)
        self.assertGreater(overall["wall_clock_seconds"], 0)
        self.assertEqual(overall["newly_explored_wall_clock_seconds"], overall["wall_clock_seconds"])
        self.assertEqual(overall["seconds_per_example"], overall["wall_clock_seconds"] / 4)
        self.assertEqual(summary["by_task"]["comparison"]["multi_worker_gold_split_rate"], 1)
        self.assertEqual(summary["by_task"]["inference"]["multi_worker_gold_split_rate"], 0)
        self.assertEqual(json.loads((self.output / "exploration_summary.json").read_text()), summary)
        self.assertIn("| Task · comparison |", (self.output / "exploration_summary.md").read_text())

        forbidden = MockLLMClient(self._unexpected)
        resumed = SearchExplorer(forbidden, self.retriever, self.config, self.output)
        with patch.object(self.retriever, "search", side_effect=AssertionError("Unexpected repeat search")):
            cached = await resumed.run(self.queries)
        for group in [cached["overall"], *cached["by_task"].values()]:
            self.assertEqual(group["newly_explored_wall_clock_seconds"], 0)
        self.assertEqual(cached["overall"]["wall_clock_seconds"], overall["wall_clock_seconds"])
        self.assertEqual(frozen_path.read_bytes(), original)
        self.assertEqual(forbidden.requests, [])

        examples = load_generic_jsonl(frozen_path)
        self.assertEqual(examples[0].documents[0].doc_id, "worker_1")
        self.assertEqual(examples[0].instruction, "Give the film title.")
        self.assertEqual(examples[0].level, 4)

        def handoff(request: ChatRequest) -> list[str]:
            self.assertEqual(request.model, "handoff-model")
            passage = request.messages[-1]["content"]
            self.assertIn("Retrieved Wikipedia Passages", passage)
            detail = "Alice Alder 1970" if "Title: Film A" in passage else "Bruno Birch 1980"
            return [f"<think>PRIVATE REASONING</think>{detail}"] * request.n

        def synthesize(request: ChatRequest) -> list[str]:
            self.assertEqual(request.model, "synthesis-model")
            evidence = request.messages[-1]["content"]
            self.assertNotIn("PRIVATE REASONING", evidence)
            self.assertRegex(evidence, r"(?s)Alice Alder.*1970")
            self.assertRegex(evidence, r"(?s)Bruno Birch.*1980")
            return ["Film A"]

        diagnostic_worker = MockLLMClient(handoff, model="handoff-model")
        diagnostic_orchestrator = MockLLMClient(synthesize, model="synthesis-model")
        runner = DiagnosticRunner(
            diagnostic_worker, Evaluator("exact"), RunConfig(agents=2, candidates=2, rounds=1),
            self.output / "diagnostic", orchestrator=diagnostic_orchestrator, worker_thinking=True,
        )
        result = await runner.run(examples[:1])
        self.assertEqual(result["overall"]["default_accuracy"], 1)
        self.assertEqual(result["overall"]["raw_dump_accuracy"], 1)
        self.assertEqual(result["overall"]["oracle_accuracy"], 1)
        self.assertEqual(len(diagnostic_orchestrator.tokenize_requests), 1)
        self.assertEqual(diagnostic_worker.tokenize_requests, [])
        self.assertEqual([request.n for request in diagnostic_worker.requests], [1, 1, 2, 2])

    async def test_worker_failure_resumes_plan_and_validates_checkpoints(self) -> None:
        async def fail(request: ChatRequest) -> list[str]:
            raise RuntimeError("worker unavailable")

        planner = MockLLMClient(self._plan, model="planner")
        runner = SearchExplorer(MockLLMClient(fail), self.retriever, self.config, self.output,
                                orchestrator_client=planner)
        with self.assertRaisesRegex(RuntimeError, "worker unavailable"):
            await runner.run(self.queries[:1])
        plans = self.output / "01_subtask_plans.jsonl"
        plan_before = plans.read_bytes()
        self.assertTrue(plan_before)
        with (self.output / "02_worker_traces.jsonl").open("ab") as sink:
            sink.write(b'{"example_id":')

        forbidden = MockLLMClient(self._unexpected)
        worker = MockLLMClient(self._search, model="worker")
        runner = SearchExplorer(worker, self.retriever, self.config, self.output, orchestrator_client=forbidden)
        result = await runner.run(self.queries[:1])
        self.assertEqual(plans.read_bytes(), plan_before)
        self.assertEqual(len(worker.requests), 6)
        self.assertGreater(result["overall"]["wall_clock_seconds"], result["overall"]["newly_explored_wall_clock_seconds"])
        with self.assertRaisesRegex(ValueError, "dataset changed"):
            await runner.run([{**self.queries[0], "metadata": {}}])
        changed = SearchExplorer(forbidden, self.retriever, replace(self.config, top_k=2), self.output)
        with self.assertRaisesRegex(ValueError, "settings changed"):
            await changed.run(self.queries[:1])

    async def test_explore_cli_loads_query_only_rows_builds_and_reuses_index(self) -> None:
        corpus_path = self.output / "corpus.jsonl"
        write_corpus_jsonl(corpus_path, self.corpus)
        queries = self.output / "queries.jsonl"
        queries.write_text(json.dumps(self.queries[0]) + "\n", encoding="utf-8")
        args = explore_search._parser().parse_args([
            "--queries", str(queries), "--corpus", str(corpus_path), "--index-dir", str(self.output / "index"),
            "--output-dir", str(self.output / "run"), "--backend", "python", "--agents", "2", "--top-k", "1",
            "--max-chars-per-hit", "45", "--worker-thinking", "--model", "worker", "--orchestrator-model", "planner",
            "--orchestrator-base-url", "http://planner.test/v1", "--no-orchestrator-disable-thinking", "--concurrency", "2",
        ])

        def client(**kwargs: object) -> MockLLMClient:
            model = kwargs["model"]
            self.assertIs(kwargs["disable_thinking"], False)
            instance = MockLLMClient(self._plan if model == "planner" else self._search, model=str(model))
            instance.close = AsyncMock()
            return instance

        with patch.object(explore_search, "VLLMClient", side_effect=client) as factory, redirect_stdout(io.StringIO()) as log:
            await explore_search._run(args)
        self.assertEqual(factory.call_args_list[1].kwargs["base_url"], "http://planner.test/v1")
        self.assertIn("exploration_summary.json", log.getvalue())
        self.assertTrue((args.index_dir / "metadata.json").exists())
        args.corpus = None
        self.assertEqual(explore_search._retriever(args).search("Alice Alder born")[0].doc_id, "dir_a")
        self.assertEqual(load_generic_jsonl(args.output_dir / "frozen_examples.jsonl")[0].example_id, "compare")


class RLWiringTests(unittest.IsolatedAsyncioTestCase):
    async def test_make_clients_and_trainer_keep_worker_model_separate(self) -> None:
        args = train_rl._parser().parse_args([
            "--input", "rows.jsonl", "--output-dir", "training", "--test-limit", "1", "--eval-mode", "exact",
            "--base-url", "http://worker.test/v1/", "--model", "worker-base", "--worker-thinking",
            "--orchestrator-base-url", "http://planner.test/v1/", "--orchestrator-model", "planner-base",
            "--api-key", "mock-worker-key", "--orchestrator-api-key", "mock-planner-key",
        ])
        worker = MockLLMClient(lambda _: [], model=args.model)
        orchestrator = MockLLMClient(lambda _: [], model=args.orchestrator_model)
        worker.close = AsyncMock()
        orchestrator.close = AsyncMock()
        with patch("handoff_rl.rl.cli.VLLMClient", side_effect=[worker, orchestrator]) as create:
            async with AsyncExitStack() as stack:
                worker_client, planner_client, scorer, judge, base, settings = make_clients(args, stack)
                self.assertIs(worker_client, worker)
                self.assertIs(planner_client, orchestrator)
                self.assertIsNone(judge)
                self.assertEqual(base, args.orchestrator_model)
                calls = [call.kwargs for call in create.call_args_list]
                self.assertEqual([call["base_url"] for call in calls], ["http://worker.test/v1", "http://planner.test/v1"])
                self.assertEqual([call["model"] for call in calls], [args.model, args.orchestrator_model])
                self.assertEqual([call["disable_thinking"] for call in calls], [False, True])
                self.assertIs(calls[0]["semaphore"], calls[1]["semaphore"])
                self.assertFalse(settings["worker"]["disable_thinking"])
                config = RLConfig(worker_thinking=True)
                collector = RolloutCollector(worker_client, scorer, config, base_model=base, orchestrator=planner_client)
                evaluator = Pass1Evaluator(worker_client, planner_client, scorer, config.pass1, orchestrator_model=base)
                trainer = GRPOTrainer(config, model=args.model, output_dir=args.output_dir,
                                      client=worker_client, collector=collector, evaluator=evaluator)
                self.assertIs(trainer.adapter.client, worker)
                self.assertEqual(trainer.adapter.base_model, args.model)
                self.assertEqual(trainer.adapter.model, args.model)
                self.assertEqual(trainer.collector.base_model, args.orchestrator_model)
        worker.close.assert_awaited_once()
        orchestrator.close.assert_awaited_once()
