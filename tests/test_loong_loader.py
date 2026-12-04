import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from handoff_rl.data.generic_jsonl import load_generic_jsonl
from handoff_rl.data.loong import LEGAL_LEVEL_FOUR_INSTRUCTION, load_loong


class LoongLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "loong.jsonl"
        self.documents = self.root / "doc"
        for name in ("financial", "paper", "legal"):
            (self.documents / name).mkdir(parents=True)
        self.write_document("financial/2023-Alpha-历史.txt", "old")
        self.write_document("financial/2024-Alpha-现期.txt", "current")
        self.write_document("paper/a.md", "## A title ##\nPaper A.")
        self.write_document("paper/b.md", "# B title\nPaper B.")
        self.write_document("legal/legal.json", json.dumps({
            "a": {"content": "案情甲。", "result": "结果甲。"},
            "b": {"content": "案情乙。", "result": "结果乙。"},
        }))

    def write_document(self, name: str, content: str) -> None:
        (self.documents / name).write_text(content, encoding="utf-8")

    def write_rows(self, *rows: dict) -> None:
        self.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def row(example_id: str, kind: str, level: object, names: list, **extra: object) -> dict:
        return {
            "id": example_id, "type": kind, "level": level, "doc": names, "set": 1,
            "instruction": "Compare findings.", "question": "What changed?", "answer": {"value": 12},
            "prompt_template": "{docs}\n\n{instruction}\n{question}", "shuffle_doc": False,
            **extra,
        }

    def test_financial_resolution_and_headers(self) -> None:
        self.write_rows(
            self.row("financial-lower", "financial", " 2 ", ["Alpha"]),
            self.row("financial-four", "financial", " 4 ", ["2023-Alpha"]),
        )
        lower, fourth = load_loong(self.dataset, self.documents)
        self.assertEqual(lower.documents[0].text, "《现期》\ncurrent")
        self.assertEqual(fourth.documents[0].text, "《历史》\nold")
        self.assertEqual(lower.level, 2)
        self.assertEqual(fourth.level, 4)

    def test_paper_title_text_and_metadata(self) -> None:
        row = self.row("paper", "paper", 2, ["b.md", "a.md"])
        del row["set"]
        self.write_rows(row)
        example, = load_loong(self.dataset, self.documents)
        self.assertEqual([doc.doc_id for doc in example.documents], ["b.md", "a.md"])
        self.assertEqual(example.documents[1].title, "A title")
        self.assertEqual(example.documents[1].text, "A title\n## A title ##\nPaper A.")
        self.assertEqual(example.answer, {"value": 12})
        self.assertEqual(example.instruction, "Compare findings.")
        self.assertEqual(example.question, "What changed?")
        self.assertEqual(example.prompt_template, "{docs}\n\n{instruction}\n{question}")
        self.assertIsNone(example.set_id)

    def test_legal_exception_uses_only_content_and_loads_archive_once(self) -> None:
        self.write_rows(
            self.row("legal-matching", "legal", "4", ["b", "a"], instruction=LEGAL_LEVEL_FOUR_INSTRUCTION),
            self.row("legal-other", "legal", 4, ["a"]),
            self.row("legal-lower", "legal", 3, ["b"], instruction=LEGAL_LEVEL_FOUR_INSTRUCTION),
        )
        original_open = Path.open
        opened = []

        def record_open(path: Path, *args: object, **kwargs: object):
            opened.append(path.name)
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", record_open):
            matching, other, lower = load_loong(self.dataset, self.documents)
        self.assertEqual(opened.count("legal.json"), 1)
        self.assertEqual([doc.text for doc in matching.documents], ["《判决文书1》\n案情乙。", "《判决文书2》\n案情甲。"])
        self.assertEqual(other.documents[0].text, "《判决文书1》\n案情甲。结果甲。")
        self.assertEqual(lower.documents[0].text, "《判决文书1》\n案情乙。结果乙。")

    def test_filters_are_applied_before_reading_documents_and_limit_is_seeded(self) -> None:
        eligible = [self.row(f"paper-{i}", "paper", "2", ["a.md"], set="2") for i in range(8)]
        self.write_rows(
            self.row("wrong-type", "financial", 2, ["missing"], set=2),
            self.row("wrong-level", "paper", 3, ["missing"], set=2),
            self.row("wrong-set", "paper", 2, ["missing"], set=3),
            *eligible,
        )
        options = dict(types={"paper"}, levels={2}, sets={2}, limit=3)
        chosen = load_loong(self.dataset, self.documents, seed=0, **options)
        self.assertEqual(len(chosen), 3)
        self.assertTrue(all(item.example_id.startswith("paper-") for item in chosen))
        self.assertEqual(chosen, load_loong(self.dataset, self.documents, seed=0, **options))
        self.assertNotEqual(chosen, load_loong(self.dataset, self.documents, seed=1, **options))

    def test_shuffle_is_stable_and_preserves_legal_labels(self) -> None:
        self.write_rows(self.row("case", "legal", 1, ["a", "b"], shuffle_doc=True))
        shuffled, = load_loong(self.dataset, self.documents, seed=7)
        self.assertEqual([shuffled], load_loong(self.dataset, self.documents, seed=7))
        self.assertEqual({doc.doc_id: doc.title for doc in shuffled.documents}, {
            "a": "《判决文书1》", "b": "《判决文书2》",
        })

    def test_missing_document_reports_input_location(self) -> None:
        self.write_rows(self.row("missing", "financial", 1, ["Nonexistent"]))
        with self.assertRaisesRegex(ValueError, r"loong\.jsonl:1: no financial document matches"):
            load_loong(self.dataset, self.documents)

    def test_generic_rows(self) -> None:
        self.write_rows({
            "example_id": "one", "question": "What changed?", "answer": 12, "task": "compare",
            "documents": ["Fee was 10.", {"doc_id": "memo", "title": "Revision", "content": "Fee is 12."}],
        })
        example, = load_generic_jsonl(self.dataset, types={"compare"})
        self.assertEqual(example.documents[0].text, "Fee was 10.")
        self.assertEqual(example.documents[1].doc_id, "memo")
        self.assertEqual(example.documents[1].text, "Revision\nFee is 12.")
        self.assertEqual(example.answer, 12)
