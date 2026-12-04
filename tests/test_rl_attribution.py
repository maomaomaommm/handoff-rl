from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from handoff_rl.data.splits import read_test_ids, split_ids, validate_disjoint
from handoff_rl.rl.attribution import handoff_grpo, has_signal, judge_gated_grpo, shared_grpo


class AttributionTests(unittest.TestCase):
    def test_marginal_credit_from_two_balanced_rounds(self) -> None:
        teams = [(0, 0), (1, 1), (2, 2), (0, 2), (1, 0), (2, 1)]
        values, advantages = handoff_grpo(teams, [1, 0, 1, 1, 0, 0], 2, 3)
        self.assertEqual(values, [[1.0, 0.0, 0.5], [0.5, 0.0, 1.0]])
        self.assertEqual(advantages, [[0.5, -0.5, 0.0], [0.0, -0.5, 0.5]])
        _, normalized = handoff_grpo(teams, [1, 0, 1, 1, 0, 0], 2, 3, normalize_std=True)
        for group in normalized:
            self.assertAlmostEqual(sum(group) / 3, 0)
            self.assertAlmostEqual(sum(x * x for x in group) / 3, 1)

    def test_shared_team_advantages(self) -> None:
        groups = shared_grpo([1, 0, 0, 1], 3)
        self.assertEqual(groups, [[0.5, -0.5, -0.5, 0.5]] * 3)
        self.assertIsNot(groups[0], groups[1])
        self.assertEqual(shared_grpo([0, 1], 1, normalize_std=True), [[-1.0, 1.0]])

    def test_judge_gates_both_signs_without_recentering(self) -> None:
        rewards = [1, 0, 0, 1]
        utilities = [[1, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]]
        self.assertEqual(judge_gated_grpo(rewards, utilities), [
            [0.5, -0.5, 0.0, 0.0], [0.0, 0.0, -0.5, 0.0], [0.0] * 4,
        ])
        self.assertEqual(judge_gated_grpo([1, 0], [[1, 0]], normalize_std=True), [[1.0, -1.0]])

    def test_zero_variance_even_with_mixed_team_rewards(self) -> None:
        teams = [(0, 0), (1, 1), (0, 1), (1, 0)]
        _, marginal = handoff_grpo(teams, [1, 1, 0, 0], 2, 2, normalize_std=True)
        for groups in (marginal, shared_grpo([1, 1], 2), judge_gated_grpo([0, 0], [[1, 0]])):
            self.assertFalse(any(has_signal(group) for group in groups))
        self.assertTrue(has_signal([0.0, -0.5]))

    def test_invalid_credit_assignment_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "equally often"):
            handoff_grpo([(0,), (0,)], [1, 0], 1, 2)
        with self.assertRaisesRegex(ValueError, "binary utility"):
            judge_gated_grpo([0, 1], [[0, 2]])
        with self.assertRaisesRegex(ValueError, "binary utility"):
            judge_gated_grpo([0, 1], [[1]])
        with self.assertRaisesRegex(ValueError, "binary scores"):
            shared_grpo([0, 2], 1)


class SplitTests(unittest.TestCase):
    def test_seeded_split_is_stable_and_limits_train_after_exclusion(self) -> None:
        ids = list("abcdefgh")
        split = split_ids(ids, test_limit=3, train_limit=2, seed=31)
        self.assertEqual(split, split_ids(ids[::-1], test_limit=3, train_limit=2, seed=31))
        train, test = split
        self.assertEqual((len(train), len(test)), (2, 3))
        self.assertTrue(set(train).isdisjoint(test))
        self.assertEqual(test, split_ids(ids, test_limit=3, seed=31)[1])

    def test_explicit_test_ids_support_text_and_jsonl(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test.txt"
            path.write_text("c\n\n b \n", encoding="utf-8")
            self.assertEqual(split_ids(list("abcd"), test_ids=read_test_ids(path)), (["a", "d"], ["c", "b"]))
            path = path.with_suffix(".jsonl")
            path.write_text('{"example_id":"c"}\n{"id":"b"}\n', encoding="utf-8")
            self.assertEqual(read_test_ids(path), ["c", "b"])

    def test_overlap_unknown_duplicate_and_empty_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "train/test overlap"):
            validate_disjoint(["train", "leak"], ["leak"])
        with self.assertRaisesRegex(ValueError, "unknown test IDs"):
            split_ids(["a", "b"], test_ids=["missing"])
        with self.assertRaisesRegex(ValueError, "unique example IDs"):
            split_ids(["a", "a", "b"], test_limit=1)
        with self.assertRaisesRegex(ValueError, "unique example IDs"):
            split_ids(["a", "b"], test_ids=["b", "b"])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            split_ids(["a", "b"], test_ids=["a", "b"])
        with self.assertRaisesRegex(ValueError, "exactly one"):
            split_ids(["a", "b"], test_ids=["a"], test_limit=1)
