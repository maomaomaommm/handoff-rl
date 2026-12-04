from collections import Counter
from math import fsum
import unittest

from handoff_rl.data.partition import partition_documents
from handoff_rl.data.types import DocumentItem
from handoff_rl.diagnostic.matching import make_pairings, marginal_advantages


class MatchingTests(unittest.TestCase):
    def test_seeded_rounds_cover_every_candidate_once_per_worker(self) -> None:
        for agents, candidates, rounds in [(4, 8, 5), (1, 4, 7), (3, 1, 2)]:
            with self.subTest(agents=agents, candidates=candidates, rounds=rounds):
                teams = make_pairings(agents, candidates, rounds, seed=42)
                self.assertEqual(len(teams), candidates * rounds)
                self.assertEqual(teams, make_pairings(agents, candidates, rounds, seed=42))
                for worker in range(agents):
                    appearances = Counter(team[worker] for team in teams)
                    self.assertEqual(appearances, {candidate: rounds for candidate in range(candidates)})
                    for start in range(0, len(teams), candidates):
                        self.assertEqual(
                            sorted(team[worker] for team in teams[start:start + candidates]),
                            list(range(candidates)),
                        )
        self.assertNotEqual(
            make_pairings(4, 8, 5, seed=42), make_pairings(4, 8, 5, seed=43),
        )

    def test_marginal_means_and_zero_mean_advantages(self) -> None:
        teams = [(0, 0), (1, 1), (0, 1), (1, 0)]
        values, advantages = marginal_advantages(teams, [1, 0, 1, 0], 2, 2)
        self.assertEqual(values, [[1.0, 0.0], [0.5, 0.5]])
        self.assertEqual(advantages, [[0.5, -0.5], [0.0, 0.0]])
        for group in advantages:
            self.assertAlmostEqual(fsum(group), 0.0)
        for reward in (0, 1):
            with self.subTest(reward=reward):
                values, advantages = marginal_advantages(teams, [reward] * 4, 2, 2)
                self.assertEqual(values, [[float(reward)] * 2] * 2)
                self.assertEqual(advantages, [[0.0, 0.0], [0.0, 0.0]])

    def test_mixed_team_rewards_can_cancel_for_every_group(self) -> None:
        teams = [(0, 0), (1, 1), (0, 1), (1, 0)]
        _, advantages = marginal_advantages(teams, [1, 1, 0, 0], 2, 2)
        self.assertEqual(advantages, [[0.0, 0.0], [0.0, 0.0]])

    def test_invalid_inputs(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive"):
            make_pairings(0, 2, 3, seed=0)
        with self.assertRaisesRegex(ValueError, "binary"):
            marginal_advantages([(0,)], [2], 1, 1)
        with self.assertRaisesRegex(ValueError, "out of range"):
            marginal_advantages([(1,)], [1], 1, 1)
        with self.assertRaisesRegex(ValueError, "equally often"):
            marginal_advantages([(0,), (0,)], [1, 0], 1, 2)


class PartitionTests(unittest.TestCase):
    def test_balances_lengths_and_preserves_order_within_worker(self) -> None:
        docs = tuple(DocumentItem(str(i), "", "x" * size) for i, size in enumerate([2, 8, 5, 1]))
        groups = partition_documents(docs, 2)
        self.assertEqual(groups, ((docs[1],), (docs[0], docs[2], docs[3])))
        self.assertEqual([sum(len(doc.text) for doc in group) for group in groups], [8, 8])

    def test_fewer_documents_than_workers(self) -> None:
        doc = DocumentItem("doc", "title", "body")
        self.assertEqual(partition_documents([doc], 3), ((doc,), (), ()))
        with self.assertRaisesRegex(ValueError, "positive"):
            partition_documents([doc], 0)
