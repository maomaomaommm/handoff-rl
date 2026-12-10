from __future__ import annotations

from math import sqrt
from typing import Sequence

from ..diagnostic.matching import make_pairings, marginal_advantages


def _normalize(centered: list[float], enabled: bool) -> list[float]:
    if enabled:
        std = sqrt(sum(value * value for value in centered) / len(centered))
        if std:
            return [value / std for value in centered]
    return centered


def handoff_grpo(
    teams: Sequence[Sequence[int]], rewards: Sequence[int], agents: int, candidates: int,
    *, normalize_std: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Return symmetric marginal reward estimates and worker-centered advantages."""
    values, advantages = marginal_advantages(teams, rewards, agents, candidates)
    return values, [_normalize(group, normalize_std) for group in advantages]


def make_counterfactual_pairings(
    agents: int, candidates: int, rounds: int, *, seed: int | str,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Sample `rounds` anchor teams and all single-worker counterfactual deviations (deduplicated)."""
    if min(agents, candidates, rounds) < 1:
        raise ValueError("agents, candidates, and rounds must be positive")
    blocks = (rounds + candidates - 1) // candidates
    anchors = make_pairings(agents, candidates, blocks, seed=seed)[:rounds]
    unique_teams: dict[tuple[int, ...], None] = {}
    for anchor in anchors:
        unique_teams[anchor] = None
        for worker in range(agents):
            prefix, suffix = anchor[:worker], anchor[worker + 1:]
            for candidate in range(candidates):
                unique_teams[prefix + (candidate,) + suffix] = None
    return anchors, list(unique_teams)


def counterfactual_grpo(
    anchors: Sequence[Sequence[int]], teams: Sequence[Sequence[int]], rewards: Sequence[int],
    agents: int, candidates: int, *, normalize_std: bool = False,
) -> tuple[list[list[float]], list[list[float]]]:
    """Exact common-teammate (ceteris-paribus) marginal values and group-centered advantages."""
    if min(agents, candidates) < 1 or not anchors or not teams or len(teams) != len(rewards):
        raise ValueError("expected nonempty anchors, one reward per team, and positive counts")
    reward_by_team: dict[tuple[int, ...], int] = {}
    for team, reward in zip(teams, rewards):
        if len(team) != agents or reward not in (0, 1):
            raise ValueError("each team must cover all agents and have a binary reward")
        if any(not 0 <= candidate < candidates for candidate in team):
            raise ValueError("candidate index out of range")
        reward_by_team[tuple(team)] = reward

    num_anchors = len(anchors)
    anchor_tuples = [tuple(anchor) for anchor in anchors]
    if any(len(anchor) != agents for anchor in anchor_tuples):
        raise ValueError("each anchor must cover all agents")

    values: list[list[float]] = []
    advantages: list[list[float]] = []
    for worker in range(agents):
        totals = [0] * candidates
        for anchor in anchor_tuples:
            prefix, suffix = anchor[:worker], anchor[worker + 1:]
            for candidate in range(candidates):
                key = prefix + (candidate,) + suffix
                if key not in reward_by_team:
                    raise ValueError(f"missing counterfactual evaluation for team {key!r}")
                totals[candidate] += reward_by_team[key]
        worker_values = [total / num_anchors for total in totals]
        values.append(worker_values)
        if min(totals) == max(totals):
            advantages.append([0.0] * candidates)
        else:
            total_sum = sum(totals)
            centered = [(total * candidates - total_sum) / (num_anchors * candidates) for total in totals]
            advantages.append(_normalize(centered, normalize_std))
    return values, advantages


def group_advantages(rewards: Sequence[int], *, normalize_std: bool = False) -> list[float]:
    if not rewards or any(reward not in (0, 1) for reward in rewards):
        raise ValueError("team rewards must be a nonempty sequence of binary scores")
    mean = sum(rewards) / len(rewards)
    return _normalize([reward - mean for reward in rewards], normalize_std)


def shared_grpo(
    rewards: Sequence[int], agents: int, *, normalize_std: bool = False,
) -> list[list[float]]:
    if agents < 1:
        raise ValueError("agents must be positive")
    advantages = group_advantages(rewards, normalize_std=normalize_std)
    return [advantages.copy() for _ in range(agents)]


def judge_gated_grpo(
    rewards: Sequence[int], utilities: Sequence[Sequence[int]], *, normalize_std: bool = False,
) -> list[list[float]]:
    advantages = group_advantages(rewards, normalize_std=normalize_std)
    if not utilities or any(
        len(group) != len(rewards) or any(utility not in (0, 1) for utility in group)
        for group in utilities
    ):
        raise ValueError("expected a binary utility per report and team")
    return [
        [adv if (adv > 0 and utility) or (adv < 0 and not utility) else 0.0
         for adv, utility in zip(advantages, group)]
        for group in utilities
    ]


def has_signal(advantages: Sequence[float]) -> bool:
    return bool(advantages) and min(advantages) != max(advantages)
