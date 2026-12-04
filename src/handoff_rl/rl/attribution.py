from __future__ import annotations

from math import sqrt
from typing import Sequence

from ..diagnostic.matching import marginal_advantages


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


def _team_advantages(rewards: Sequence[int], normalize_std: bool) -> list[float]:
    if not rewards or any(reward not in (0, 1) for reward in rewards):
        raise ValueError("team rewards must be a nonempty sequence of binary scores")
    mean = sum(rewards) / len(rewards)
    return _normalize([reward - mean for reward in rewards], normalize_std)


def shared_grpo(
    rewards: Sequence[int], agents: int, *, normalize_std: bool = False,
) -> list[list[float]]:
    if agents < 1:
        raise ValueError("agents must be positive")
    advantages = _team_advantages(rewards, normalize_std)
    return [advantages.copy() for _ in range(agents)]


def judge_gated_grpo(
    rewards: Sequence[int], utilities: Sequence[Sequence[int]], *, normalize_std: bool = False,
) -> list[list[float]]:
    advantages = _team_advantages(rewards, normalize_std)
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
