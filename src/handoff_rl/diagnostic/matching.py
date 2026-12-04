from __future__ import annotations

import random
from typing import Sequence


def make_pairings(agents: int, candidates: int, rounds: int, *, seed: int | str) -> list[tuple[int, ...]]:
    if min(agents, candidates, rounds) < 1:
        raise ValueError("agents, candidates, and rounds must be positive")
    rng = random.Random(seed)
    teams = []
    for _ in range(rounds):
        permutations = [rng.sample(range(candidates), candidates) for _ in range(agents)]
        teams.extend(zip(*permutations))
    return teams


def marginal_advantages(
    teams: Sequence[Sequence[int]], rewards: Sequence[int], agents: int, candidates: int,
) -> tuple[list[list[float]], list[list[float]]]:
    """Return each worker's candidate means and their group-centered advantages."""
    if min(agents, candidates) < 1 or not teams or len(teams) != len(rewards):
        raise ValueError("expected one reward per team and positive agent and candidate counts")
    counts = [[0] * candidates for _ in range(agents)]
    totals = [[0] * candidates for _ in range(agents)]
    for team, reward in zip(teams, rewards):
        if len(team) != agents or reward not in (0, 1):
            raise ValueError("each team must cover all agents and have a binary reward")
        for agent, candidate in enumerate(team):
            if not 0 <= candidate < candidates:
                raise ValueError("candidate index out of range")
            counts[agent][candidate] += 1
            totals[agent][candidate] += reward
    rounds = counts[0][0]
    if not rounds or any(count != rounds for group in counts for count in group):
        raise ValueError("every candidate must appear equally often")
    reward_sum = sum(rewards)
    values = [[total / rounds for total in group] for group in totals]
    advantages = [
        [(total * candidates - reward_sum) / len(teams) for total in group] for group in totals
    ]
    return values, advantages
