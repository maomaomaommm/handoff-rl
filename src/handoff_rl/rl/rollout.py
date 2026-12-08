from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence, TypedDict
from uuid import uuid4

from ..checkpoint import ExampleCheckpoint, check_settings, example_fingerprint, gather
from ..data.partition import partition_documents
from ..data.types import MultiDocExample
from ..diagnostic.evaluator import Evaluator, parse_judge_score
from ..diagnostic.matching import make_pairings
from ..diagnostic.prompts import orchestrator_messages, worker_messages
from ..llm.client import Completion, LLMClient, LoRAClient, Message, strip_thinking
from .attribution import (
    counterfactual_grpo, handoff_grpo, has_signal, judge_gated_grpo,
    make_counterfactual_pairings, shared_grpo,
)
from .config import RLConfig

REPORT_JUDGE = (
    "Decide whether this single handoff provides information useful for answering the question. "
    "Return a JSON object with correct set to 1 if useful and 0 otherwise."
)


class HandoffMetadata(TypedDict):
    example_id: str
    worker_index: int
    candidate_index: int
    finish_reason: str | None
    completion_tokens: int | None


@dataclass(frozen=True)
class HandoffSample:
    prompt_messages: list[Message]
    completion_text: str
    advantage: float
    metadata: HandoffMetadata


@dataclass(frozen=True)
class Rollout:
    example_id: str
    samples: list[HandoffSample]
    team_rewards: list[int]
    signal_groups: int


def handoff_prompts(example: MultiDocExample, agents: int) -> list[list[Message]]:
    return [worker_messages(example, docs) for docs in partition_documents(example.documents, agents)]


async def synthesize(
    client: LLMClient, model: str, example: MultiDocExample, reports: Sequence[str], max_tokens: int,
) -> str:
    result = await client.complete(
        orchestrator_messages(example, reports), max_tokens=max_tokens, temperature=0.0, n=1, model=model,
    )
    return result.choices[0].text


class WorkerAdapter:
    """Manage a private runtime adapter name while keeping the base model addressable."""

    def __init__(self, client: LoRAClient, base_model: str) -> None:
        self.client = client
        self.base_model = base_model
        self.model = base_model

    async def swap(self, path: Path) -> str:
        await self.close()
        name = f"handoff-worker-{uuid4().hex}"
        await self.client.load_lora_adapter(name, path.resolve())
        self.model = name
        return name

    async def close(self) -> None:
        if self.model != self.base_model:
            await self.client.unload_lora_adapter(self.model)
            self.model = self.base_model


class RolloutCollector:
    def __init__(
        self, client: LLMClient, evaluator: Evaluator, config: RLConfig, *,
        base_model: str, utility_judge: LLMClient | None = None, orchestrator: LLMClient | None = None,
    ) -> None:
        if config.algo == "judge_gated_grpo" and utility_judge is None:
            raise ValueError("judge_gated_grpo requires a report utility judge")
        self.client = client
        self.orchestrator = orchestrator or client
        self.evaluator = evaluator
        self.config = config
        self.base_model = base_model
        self.utility_judge = utility_judge

    async def collect(
        self, examples: Sequence[MultiDocExample], *, step: int, worker_model: str,
        output_dir: Path, policy_id: str,
    ) -> list[Rollout]:
        if len({example.example_id for example in examples}) != len(examples):
            raise ValueError("rollout batch must have unique example IDs")
        output_dir.mkdir(parents=True, exist_ok=True)
        check_settings(output_dir / "settings.json", {
            "policy": policy_id, "base_model": self.base_model, "step": step,
            "config": {key: value for key, value in asdict(self.config).items() if key != "steps"},
        })
        candidates = ExampleCheckpoint(output_dir / "candidates.jsonl")
        answers = ExampleCheckpoint(output_dir / "team_answers.jsonl")
        rewards = ExampleCheckpoint(output_dir / "team_rewards.jsonl")
        utilities = (ExampleCheckpoint(output_dir / "report_utilities.jsonl")
                     if self.config.algo == "judge_gated_grpo" else None)
        return await gather(
            self._collect_example(example, step, worker_model, candidates, answers, rewards, utilities)
            for example in examples
        )

    async def _collect_example(
        self, example: MultiDocExample, step: int, worker_model: str,
        candidate_log: ExampleCheckpoint, answer_log: ExampleCheckpoint,
        reward_log: ExampleCheckpoint, utility_log: ExampleCheckpoint | None,
    ) -> Rollout:
        config = self.config
        key = example.example_id
        fingerprint = example_fingerprint(example)
        salt = f"{config.seed}:{step}:{key}"
        prompts = handoff_prompts(example, config.agents)
        candidate_row = candidate_log.get(key, fingerprint)
        if candidate_row is None:
            rng = random.Random(f"{salt}:reports")
            results = await gather(
                self.client.complete(
                    messages, max_tokens=config.handoff_tokens, temperature=config.temperature,
                    n=config.candidates, seed=rng.randrange(2**31), model=worker_model,
                )
                for messages in prompts
            )
            candidate_row = candidate_log.append(key, fingerprint, {
                "reports": [[asdict(choice) for choice in result.choices] for result in results],
            })
        reports = [[Completion(**choice) for choice in group] for group in candidate_row["reports"]]
        anchors: list[tuple[int, ...]] = []
        if config.algo == "handoff_grpo":
            if config.pairing_mode == "counterfactual":
                anchors, teams = make_counterfactual_pairings(
                    config.agents, config.candidates, config.rounds, seed=f"{salt}:teams",
                )
            else:
                teams = make_pairings(config.agents, config.candidates, config.rounds, seed=f"{salt}:teams")
        else:
            teams = [(candidate,) * config.agents for candidate in range(config.candidates)]

        def handoff_text(text: str) -> str:
            return strip_thinking(text) if config.worker_thinking else text

        answer_row = answer_log.get(key, fingerprint)
        if answer_row is None:
            answers = await gather(
                synthesize(self.orchestrator, self.base_model, example,
                           [handoff_text(reports[i][m].text) for i, m in enumerate(team)], config.answer_tokens)
                for team in teams
            )
            answer_row = answer_log.append(key, fingerprint, {"answers": answers, "teams": teams})
        reward_row = reward_log.get(key, fingerprint)
        if reward_row is None:
            scores = await gather(self.evaluator.score(example, answer) for answer in answer_row["answers"])
            reward_row = reward_log.append(key, fingerprint, {"rewards": [score.correct for score in scores]})
        rewards: list[int] = reward_row["rewards"]

        if config.algo == "handoff_grpo":
            if config.pairing_mode == "counterfactual":
                _, advantages = counterfactual_grpo(
                    anchors, teams, rewards, config.agents, config.candidates,
                    normalize_std=config.normalize_std,
                )
            else:
                _, advantages = handoff_grpo(teams, rewards, config.agents, config.candidates,
                                             normalize_std=config.normalize_std)
        elif utility_log is None:
            advantages = shared_grpo(rewards, config.agents, normalize_std=config.normalize_std)
        else:
            utility_row = utility_log.get(key, fingerprint)
            if utility_row is None:
                scores = await gather(
                    self._utility(example.question, handoff_text(report.text))
                    for group in reports for report in group
                )
                utility_row = utility_log.append(key, fingerprint, {
                    "utilities": [scores[i:i + config.candidates] for i in range(0, len(scores), config.candidates)],
                })
            advantages = judge_gated_grpo(rewards, utility_row["utilities"], normalize_std=config.normalize_std)

        samples = []
        signal_groups = 0
        for i, (group, prompt, group_advantages) in enumerate(zip(reports, prompts, advantages)):
            adjusted = [
                adv - config.length_overflow_penalty if report.finish_reason == "length" else adv
                for adv, report in zip(group_advantages, group)
            ]
            if not has_signal(adjusted):
                continue
            signal_groups += 1
            samples.extend(
                HandoffSample(prompt, report.text, adv, {
                    "example_id": key, "worker_index": i, "candidate_index": m,
                    "finish_reason": report.finish_reason, "completion_tokens": report.tokens,
                })
                for m, (report, adv) in enumerate(zip(group, adjusted))
            )
        return Rollout(key, samples, rewards, signal_groups)

    async def _utility(self, question: str, report: str) -> int:
        assert self.utility_judge is not None
        messages: list[Message] = [
            {"role": "system", "content": REPORT_JUDGE},
            {"role": "user", "content": json.dumps({"question": question, "report": report}, ensure_ascii=False)},
        ]
        result = await self.utility_judge.complete(messages, max_tokens=self.evaluator.max_tokens, temperature=0.0, n=1)
        return parse_judge_score(result.choices[0].text).correct
