from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from ..data.types import MultiDocExample, Question
from ..llm.client import LLMClient
from .prompts import judge_messages


@dataclass(frozen=True)
class Score:
    correct: int
    score_100: int | None = None


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def exact_match(answer: str, reference: object) -> int:
    if isinstance(reference, str):
        return int(_normalized(answer) == _normalized(reference))
    try:
        prediction = json.loads(answer)
    except ValueError:
        return 0
    # JSON canonicalization keeps booleans distinct from numbers and preserves list order.
    return int(json.dumps(prediction, sort_keys=True) == json.dumps(reference, sort_keys=True))


def parse_judge_score(text: str, score_100: bool = False) -> Score:
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), flags=re.DOTALL)
    try:
        result = json.loads(fenced[1] if fenced else text)
        if not isinstance(result, dict):
            raise ValueError
        correct = result["correct"]
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError
        rating = result["score_100"] if score_100 else None
        if score_100 and (type(rating) is not int or not 0 <= rating <= 100):
            raise ValueError
    except (KeyError, ValueError) as error:
        raise ValueError(f"invalid judge score: {text!r}") from error
    return Score(correct, rating)


class Evaluator:
    def __init__(
        self, mode: Literal["exact", "judge"], judge: LLMClient | None = None, *,
        score_100: bool = False, max_tokens: int = 128,
    ) -> None:
        if mode == "judge" and judge is None:
            raise ValueError("judge mode requires an LLM client")
        if mode == "exact" and score_100:
            raise ValueError("a 0–100 score requires judge mode")
        if max_tokens < 1:
            raise ValueError("judge max_tokens must be positive")
        self.mode = mode
        self.score_100 = score_100
        self.max_tokens = max_tokens
        self._judge = judge

    async def score(self, example: MultiDocExample | Question, answer: str) -> Score:
        if self._judge is None or self.mode == "exact":
            return Score(exact_match(answer, example.answer))
        response = await self._judge.complete(
            judge_messages(example, answer, self.score_100), max_tokens=self.max_tokens,
        )
        return parse_judge_score(response.choices[0].text, self.score_100)
