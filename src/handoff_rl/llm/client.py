from __future__ import annotations

import asyncio
import inspect
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Awaitable, Callable, Literal, Protocol, TypedDict, cast

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam


class Message(TypedDict):
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    tokens: int | None = None
    finish_reason: str | None = None


@dataclass(frozen=True)
class ChatResult:
    choices: tuple[Completion, ...]
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class PromptUsage:
    tokens: int
    context_limit: int


class LLMClient(Protocol):
    async def complete(
        self, messages: list[Message], *, max_tokens: int, temperature: float = 0.0,
        n: int = 1, seed: int | None = None,
    ) -> ChatResult: ...

    async def count_prompt(self, messages: list[Message]) -> PromptUsage: ...


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.DOTALL)
    return text.partition("</think>")[-1].strip() if "</think>" in text else text.strip()


class VLLMClient:
    def __init__(
        self, *, base_url: str, model: str, api_key: str, semaphore: asyncio.Semaphore,
        retries: int = 2, timeout: float = 600, disable_thinking: bool = True,
        strip_thinking_tags: bool = False,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as error:
            raise RuntimeError("Install handoff-rl to run against vLLM (python3 -m pip install -e .)") from error
        self._client = AsyncOpenAI(
            base_url=base_url, api_key=api_key, max_retries=retries, timeout=timeout,
        )
        self._model = model
        self._semaphore = semaphore
        self._tokenize_url = base_url.rstrip("/").removesuffix("/v1") + "/tokenize"
        self._template_kwargs = {"enable_thinking": False} if disable_thinking else None
        self._strip_thinking = strip_thinking_tags

    async def complete(
        self, messages: list[Message], *, max_tokens: int, temperature: float = 0.0,
        n: int = 1, seed: int | None = None,
    ) -> ChatResult:
        extra_body: dict[str, object] = {}
        if self._template_kwargs:
            extra_body["chat_template_kwargs"] = self._template_kwargs
        if n > 1:
            # For batched choices, usage reports only the aggregate completion length.
            extra_body["top_logprobs"] = 0
        async with self._semaphore:
            response = await self._client.chat.completions.create(
                model=self._model, messages=cast("list[ChatCompletionMessageParam]", messages),
                max_tokens=max_tokens, temperature=temperature, n=n, seed=seed,
                logprobs=n > 1, extra_body=extra_body or None,
            )
        usage = response.usage
        choices = []
        for choice in sorted(response.choices, key=lambda choice: choice.index):
            text = choice.message.content or ""
            if self._strip_thinking:
                text = strip_thinking(text)
            tokens = None
            if n == 1 and usage is not None:
                tokens = usage.completion_tokens
            elif choice.logprobs is not None and choice.logprobs.content is not None:
                tokens = len(choice.logprobs.content)
            choices.append(Completion(text, tokens, choice.finish_reason))
        if len(choices) != n:
            raise ValueError(f"{self._model} returned {len(choices)} choices, expected {n}")
        return ChatResult(
            tuple(choices), usage.prompt_tokens if usage else None, usage.completion_tokens if usage else None,
        )

    async def count_prompt(self, messages: list[Message]) -> PromptUsage:
        body: dict[str, object] = {"model": self._model, "messages": messages}
        if self._template_kwargs:
            body["chat_template_kwargs"] = self._template_kwargs
        async with self._semaphore:
            result = await self._client.post(self._tokenize_url, cast_to=object, body=body)
        if not isinstance(result, dict) or not {"count", "max_model_len"} <= result.keys():
            raise ValueError("vLLM /tokenize must return count and max_model_len")
        return PromptUsage(int(result["count"]), int(result["max_model_len"]))

    async def close(self) -> None:
        await self._client.close()


@dataclass(frozen=True)
class ChatRequest:
    messages: list[Message]
    max_tokens: int
    temperature: float
    n: int
    seed: int | None


class MockLLMClient:
    def __init__(
        self, respond: Callable[[ChatRequest], list[str] | Awaitable[list[str]]],
        *, context_limit: int = 32768,
    ) -> None:
        self._respond = respond
        self._context_limit = context_limit
        self.requests: list[ChatRequest] = []
        self.tokenize_requests: list[list[Message]] = []

    async def complete(
        self, messages: list[Message], *, max_tokens: int, temperature: float = 0.0,
        n: int = 1, seed: int | None = None,
    ) -> ChatResult:
        request = ChatRequest(messages, max_tokens, temperature, n, seed)
        self.requests.append(request)
        response = self._respond(request)
        texts = await response if inspect.isawaitable(response) else response
        if len(texts) != n:
            raise ValueError(f"mock returned {len(texts)} choices, expected {n}")
        choices = tuple(Completion(text, len(text.split()), "stop") for text in texts)
        return ChatResult(choices, self._prompt_tokens(messages), sum(len(text.split()) for text in texts))

    async def count_prompt(self, messages: list[Message]) -> PromptUsage:
        self.tokenize_requests.append(messages)
        return PromptUsage(self._prompt_tokens(messages), self._context_limit)

    @staticmethod
    def _prompt_tokens(messages: list[Message]) -> int:
        return sum(len(message["content"].split()) for message in messages)
