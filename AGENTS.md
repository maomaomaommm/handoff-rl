# Engineering Guidelines for `handoff-rl`

## Core Philosophy
- **Simplicity & Clarity First**: Keep every module small, readable, and directly tied to the core scientific hypothesis. No speculative abstractions, no defensive hacks, no unnecessary frameworks.
- **Reproducibility & Resumability**: Every long-running LLM stage must persist JSONL checkpoints keyed by `example_id` so interrupted runs resume cleanly without recomputing completed items.
- **Prefix KV-Cache Friendly**: When generating `M` candidate handoff reports for a sub-agent's frozen evidence `E_i`, send a single Chat Completions request with `n=M` (or batched identical prefixes) so vLLM automatically reuses Prefix KV-Cache.
- **Python Standards**: Python 3.10+, strict type annotations, `dataclasses` / `pydantic` for schemas, `asyncio` + `httpx` or `openai.AsyncOpenAI` for high-throughput vLLM concurrency, `pytest` for unit and mock end-to-end tests.
- **Zero External Secrets**: Never hardcode API keys; read from CLI flags or environment variables (`OPENAI_API_KEY`, default `"EMPTY"` for local vLLM).
