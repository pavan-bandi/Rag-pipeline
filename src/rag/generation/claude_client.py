"""Anthropic SDK wrapper with prompt caching.

Two entrypoints:

  * `call_generator(...)` — Opus 4.7 for final synthesis. Temperature 0,
    cached system prompt, structured citation output.
  * `call_verifier(...)`  — Haiku 4.5 for groundedness/NLI checks and
    query-understanding helpers. Cheap, fast, also cached.

The system prompt is the largest stable token block in either call —
wrapping it in `cache_control={"type": "ephemeral"}` cuts cost ~10× and
latency materially after the first request of a 5-minute window.
"""
from __future__ import annotations

from typing import Any

import anthropic
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag.config import get_settings
from rag.logging import get_logger
from rag.metrics import generation_duration_seconds, generation_tokens_total

log = get_logger(__name__)

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        s = get_settings()
        if not s.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        _client = anthropic.Anthropic(
            api_key=s.anthropic_api_key,
            max_retries=s.anthropic_max_retries,
            timeout=120.0,
        )
    return _client


def _system_blocks(system: str, *, cache: bool) -> list[dict[str, Any]]:
    block: dict[str, Any] = {"type": "text", "text": system}
    if cache:
        block["cache_control"] = {"type": "ephemeral"}
    return [block]


def _record_tokens(model: str, usage: Any) -> None:
    if usage is None:
        return
    generation_tokens_total.labels(model=model, kind="input").inc(getattr(usage, "input_tokens", 0) or 0)
    generation_tokens_total.labels(model=model, kind="output").inc(getattr(usage, "output_tokens", 0) or 0)
    cc_read = getattr(usage, "cache_read_input_tokens", 0) or 0
    cc_create = getattr(usage, "cache_creation_input_tokens", 0) or 0
    if cc_read:
        generation_tokens_total.labels(model=model, kind="cache_read").inc(cc_read)
    if cc_create:
        generation_tokens_total.labels(model=model, kind="cache_create").inc(cc_create)


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    retry=retry_if_exception_type(
        (
            anthropic.APIConnectionError,
            anthropic.RateLimitError,
            anthropic.APIStatusError,
        )
    ),
)
def _create(
    *,
    model: str,
    system: str,
    user: str,
    max_tokens: int,
    temperature: float,
    cache_system: bool,
    extra: dict[str, Any] | None = None,
) -> str:
    c = _get_client()
    with generation_duration_seconds.labels(model=model).time():
        resp = c.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=_system_blocks(system, cache=cache_system),
            messages=[{"role": "user", "content": user}],
            **(extra or {}),
        )
    _record_tokens(model, resp.usage)
    parts: list[str] = []
    for block in resp.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


def call_generator(
    *,
    system: str,
    user: str,
    max_tokens: int | None = None,
    temperature: float | None = None,
    cache_system: bool = True,
) -> str:
    s = get_settings()
    return _create(
        model=s.anthropic_gen_model,
        system=system,
        user=user,
        max_tokens=max_tokens or s.gen_max_output_tokens,
        temperature=temperature if temperature is not None else s.gen_temperature,
        cache_system=cache_system,
    )


def call_verifier(
    *,
    system: str,
    user: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    cache_system: bool = True,
) -> str:
    s = get_settings()
    return _create(
        model=s.anthropic_verifier_model,
        system=system,
        user=user,
        max_tokens=max_tokens,
        temperature=temperature,
        cache_system=cache_system,
    )
