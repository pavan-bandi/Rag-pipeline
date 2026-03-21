"""Pre-retrieval transforms.

  * `decompose`: split a complex query into atomic sub-queries. Each
    sub-query retrieves independently; results are merged downstream.
  * `hyde`: generate a hypothetical answer and embed *that* — recall on
    abstract / multi-hop questions improves dramatically.

Both call the Haiku verifier model — fast, cheap, deterministic. We
prompt-cache the system prompt so cost is bounded.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rag.config import get_settings
from rag.generation.claude_client import call_verifier
from rag.logging import get_logger

log = get_logger(__name__)


_DECOMPOSE_SYS = """You decompose user questions into atomic sub-questions for a retrieval system.

RULES:
- If the question is already atomic, return [original_question].
- Otherwise return a JSON array of strings — each a self-contained question.
- Do NOT answer. Do NOT add commentary. Output ONLY the JSON array.
- Keep entities / scoping intact in every sub-question.
- Maximum 4 sub-questions."""

_HYDE_SYS = """You write a short hypothetical paragraph that would answer the user's question, IF such a passage existed in the knowledge base.

RULES:
- 2-4 sentences. Concrete, specific, factual-sounding.
- Do NOT hedge ("it might be…"). Write as if quoting an authoritative source.
- Do NOT use first person. Do NOT mention that this is hypothetical.
- Output ONLY the paragraph."""


@dataclass
class UnderstoodQuery:
    original: str
    sub_queries: list[str]
    hyde_text: str | None


def decompose(query: str) -> list[str]:
    raw = call_verifier(
        system=_DECOMPOSE_SYS,
        user=query,
        max_tokens=300,
        cache_system=True,
    ).strip()
    # Tolerate ```json fences.
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and parsed and all(isinstance(x, str) for x in parsed):
            return [s.strip() for s in parsed if s.strip()][:4]
    except json.JSONDecodeError:
        log.warning("decompose.parse_failed", raw=raw[:200])
    return [query]


def hyde(query: str) -> str | None:
    s = get_settings()
    if not s.retrieval_hyde_enabled:
        return None
    try:
        return call_verifier(
            system=_HYDE_SYS,
            user=query,
            max_tokens=200,
            cache_system=True,
        ).strip() or None
    except Exception as e:  # noqa: BLE001 - HyDE is best-effort, never fail retrieval on it
        log.warning("hyde.failed", error=str(e))
        return None


def understand(query: str) -> UnderstoodQuery:
    subs = decompose(query)
    hyde_text = hyde(query)
    return UnderstoodQuery(original=query, sub_queries=subs, hyde_text=hyde_text)
