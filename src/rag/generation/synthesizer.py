"""Final synthesis + citation parsing + refusal contract.

The pipeline:
  1. If no contexts survived the relevance gate → REFUSE.
  2. Generate via Opus 4.7 with the constrained system prompt.
  3. If output is the literal "INSUFFICIENT_CONTEXT" sentinel → REFUSE.
  4. Parse [Sn] markers and the ---SOURCES--- tail.
  5. If no citations → REFUSE (the model may have hallucinated despite
     instructions; we don't trust answers we can't audit).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.generation.claude_client import call_generator
from rag.generation.prompts import GENERATION_SYSTEM, build_user_prompt
from rag.logging import get_logger
from rag.retrieval.orchestrator import RetrievedContext

log = get_logger(__name__)


_CITE = re.compile(r"\[S(\d+)\]")
_SOURCES_DELIMITER = "---SOURCES---"
_REFUSAL_SENTINEL = "INSUFFICIENT_CONTEXT"


@dataclass
class Citation:
    marker: str            # "S1"
    parent_id: str
    doc_id: str
    title: str
    source_uri: str
    section_path: str


@dataclass
class SynthesisResult:
    answered: bool
    answer: str | None
    citations: list[Citation]
    refusal_reason: str | None
    raw_output: str | None


def synthesize(
    query: str,
    contexts: list[RetrievedContext],
) -> SynthesisResult:
    if not contexts:
        return SynthesisResult(
            answered=False,
            answer=None,
            citations=[],
            refusal_reason="no_relevant_chunks",
            raw_output=None,
        )

    user_prompt = build_user_prompt(query, contexts)
    raw = call_generator(system=GENERATION_SYSTEM, user=user_prompt).strip()

    if raw == _REFUSAL_SENTINEL or raw.startswith(_REFUSAL_SENTINEL):
        return SynthesisResult(
            answered=False, answer=None, citations=[],
            refusal_reason="model_insufficient_context", raw_output=raw,
        )

    # Split body / sources tail
    body, _, _tail = raw.partition(_SOURCES_DELIMITER)
    body = body.strip()

    cited_idxs = sorted({int(m.group(1)) for m in _CITE.finditer(body)})
    if not cited_idxs:
        # Model produced prose without citations — refuse rather than serve unaudited text.
        return SynthesisResult(
            answered=False, answer=None, citations=[],
            refusal_reason="no_citations_emitted", raw_output=raw,
        )

    citations: list[Citation] = []
    for idx in cited_idxs:
        if not (1 <= idx <= len(contexts)):
            log.warning("synth.cite.out_of_range", idx=idx, n=len(contexts))
            continue
        c = contexts[idx - 1]
        citations.append(
            Citation(
                marker=f"S{idx}",
                parent_id=c.parent_id,
                doc_id=c.doc_id,
                title=c.title,
                source_uri=c.source_uri,
                section_path=c.section_path,
            )
        )

    if not citations:
        return SynthesisResult(
            answered=False, answer=None, citations=[],
            refusal_reason="no_valid_citations", raw_output=raw,
        )

    return SynthesisResult(
        answered=True, answer=body, citations=citations,
        refusal_reason=None, raw_output=raw,
    )
