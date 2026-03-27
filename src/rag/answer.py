"""End-to-end answer pipeline.

This is the ONLY public entrypoint that combines retrieval + synthesis +
grounding + audit. The HTTP handler is a thin wrapper over `answer()`.

Contract:
  * Returns either an answered response (with citations) or a refusal,
    never an unverified answer.
  * Every call writes a row to `query_audit` (and `refusal_log` if refused).
  * Latency budget is observed, not enforced — slow answers are still
    served if they pass the gates.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4

from rag.config import get_settings
from rag.generation.synthesizer import Citation, synthesize
from rag.grounding.triad import TriadResult, evaluate
from rag.logging import get_logger
from rag.metrics import refusals_total, retrieval_queries_total
from rag.retrieval.hybrid_search import RetrievalFilters
from rag.retrieval.orchestrator import retrieve
from rag.storage import postgres

log = get_logger(__name__)


_CITE_RE = re.compile(r"\[S(\d+)\]")


@dataclass
class AnswerResponse:
    request_id: str
    answered: bool
    answer: str | None
    citations: list[dict[str, Any]]
    refusal_reason: str | None
    grounding: dict[str, Any]
    retrieved_count: int
    latency_ms: int


def _refuse(
    *,
    request_id: str,
    query: str,
    reason: str,
    retrieved_chunk_ids: list[str],
    triad: TriadResult | None = None,
    decomposed: list[str] | None = None,
    t0: float,
) -> AnswerResponse:
    s = get_settings()
    latency_ms = int((time.perf_counter() - t0) * 1000)
    refusals_total.labels(reason=reason).inc()

    audit_id = postgres.insert_audit(
        {
            "request_id":          request_id,
            "query":               query,
            "decomposed":          decomposed,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "cited_parent_ids":    [],
            "relevance_scores":    None,
            "groundedness_score":  triad.groundedness.score if triad else None,
            "answer_relevance":    triad.answer_relevance if triad else None,
            "decision":            "refused",
            "refusal_reason":      reason,
            "answer":              None,
            "model_gen":           s.anthropic_gen_model,
            "model_verifier":      s.anthropic_verifier_model,
            "latency_ms":          latency_ms,
        }
    )
    postgres.insert_refusal(audit_id, query, reason)

    grounding_dict: dict[str, Any] = {}
    if triad:
        grounding_dict = {
            "context_relevance":  triad.context_relevance,
            "groundedness_score": triad.groundedness.score,
            "answer_relevance":   triad.answer_relevance,
            "has_contradiction":  triad.groundedness.has_contradiction,
            "falsification_survived": triad.falsification.survived,
            "counter_evidence":   triad.falsification.counter_evidence,
        }

    return AnswerResponse(
        request_id=request_id,
        answered=False,
        answer=None,
        citations=[],
        refusal_reason=reason,
        grounding=grounding_dict,
        retrieved_count=len(retrieved_chunk_ids),
        latency_ms=latency_ms,
    )


def _serialize_citations(cs: list[Citation]) -> list[dict[str, Any]]:
    return [asdict(c) for c in cs]


def answer(
    query: str,
    *,
    filters: RetrievalFilters | None = None,
    request_id: str | None = None,
) -> AnswerResponse:
    s = get_settings()
    rid = request_id or str(uuid4())
    t0 = time.perf_counter()
    retrieval_queries_total.labels(route="answer").inc()

    # --- 1. Retrieve ---------------------------------------------------- #
    contexts = retrieve(query, filters=filters)
    chunk_ids = [c.parent_id for c in contexts]
    if not contexts:
        return _refuse(
            request_id=rid, query=query, reason="no_relevant_chunks",
            retrieved_chunk_ids=[], t0=t0,
        )

    # --- 2. Synthesize -------------------------------------------------- #
    synth = synthesize(query, contexts)
    if not synth.answered or synth.answer is None:
        return _refuse(
            request_id=rid, query=query, reason=synth.refusal_reason or "synth_failed",
            retrieved_chunk_ids=chunk_ids, t0=t0,
        )

    if len(synth.citations) < s.grounding_min_cited_chunks:
        return _refuse(
            request_id=rid, query=query, reason="insufficient_citations",
            retrieved_chunk_ids=chunk_ids, t0=t0,
        )

    # --- 3. Triad evaluation (the gate) --------------------------------- #
    cited_indices = [int(m.group(1)) - 1 for m in _CITE_RE.finditer(synth.answer)]
    triad = evaluate(
        query=query,
        answer=synth.answer,
        contexts=contexts,
        cited_indices=cited_indices,
        filters=filters,
    )

    if not triad.passed:
        return _refuse(
            request_id=rid, query=query,
            reason=triad.refusal_reason or "triad_failed",
            retrieved_chunk_ids=chunk_ids, triad=triad, t0=t0,
        )

    # --- 4. Audit and return -------------------------------------------- #
    latency_ms = int((time.perf_counter() - t0) * 1000)
    relevance_scores = {f"S{i+1}": c.score_rerank for i, c in enumerate(contexts)}

    postgres.insert_audit(
        {
            "request_id":          rid,
            "query":               query,
            "decomposed":          None,
            "retrieved_chunk_ids": chunk_ids,
            "cited_parent_ids":    [c.parent_id for c in synth.citations],
            "relevance_scores":    relevance_scores,
            "groundedness_score":  triad.groundedness.score,
            "answer_relevance":    triad.answer_relevance,
            "decision":            "answered",
            "refusal_reason":      None,
            "answer":              synth.answer,
            "model_gen":           s.anthropic_gen_model,
            "model_verifier":      s.anthropic_verifier_model,
            "latency_ms":          latency_ms,
        }
    )

    return AnswerResponse(
        request_id=rid,
        answered=True,
        answer=synth.answer,
        citations=_serialize_citations(synth.citations),
        refusal_reason=None,
        grounding={
            "context_relevance":  triad.context_relevance,
            "groundedness_score": triad.groundedness.score,
            "answer_relevance":   triad.answer_relevance,
            "claims": [
                {"claim": v.claim, "label": v.label, "score": v.score}
                for v in triad.groundedness.claims
            ],
            "falsification_survived": triad.falsification.survived,
        },
        retrieved_count=len(contexts),
        latency_ms=latency_ms,
    )
