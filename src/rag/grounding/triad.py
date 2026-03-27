"""RAG Triad: context relevance, groundedness, answer relevance.

Each metric guards a different boundary. All three must pass for the
answer to be served. This is the contract that makes "zero hallucination"
operationally meaningful — every claim is relevance-gated, citation-tied,
NLI-verified, and falsification-tested.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from rag.config import get_settings
from rag.generation.claude_client import call_verifier
from rag.generation.prompts import ANSWER_RELEVANCE_SYSTEM
from rag.grounding.falsification import FalsificationResult, attempt_falsification
from rag.grounding.nli_checker import GroundednessResult, check_groundedness
from rag.logging import get_logger
from rag.metrics import grounding_decisions_total
from rag.retrieval.hybrid_search import RetrievalFilters
from rag.retrieval.orchestrator import RetrievedContext

log = get_logger(__name__)


@dataclass
class TriadResult:
    passed: bool
    refusal_reason: str | None
    context_relevance: float        # mean rerank score across cited contexts
    groundedness: GroundednessResult
    answer_relevance: float
    falsification: FalsificationResult


def _answer_relevance(query: str, answer: str) -> float:
    raw = call_verifier(
        system=ANSWER_RELEVANCE_SYSTEM,
        user=f"QUESTION:\n{query}\n\nANSWER:\n{answer}",
        max_tokens=120,
        cache_system=True,
    ).strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        return max(0.0, min(1.0, float(json.loads(raw).get("score", 0.0))))
    except (json.JSONDecodeError, TypeError, ValueError):
        return 0.0


def evaluate(
    *,
    query: str,
    answer: str,
    contexts: list[RetrievedContext],
    cited_indices: list[int],
    filters: RetrievalFilters | None = None,
) -> TriadResult:
    s = get_settings()

    # 1. Context relevance: mean rerank score over the chunks we actually cited.
    cited = [contexts[i] for i in cited_indices if 0 <= i < len(contexts)]
    if cited:
        context_relevance = sum(c.score_rerank for c in cited) / len(cited)
    else:
        context_relevance = 0.0

    # 2. Groundedness: per-claim NLI.
    groundedness = check_groundedness(answer, cited or contexts)

    # 3. Answer relevance.
    answer_relevance = _answer_relevance(query, answer)

    # 4. Falsification (best-effort; treats failure to find counter-evidence
    # as success — the gate is "no contradiction surfaced").
    claim_texts = [v.claim for v in groundedness.claims if v.claim]
    falsification = attempt_falsification(claim_texts, filters=filters)

    # --- Gate ---
    if context_relevance < s.retrieval_relevance_threshold:
        grounding_decisions_total.labels(decision="refused_low_context").inc()
        return TriadResult(
            passed=False,
            refusal_reason="low_context_relevance",
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            falsification=falsification,
        )
    if groundedness.has_contradiction:
        grounding_decisions_total.labels(decision="refused_contradiction").inc()
        return TriadResult(
            passed=False,
            refusal_reason="claim_contradicted_by_context",
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            falsification=falsification,
        )
    if groundedness.score < s.grounding_nli_threshold:
        grounding_decisions_total.labels(decision="refused_low_groundedness").inc()
        return TriadResult(
            passed=False,
            refusal_reason="low_groundedness",
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            falsification=falsification,
        )
    if not falsification.survived:
        grounding_decisions_total.labels(decision="refused_falsified").inc()
        return TriadResult(
            passed=False,
            refusal_reason="counter_evidence_found",
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            falsification=falsification,
        )
    if answer_relevance < 0.5:
        grounding_decisions_total.labels(decision="refused_off_topic").inc()
        return TriadResult(
            passed=False,
            refusal_reason="answer_off_topic",
            context_relevance=context_relevance,
            groundedness=groundedness,
            answer_relevance=answer_relevance,
            falsification=falsification,
        )

    grounding_decisions_total.labels(decision="passed").inc()
    return TriadResult(
        passed=True,
        refusal_reason=None,
        context_relevance=context_relevance,
        groundedness=groundedness,
        answer_relevance=answer_relevance,
        falsification=falsification,
    )
