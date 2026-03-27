"""Adversarial / falsification retrieval.

Treat the draft answer as a hypothesis. For each claim, generate a
contrastive query designed to surface counter-evidence (negations,
exceptions, retractions). If retrieval *with that contrastive query*
turns up content that contradicts the claim — verified via NLI — the
answer is rejected.

This is the FVA-RAG idea: an answer must survive active falsification,
not merely confirm itself.
"""
from __future__ import annotations

from dataclasses import dataclass

from rag.config import get_settings
from rag.generation.claude_client import call_verifier
from rag.generation.prompts import FALSIFICATION_QUERY_SYSTEM
from rag.grounding.nli_checker import verify_claim
from rag.logging import get_logger
from rag.retrieval.hybrid_search import RetrievalFilters, hybrid_search
from rag.storage import weaviate_client as wv

log = get_logger(__name__)


@dataclass
class FalsificationResult:
    survived: bool
    counter_evidence: list[dict]   # serializable for audit log


def _counter_query(claim: str) -> str:
    return call_verifier(
        system=FALSIFICATION_QUERY_SYSTEM,
        user=claim,
        max_tokens=80,
        cache_system=True,
    ).strip().strip('"')


def attempt_falsification(
    claims: list[str],
    *,
    filters: RetrievalFilters | None = None,
    per_claim_top_k: int = 5,
) -> FalsificationResult:
    s = get_settings()
    if not s.grounding_falsification_enabled or not claims:
        return FalsificationResult(survived=True, counter_evidence=[])

    counter_evidence: list[dict] = []
    survived = True

    client = wv.connect()
    try:
        for claim in claims:
            try:
                cq = _counter_query(claim)
            except Exception as e:  # noqa: BLE001
                log.warning("falsification.cq_failed", error=str(e))
                continue
            if not cq:
                continue

            cands = hybrid_search(
                client, query_text=cq, hyde_text=None, filters=filters,
            )[:per_claim_top_k]
            if not cands:
                continue

            for c in cands:
                v = verify_claim(claim, c.text)
                if v.label == "contradicted" and v.score >= 0.5:
                    survived = False
                    counter_evidence.append(
                        {
                            "claim": claim,
                            "counter_query": cq,
                            "evidence_snippet": c.text[:400],
                            "source_uri": c.source_uri,
                            "doc_id": c.doc_id,
                            "score": v.score,
                            "rationale": v.rationale,
                        }
                    )
                    # one solid contradiction per claim is enough
                    break
    finally:
        client.close()

    log.info(
        "falsification.done",
        survived=survived,
        contradictions=len(counter_evidence),
    )
    return FalsificationResult(survived=survived, counter_evidence=counter_evidence)
