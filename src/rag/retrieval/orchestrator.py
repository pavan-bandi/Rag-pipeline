"""Retrieval orchestrator. Composes the full pipeline:

  understand → metadata-filter → hybrid_search → rerank → small-to-big

Returns enriched candidates whose `text` is the **parent** chunk (wider
context for the LLM) but whose ranking signal came from the **child**
chunk (precise semantic match).
"""
from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from rag.config import get_settings
from rag.embedding.voyage_client import rerank as cross_rerank
from rag.logging import get_logger
from rag.metrics import retrieval_candidates_count, retrieval_duration_seconds
from rag.retrieval.hybrid_search import (
    Candidate,
    RetrievalFilters,
    hybrid_search,
)
from rag.retrieval.query_understanding import understand
from rag.storage import postgres
from rag.storage import weaviate_client as wv

log = get_logger(__name__)


@dataclass
class RetrievedContext:
    parent_id: str
    doc_id: str
    text: str                # parent text — what the LLM sees
    section_path: str
    title: str
    source_uri: str
    domain: str
    authority_score: float
    score_rerank: float      # the threshold-able signal


def _dedupe_by_parent(cands: list[Candidate]) -> list[Candidate]:
    """Keep only the best child per parent — the LLM gets parent context anyway."""
    best: dict[str, Candidate] = {}
    for c in cands:
        cur = best.get(c.parent_id)
        if cur is None or c.score_fused > cur.score_fused:
            best[c.parent_id] = c
    return sorted(best.values(), key=lambda c: c.score_fused, reverse=True)


def retrieve(
    query: str,
    *,
    filters: RetrievalFilters | None = None,
) -> list[RetrievedContext]:
    s = get_settings()

    # 1. Query understanding (decomposition + HyDE)
    with retrieval_duration_seconds.labels(stage="understand").time():
        u = understand(query)

    # 2. Hybrid retrieval per sub-query, then merge
    client = wv.connect()
    try:
        all_candidates: dict[str, Candidate] = {}
        for sq in u.sub_queries:
            cands = hybrid_search(
                client,
                query_text=sq,
                hyde_text=u.hyde_text if sq == u.original else None,
                filters=filters,
            )
            for c in cands:
                cur = all_candidates.get(c.chunk_id)
                if cur is None or c.score_fused > cur.score_fused:
                    all_candidates[c.chunk_id] = c
    finally:
        client.close()

    merged = list(all_candidates.values())
    merged.sort(key=lambda c: c.score_fused, reverse=True)

    # 3. Small-to-big collapse: at most one child per parent.
    collapsed = _dedupe_by_parent(merged)
    retrieval_candidates_count.labels(stage="post_collapse").observe(len(collapsed))

    # 4. Cross-encoder rerank on the *child* text — the precise signal.
    with retrieval_duration_seconds.labels(stage="rerank").time():
        rerank_input = collapsed[: s.retrieval_top_k_dense + s.retrieval_top_k_sparse]
        if not rerank_input:
            return []
        ranked = cross_rerank(
            query=query,
            candidates=[c.text for c in rerank_input],
            top_k=s.retrieval_rerank_top_n,
        )
        for idx, score in ranked:
            rerank_input[idx].score_rerank = score

    # 5. Threshold gate (first defense against hallucination — drop weak
    # context BEFORE the LLM ever sees it).
    survivors = [
        rerank_input[i]
        for i, sc in ranked
        if sc >= s.retrieval_relevance_threshold
    ]
    retrieval_candidates_count.labels(stage="post_threshold").observe(len(survivors))

    if not survivors:
        return []

    # 6. Hop child → parent for actual generation context.
    parent_ids = [UUID(c.parent_id) for c in survivors]
    parents = postgres.fetch_parents(parent_ids)

    out: list[RetrievedContext] = []
    seen_parents: set[str] = set()
    for c in survivors:
        if c.parent_id in seen_parents:
            continue
        p = parents.get(UUID(c.parent_id))
        if p is None:
            log.warning("retrieve.missing_parent", parent_id=c.parent_id)
            continue
        seen_parents.add(c.parent_id)
        out.append(
            RetrievedContext(
                parent_id=c.parent_id,
                doc_id=c.doc_id,
                text=p["text"],
                section_path=p.get("section_path") or c.section_path,
                title=c.title,
                source_uri=c.source_uri,
                domain=c.domain,
                authority_score=c.authority_score,
                score_rerank=c.score_rerank or 0.0,
            )
        )
    return out
