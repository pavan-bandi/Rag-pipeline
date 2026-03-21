"""Hybrid retrieval: dense (Voyage vector) + sparse (Weaviate BM25), fused
with Reciprocal Rank Fusion.

Why RRF? Score scales between cosine similarity and BM25 are not
comparable. RRF only uses *rank position*, so we don't need to tune
score normalization. It's the boring, durable choice.

Pre-filter via Weaviate `Filter` — at 10M docs you can't afford to ANN
across the whole corpus. Cuts the candidate pool by 10–100× before
either dense or sparse stages run.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import weaviate.classes as wvc
from weaviate.client import WeaviateClient

from rag.config import get_settings
from rag.embedding.voyage_client import embed_query
from rag.logging import get_logger
from rag.metrics import retrieval_candidates_count, retrieval_duration_seconds

log = get_logger(__name__)


@dataclass
class Candidate:
    chunk_id: str
    doc_id: str
    parent_id: str
    text: str
    section_path: str
    title: str
    source_uri: str
    domain: str
    authority_score: float
    score_dense: float = 0.0
    score_sparse: float = 0.0
    score_fused: float = 0.0
    score_rerank: float | None = None


@dataclass
class RetrievalFilters:
    domain: str | None = None
    doc_type: str | None = None
    language: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    min_authority: float | None = None
    include_superseded: bool = False


def _build_filter(f: RetrievalFilters | None) -> Any | None:
    if f is None:
        f = RetrievalFilters()
    parts = []
    if not f.include_superseded:
        parts.append(wvc.query.Filter.by_property("superseded").equal(False))
    if f.domain:
        parts.append(wvc.query.Filter.by_property("domain").equal(f.domain))
    if f.doc_type:
        parts.append(wvc.query.Filter.by_property("doc_type").equal(f.doc_type))
    if f.language:
        parts.append(wvc.query.Filter.by_property("language").equal(f.language))
    if f.date_from:
        parts.append(wvc.query.Filter.by_property("date_published").greater_or_equal(f.date_from))
    if f.date_to:
        parts.append(wvc.query.Filter.by_property("date_published").less_or_equal(f.date_to))
    if f.min_authority is not None:
        parts.append(wvc.query.Filter.by_property("authority_score").greater_or_equal(f.min_authority))
    if not parts:
        return None
    return wvc.query.Filter.all_of(parts)


def _to_candidate(obj) -> Candidate:
    p = obj.properties
    return Candidate(
        chunk_id=str(p.get("chunk_id") or obj.uuid),
        doc_id=str(p.get("doc_id") or ""),
        parent_id=str(p.get("parent_id") or ""),
        text=p.get("text") or "",
        section_path=p.get("section_path") or "",
        title=p.get("title") or "",
        source_uri=p.get("source_uri") or "",
        domain=p.get("domain") or "",
        authority_score=float(p.get("authority_score") or 0.0),
    )


def dense_search(
    client: WeaviateClient,
    *,
    query_text: str,
    hyde_text: str | None,
    top_k: int,
    filters: RetrievalFilters | None,
) -> list[Candidate]:
    """ANN search via Voyage embedding.

    If HyDE is enabled and a hypothetical passage was generated, we
    average the query embedding and the HyDE embedding 50/50 — known to
    improve recall without sacrificing precision when both are present.
    """
    s = get_settings()
    col = client.collections.get(s.weaviate_collection)

    qvec = embed_query(query_text)
    if hyde_text:
        hvec = embed_query(hyde_text)
        # Mean-pool — both vectors are already L2-normalized by Voyage.
        qvec = [(a + b) / 2.0 for a, b in zip(qvec, hvec, strict=True)]

    res = col.query.near_vector(
        near_vector=qvec,
        limit=top_k,
        filters=_build_filter(filters),
        return_metadata=wvc.query.MetadataQuery(distance=True, score=True),
        return_properties=[
            "chunk_id", "doc_id", "parent_id", "text",
            "section_path", "title", "source_uri", "domain", "authority_score",
        ],
    )
    out: list[Candidate] = []
    for o in res.objects:
        c = _to_candidate(o)
        # cosine distance → similarity in [0,1]; lower distance is better
        d = o.metadata.distance if o.metadata and o.metadata.distance is not None else 1.0
        c.score_dense = max(0.0, 1.0 - float(d))
        out.append(c)
    return out


def sparse_search(
    client: WeaviateClient,
    *,
    query_text: str,
    top_k: int,
    filters: RetrievalFilters | None,
) -> list[Candidate]:
    """BM25 over the `text` field — Weaviate handles tokenization."""
    s = get_settings()
    col = client.collections.get(s.weaviate_collection)

    res = col.query.bm25(
        query=query_text,
        query_properties=["text", "title"],
        limit=top_k,
        filters=_build_filter(filters),
        return_metadata=wvc.query.MetadataQuery(score=True),
        return_properties=[
            "chunk_id", "doc_id", "parent_id", "text",
            "section_path", "title", "source_uri", "domain", "authority_score",
        ],
    )
    out: list[Candidate] = []
    for o in res.objects:
        c = _to_candidate(o)
        c.score_sparse = float(o.metadata.score) if o.metadata and o.metadata.score else 0.0
        out.append(c)
    return out


def reciprocal_rank_fusion(
    dense: list[Candidate],
    sparse: list[Candidate],
    *,
    k: int,
) -> list[Candidate]:
    """Standard RRF: score(d) = sum_over_lists 1/(k + rank(d, list))."""
    by_id: dict[str, Candidate] = {}

    def _accumulate(lst: list[Candidate], score_field: str) -> None:
        for rank, cand in enumerate(lst, start=1):
            existing = by_id.get(cand.chunk_id)
            if existing is None:
                by_id[cand.chunk_id] = cand
                existing = cand
            else:
                # carry forward whichever score we just computed
                if score_field == "score_dense":
                    existing.score_dense = max(existing.score_dense, cand.score_dense)
                else:
                    existing.score_sparse = max(existing.score_sparse, cand.score_sparse)
            existing.score_fused += 1.0 / (k + rank)

    _accumulate(dense, "score_dense")
    _accumulate(sparse, "score_sparse")

    fused = sorted(by_id.values(), key=lambda c: c.score_fused, reverse=True)
    return fused


def hybrid_search(
    client: WeaviateClient,
    *,
    query_text: str,
    hyde_text: str | None,
    filters: RetrievalFilters | None = None,
) -> list[Candidate]:
    s = get_settings()

    with retrieval_duration_seconds.labels(stage="dense").time():
        dense = dense_search(
            client,
            query_text=query_text,
            hyde_text=hyde_text,
            top_k=s.retrieval_top_k_dense,
            filters=filters,
        )
    retrieval_candidates_count.labels(stage="dense").observe(len(dense))

    with retrieval_duration_seconds.labels(stage="sparse").time():
        sparse = sparse_search(
            client,
            query_text=query_text,
            top_k=s.retrieval_top_k_sparse,
            filters=filters,
        )
    retrieval_candidates_count.labels(stage="sparse").observe(len(sparse))

    with retrieval_duration_seconds.labels(stage="rrf").time():
        fused = reciprocal_rank_fusion(dense, sparse, k=s.retrieval_rrf_k)
    retrieval_candidates_count.labels(stage="rrf").observe(len(fused))

    log.info(
        "retrieval.hybrid",
        dense=len(dense),
        sparse=len(sparse),
        fused=len(fused),
    )
    return fused
