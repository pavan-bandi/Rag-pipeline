"""Voyage AI embeddings + reranker.

Voyage exposes asymmetric `input_type`s — "document" for ingestion and
"query" for retrieval. Using the wrong one for either side is the most
common quality regression in production RAG systems, so we expose two
explicit functions instead of one polymorphic one.

Batching: the Voyage API caps tokens per call. We batch greedily by
token-count to maximize throughput without hitting the cap. Failures are
retried with exponential backoff via tenacity; the 429 retry budget is
generous because at ingest time we'd rather be slow than drop chunks.
"""
from __future__ import annotations

from typing import Literal

import voyageai
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from rag.config import get_settings
from rag.logging import get_logger

log = get_logger(__name__)

# Voyage caps. Conservative; Voyage may raise these.
_MAX_TOKENS_PER_CALL = 120_000
_MAX_TEXTS_PER_CALL = 128


_client: voyageai.Client | None = None


def _get_client() -> voyageai.Client:
    global _client
    if _client is None:
        s = get_settings()
        if not s.voyage_api_key:
            raise RuntimeError("VOYAGE_API_KEY is not set")
        _client = voyageai.Client(api_key=s.voyage_api_key)
    return _client


# --------------------------------------------------------------------------- #
# Embeddings                                                                  #
# --------------------------------------------------------------------------- #


@retry(
    reraise=True,
    stop=stop_after_attempt(6),
    wait=wait_exponential(multiplier=1, min=1, max=30),
    retry=retry_if_exception_type(Exception),
)
def _embed_call(
    texts: list[str], input_type: Literal["document", "query"], model: str, dim: int
) -> list[list[float]]:
    client = _get_client()
    resp = client.embed(
        texts,
        model=model,
        input_type=input_type,
        output_dimension=dim,
        truncation=True,
    )
    return resp.embeddings


def _batched(texts: list[str], approx_tokens_per_text: int = 400) -> list[list[str]]:
    """Greedy token-budgeted batching.

    We don't tokenize precisely — the goal is to stay safely under the
    Voyage cap, not to maximize utilization to the byte.
    """
    batches: list[list[str]] = []
    cur: list[str] = []
    cur_tok = 0
    cur_n = 0
    for t in texts:
        est = max(1, len(t) // 4)  # rough char→token
        est = min(est, _MAX_TOKENS_PER_CALL)
        if (cur_tok + est > _MAX_TOKENS_PER_CALL) or cur_n >= _MAX_TEXTS_PER_CALL:
            if cur:
                batches.append(cur)
            cur, cur_tok, cur_n = [], 0, 0
        cur.append(t)
        cur_tok += est
        cur_n += 1
    if cur:
        batches.append(cur)
    return batches


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed *documents* (ingestion-side). Use `input_type='document'`."""
    if not texts:
        return []
    s = get_settings()
    out: list[list[float]] = []
    for batch in _batched(texts):
        out.extend(
            _embed_call(batch, input_type="document", model=s.voyage_embed_model, dim=s.voyage_embed_dim)
        )
    return out


def embed_query(text: str) -> list[float]:
    """Embed a *query* (retrieval-side). Use `input_type='query'`."""
    s = get_settings()
    res = _embed_call([text], input_type="query", model=s.voyage_embed_model, dim=s.voyage_embed_dim)
    return res[0]


# --------------------------------------------------------------------------- #
# Reranker (cross-encoder)                                                    #
# --------------------------------------------------------------------------- #


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=15),
)
def rerank(query: str, candidates: list[str], top_k: int) -> list[tuple[int, float]]:
    """Cross-encoder rerank. Returns [(orig_index, score), ...] sorted desc.

    `score` is a relevance probability in [0, 1] — usable as the
    threshold for the relevance gate downstream.
    """
    if not candidates:
        return []
    s = get_settings()
    client = _get_client()
    resp = client.rerank(
        query=query,
        documents=candidates,
        model=s.voyage_rerank_model,
        top_k=min(top_k, len(candidates)),
        truncation=True,
    )
    out: list[tuple[int, float]] = []
    for r in resp.results:
        out.append((r.index, float(r.relevance_score)))
    out.sort(key=lambda x: x[1], reverse=True)
    return out
