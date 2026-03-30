"""Query route. The whole hallucination-suppression pipeline runs here."""
from __future__ import annotations

from fastapi import APIRouter, Request

from rag.answer import answer as run_answer
from rag.api.schemas import CitationOut, GroundingOut, QueryRequest, QueryResponse
from rag.retrieval.hybrid_search import RetrievalFilters

router = APIRouter()


def _to_filters(req: QueryRequest) -> RetrievalFilters | None:
    f = req.filters
    if f is None:
        return None
    return RetrievalFilters(
        domain=f.domain,
        doc_type=f.doc_type,
        language=f.language,
        date_from=f.date_from.isoformat() if f.date_from else None,
        date_to=f.date_to.isoformat() if f.date_to else None,
        min_authority=f.min_authority,
        include_superseded=f.include_superseded,
    )


@router.post("", response_model=QueryResponse)
def post_query(req: QueryRequest, request: Request) -> QueryResponse:
    request_id = request.headers.get("x-request-id")
    res = run_answer(req.query, filters=_to_filters(req), request_id=request_id)
    return QueryResponse(
        request_id=res.request_id,
        answered=res.answered,
        answer=res.answer,
        citations=[CitationOut(**c) for c in res.citations],
        refusal_reason=res.refusal_reason,
        grounding=GroundingOut(**res.grounding),
        retrieved_count=res.retrieved_count,
        latency_ms=res.latency_ms,
    )
