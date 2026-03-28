"""Public request/response models. Strict validation; never echo
internal field names except where they're load-bearing for clients
(citation parent_id is the only one a client may want)."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


# --- Ingest --------------------------------------------------------------- #


class IngestMetadata(BaseModel):
    source_uri: str = Field(..., min_length=1, max_length=2048)
    domain: str | None = Field(None, max_length=128)
    doc_type: str | None = Field(None, max_length=64)
    language: str | None = Field(None, max_length=16)
    authority_score: float = Field(0.5, ge=0.0, le=1.0)
    date_published: datetime | None = None
    extra: dict | None = None


class IngestResponse(BaseModel):
    doc_id: str
    status: str
    chunks_indexed: int
    duplicate_of: str | None = None


# --- Query ---------------------------------------------------------------- #


class QueryFilters(BaseModel):
    domain: str | None = None
    doc_type: str | None = None
    language: str | None = None
    date_from: datetime | None = None
    date_to: datetime | None = None
    min_authority: float | None = Field(None, ge=0.0, le=1.0)
    include_superseded: bool = False


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4096)
    filters: QueryFilters | None = None


class CitationOut(BaseModel):
    marker: str
    parent_id: str
    doc_id: str
    title: str
    source_uri: str
    section_path: str


class GroundingOut(BaseModel):
    context_relevance: float | None = None
    groundedness_score: float | None = None
    answer_relevance: float | None = None
    has_contradiction: bool | None = None
    falsification_survived: bool | None = None
    claims: list[dict] | None = None
    counter_evidence: list[dict] | None = None


class QueryResponse(BaseModel):
    request_id: str
    answered: bool
    answer: str | None
    citations: list[CitationOut]
    refusal_reason: str | None
    grounding: GroundingOut
    retrieved_count: int
    latency_ms: int
