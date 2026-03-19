"""End-to-end ingestion orchestrator. Idempotent, transactional at the
document boundary.

Flow:
    bytes → parse → dedupe → store raw → chunk → embed → index → mark indexed

Failures at any step mark the document `failed` and re-raise. The Celery
worker is responsible for retry policy; we don't retry inside here.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from rag.embedding.voyage_client import embed_passages
from rag.ingestion import dedupe
from rag.ingestion.chunker import chunk_document
from rag.ingestion.parser import parse
from rag.logging import get_logger
from rag.metrics import (
    ingest_chunks_total,
    ingest_dedupe_skipped_total,
    ingest_documents_total,
    ingest_duration_seconds,
)
from rag.storage import object_store, postgres
from rag.storage import weaviate_client as wv

log = get_logger(__name__)


@dataclass
class IngestRequest:
    filename: str
    data: bytes
    source_uri: str
    domain: str | None = None
    doc_type: str | None = None
    language: str | None = None
    authority_score: float = 0.5
    date_published: datetime | None = None
    extra_metadata: dict[str, Any] | None = None
    mimetype: str | None = None


@dataclass
class IngestResult:
    doc_id: str
    status: str                 # indexed|exact_duplicate|near_duplicate|failed
    chunks_indexed: int
    duplicate_of: str | None = None


def ingest(req: IngestRequest) -> IngestResult:
    t0 = time.perf_counter()
    log.info("ingest.start", filename=req.filename, source_uri=req.source_uri)

    # 1. Parse
    with ingest_duration_seconds.labels(stage="parse").time():
        parsed = parse(req.filename, req.data, req.mimetype)

    if not parsed.text or len(parsed.text.strip()) < 32:
        ingest_documents_total.labels(status="empty").inc()
        return IngestResult(doc_id="", status="failed", chunks_indexed=0)

    # 2. Dedupe (exact + near)
    with ingest_duration_seconds.labels(stage="dedupe").time():
        dup = dedupe.check_duplicate(parsed.text, req.domain)

    if dup.is_exact_dup:
        ingest_dedupe_skipped_total.labels(reason="exact").inc()
        ingest_documents_total.labels(status="exact_duplicate").inc()
        return IngestResult(
            doc_id=dup.exact_doc_id or "",
            status="exact_duplicate",
            chunks_indexed=0,
            duplicate_of=dup.exact_doc_id,
        )
    if dup.is_near_dup:
        ingest_dedupe_skipped_total.labels(reason="near").inc()
        ingest_documents_total.labels(status="near_duplicate").inc()
        log.info("ingest.near_dup", near=dup.near_doc_id)
        return IngestResult(
            doc_id="",
            status="near_duplicate",
            chunks_indexed=0,
            duplicate_of=dup.near_doc_id,
        )

    # 3. Store raw bytes (content-addressed)
    with ingest_duration_seconds.labels(stage="object_store").time():
        object_key = object_store.put_document(
            content_sha256=dup.sha256,
            data=req.data,
            content_type=req.mimetype or "application/octet-stream",
        )

    # 4. Insert document row
    doc_id = postgres.insert_document(
        source_uri=req.source_uri,
        object_key=object_key,
        content_sha256=dup.sha256,
        minhash=dup.minhash_bytes,
        title=parsed.title,
        domain=req.domain,
        doc_type=req.doc_type,
        language=req.language or parsed.language,
        authority_score=req.authority_score,
        date_published=req.date_published,
        metadata={**(req.extra_metadata or {}), **parsed.metadata},
    )
    doc_id_str = str(doc_id)

    try:
        # 5. Chunk
        with ingest_duration_seconds.labels(stage="chunk").time():
            parents, children = chunk_document(doc_id=doc_id_str, sections=parsed.sections)

        if not children:
            postgres.mark_document_failed(doc_id, "no_chunks")
            ingest_documents_total.labels(status="empty_chunks").inc()
            return IngestResult(doc_id=doc_id_str, status="failed", chunks_indexed=0)

        # 6. Persist parent chunks
        postgres.insert_parent_chunks([asdict(p) for p in parents])

        # 7. Embed children
        with ingest_duration_seconds.labels(stage="embed").time():
            vectors = embed_passages([c.text for c in children])

        # 8. Bulk upsert into Weaviate
        with ingest_duration_seconds.labels(stage="index").time():
            client = wv.connect()
            try:
                payloads = []
                ingested_at = datetime.now(timezone.utc).isoformat()
                for c in children:
                    payloads.append(
                        {
                            "chunk_id":      c.chunk_id,
                            "doc_id":        c.doc_id,
                            "parent_id":     c.parent_id,
                            "ordinal":       c.ordinal,
                            "text":          c.text,
                            "domain":        req.domain or "",
                            "doc_type":      req.doc_type or "",
                            "language":      (req.language or parsed.language) or "",
                            "section_path":  c.section_path,
                            "date_published": (
                                req.date_published.isoformat()
                                if req.date_published
                                else None
                            ),
                            "authority_score": req.authority_score,
                            "title":         parsed.title or "",
                            "source_uri":    req.source_uri,
                            "superseded":    False,
                            "ingested_at":   ingested_at,
                        }
                    )
                written = wv.upsert_chunks(client, payloads, vectors)
            finally:
                client.close()

        # 9. Mark indexed
        postgres.mark_document_indexed(doc_id)
        ingest_chunks_total.labels(kind="child").inc(written)
        ingest_chunks_total.labels(kind="parent").inc(len(parents))
        ingest_documents_total.labels(status="indexed").inc()

        log.info(
            "ingest.done",
            doc_id=doc_id_str,
            children=written,
            parents=len(parents),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
        return IngestResult(doc_id=doc_id_str, status="indexed", chunks_indexed=written)

    except Exception:
        postgres.mark_document_failed(doc_id, "pipeline_error")
        ingest_documents_total.labels(status="failed").inc()
        log.exception("ingest.failed", doc_id=doc_id_str)
        raise
