"""Ingest routes.

Two paths:
  * POST /ingest/sync  — block until indexed (small docs, debugging)
  * POST /ingest/async — enqueue Celery task, return job id (production)

Files travel as multipart so we don't have to base64-blob 10MB PDFs.
"""
from __future__ import annotations

import json
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from rag.api.schemas import IngestMetadata, IngestResponse
from rag.ingestion.pipeline import IngestRequest, ingest as run_ingest
from rag.logging import get_logger
from rag.workers.ingestion_tasks import ingest_task

log = get_logger(__name__)
router = APIRouter()


def _build_request(file: UploadFile, data: bytes, meta_json: str) -> IngestRequest:
    try:
        meta = IngestMetadata(**json.loads(meta_json))
    except (json.JSONDecodeError, ValueError) as e:
        raise HTTPException(status_code=400, detail=f"invalid metadata: {e}") from e

    return IngestRequest(
        filename=file.filename or "uploaded",
        data=data,
        source_uri=meta.source_uri,
        domain=meta.domain,
        doc_type=meta.doc_type,
        language=meta.language,
        authority_score=meta.authority_score,
        date_published=meta.date_published,
        extra_metadata=meta.extra,
        mimetype=file.content_type,
    )


@router.post("/sync", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_sync(
    file: Annotated[UploadFile, File(...)],
    metadata: Annotated[str, Form(...)],
) -> IngestResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    req = _build_request(file, data, metadata)

    result = run_ingest(req)
    return IngestResponse(
        doc_id=result.doc_id,
        status=result.status,
        chunks_indexed=result.chunks_indexed,
        duplicate_of=result.duplicate_of,
    )


@router.post("/async", status_code=status.HTTP_202_ACCEPTED)
async def ingest_async(
    file: Annotated[UploadFile, File(...)],
    metadata: Annotated[str, Form(...)],
) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")

    # Validate before queueing so bad metadata fails fast.
    _build_request(file, data, metadata)

    task = ingest_task.delay(
        filename=file.filename or "uploaded",
        data=data,
        metadata_json=metadata,
        mimetype=file.content_type,
    )
    return {"job_id": task.id, "status": "queued"}
