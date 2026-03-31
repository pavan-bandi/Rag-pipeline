"""Celery tasks. Thin wrappers — the actual logic lives in `rag.ingestion.pipeline`."""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from celery import Task
from celery.utils.log import get_task_logger

from rag.api.schemas import IngestMetadata
from rag.ingestion.pipeline import IngestRequest, ingest
from rag.workers.celery_app import celery_app

log = get_task_logger(__name__)


class TolerantTask(Task):
    autoretry_for = (Exception,)
    retry_backoff = True
    retry_backoff_max = 600
    retry_jitter = True
    max_retries = 5


@celery_app.task(bind=True, base=TolerantTask, name="rag.workers.ingestion_tasks.ingest_task")
def ingest_task(
    self: Task,
    *,
    filename: str,
    data: bytes,
    metadata_json: str,
    mimetype: str | None,
) -> dict[str, Any]:
    meta = IngestMetadata(**json.loads(metadata_json))
    req = IngestRequest(
        filename=filename,
        data=data,
        source_uri=meta.source_uri,
        domain=meta.domain,
        doc_type=meta.doc_type,
        language=meta.language,
        authority_score=meta.authority_score,
        date_published=meta.date_published,
        extra_metadata=meta.extra,
        mimetype=mimetype,
    )
    log.info("ingest_task.start filename=%s source=%s", filename, meta.source_uri)
    result = ingest(req)
    return asdict(result)
