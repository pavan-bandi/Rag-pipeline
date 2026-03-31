"""Celery app + global config. Workers register tasks via `imports`."""
from __future__ import annotations

from celery import Celery

from rag.config import get_settings
from rag.logging import configure_logging

configure_logging()
_settings = get_settings()

celery_app = Celery(
    "rag",
    broker=_settings.celery_broker_url,
    backend=_settings.celery_result_backend,
    include=["rag.workers.ingestion_tasks"],
)

celery_app.conf.update(
    task_serializer="pickle",            # raw bytes pass through cleanly
    result_serializer="json",
    accept_content=["pickle", "json"],
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,        # fairness over throughput; ingest tasks are heavy
    broker_connection_retry_on_startup=True,
    task_default_queue="ingestion",
    task_routes={
        "rag.workers.ingestion_tasks.ingest_task": {"queue": "ingestion"},
    },
    task_time_limit=900,
    task_soft_time_limit=840,
    result_expires=3600 * 24,
)
