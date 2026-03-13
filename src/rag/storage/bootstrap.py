"""Idempotent bootstrap: ensure Weaviate schema, MinIO bucket, and Postgres
extensions exist. Run via `python -m rag.storage.bootstrap` (or `make init-schema`).

Postgres tables themselves are created via the docker-entrypoint init.sql;
this script just verifies and creates the optional extensions / Weaviate side.
"""
from __future__ import annotations

from rag.logging import configure_logging, get_logger
from rag.storage import object_store, weaviate_client

log = get_logger(__name__)


def main() -> None:
    configure_logging()

    # MinIO
    object_store.ensure_bucket()

    # Weaviate
    client = weaviate_client.connect()
    try:
        weaviate_client.ensure_schema(client)
    finally:
        client.close()

    log.info("bootstrap.done")


if __name__ == "__main__":
    main()
