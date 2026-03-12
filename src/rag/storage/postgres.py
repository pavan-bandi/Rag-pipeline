"""Postgres connection pool + thin DAOs.

We deliberately avoid an ORM for hot paths — psycopg row factories give us
typed dicts with no object construction overhead. SQLAlchemy is in the
dependencies but reserved for migrations (Alembic). Every query that
touches user data is parameterized.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from rag.config import get_settings
from rag.logging import get_logger

log = get_logger(__name__)

_pool: ConnectionPool | None = None


def get_pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        s = get_settings()
        _pool = ConnectionPool(
            conninfo=s.postgres_dsn,
            min_size=s.postgres_pool_min if hasattr(s, "postgres_pool_min") else 2,
            max_size=s.postgres_pool_max if hasattr(s, "postgres_pool_max") else 20,
            kwargs={"row_factory": dict_row, "autocommit": False},
            open=False,
        )
        _pool.open(wait=True, timeout=30)
    return _pool


@contextmanager
def conn():
    pool = get_pool()
    with pool.connection() as c:
        yield c


# --------------------------------------------------------------------------- #
# Documents                                                                   #
# --------------------------------------------------------------------------- #


def insert_document(
    *,
    source_uri: str,
    object_key: str,
    content_sha256: str,
    minhash: bytes | None,
    title: str | None,
    domain: str | None,
    doc_type: str | None,
    language: str | None,
    authority_score: float,
    date_published: Any,
    metadata: dict,
) -> UUID:
    """Insert a new document; ON CONFLICT (sha256) DO NOTHING returns existing id."""
    with conn() as c, c.cursor() as cur:
        cur.execute(
            """
            INSERT INTO documents (
                source_uri, object_key, content_sha256, minhash, title, domain,
                doc_type, language, authority_score, date_published, metadata, status
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
            ON CONFLICT (content_sha256) DO UPDATE SET source_uri = EXCLUDED.source_uri
            RETURNING doc_id
            """,
            (
                source_uri, object_key, content_sha256, minhash, title, domain,
                doc_type, language, authority_score, date_published,
                json.dumps(metadata),
            ),
        )
        row = cur.fetchone()
        c.commit()
        return row["doc_id"]


def mark_document_indexed(doc_id: UUID) -> None:
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "UPDATE documents SET status='indexed', indexed_at=now() WHERE doc_id=%s",
            (doc_id,),
        )
        c.commit()


def mark_document_failed(doc_id: UUID, _reason: str) -> None:
    with conn() as c, c.cursor() as cur:
        cur.execute("UPDATE documents SET status='failed' WHERE doc_id=%s", (doc_id,))
        c.commit()


def mark_document_superseded(doc_id: UUID, by: UUID) -> None:
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "UPDATE documents SET status='superseded', superseded_by=%s WHERE doc_id=%s",
            (by, doc_id),
        )
        c.commit()


def get_doc_by_sha(sha256: str) -> dict | None:
    with conn() as c, c.cursor() as cur:
        cur.execute("SELECT * FROM documents WHERE content_sha256=%s", (sha256,))
        return cur.fetchone()


def get_minhashes(domain: str | None = None) -> list[tuple[UUID, bytes]]:
    """Pull existing minhashes for near-dup detection. Filter by domain to keep
    the in-memory LSH index bounded."""
    sql = "SELECT doc_id, minhash FROM documents WHERE minhash IS NOT NULL AND status='indexed'"
    args: tuple = ()
    if domain:
        sql += " AND domain=%s"
        args = (domain,)
    with conn() as c, c.cursor() as cur:
        cur.execute(sql, args)
        return [(r["doc_id"], r["minhash"]) for r in cur.fetchall()]


# --------------------------------------------------------------------------- #
# Parent chunks                                                               #
# --------------------------------------------------------------------------- #


def insert_parent_chunks(rows: list[dict]) -> None:
    if not rows:
        return
    with conn() as c, c.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO parent_chunks (parent_id, doc_id, ordinal, text, token_count, section_path)
            VALUES (%(parent_id)s, %(doc_id)s, %(ordinal)s, %(text)s, %(token_count)s, %(section_path)s)
            ON CONFLICT (doc_id, ordinal) DO NOTHING
            """,
            rows,
        )
        c.commit()


def fetch_parents(parent_ids: list[UUID]) -> dict[UUID, dict]:
    if not parent_ids:
        return {}
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "SELECT parent_id, doc_id, text, section_path FROM parent_chunks WHERE parent_id = ANY(%s)",
            (parent_ids,),
        )
        return {r["parent_id"]: r for r in cur.fetchall()}


# --------------------------------------------------------------------------- #
# Audit + refusals                                                            #
# --------------------------------------------------------------------------- #


def insert_audit(row: dict) -> UUID:
    with conn() as c, c.cursor() as cur:
        cur.execute(
            """
            INSERT INTO query_audit (
                request_id, query, decomposed, retrieved_chunk_ids, cited_parent_ids,
                relevance_scores, groundedness_score, answer_relevance,
                decision, refusal_reason, answer, model_gen, model_verifier, latency_ms
            ) VALUES (
                %(request_id)s, %(query)s, %(decomposed)s, %(retrieved_chunk_ids)s,
                %(cited_parent_ids)s, %(relevance_scores)s, %(groundedness_score)s,
                %(answer_relevance)s, %(decision)s, %(refusal_reason)s, %(answer)s,
                %(model_gen)s, %(model_verifier)s, %(latency_ms)s
            ) RETURNING audit_id
            """,
            {
                **row,
                "decomposed":          psycopg.types.json.Json(row.get("decomposed")),
                "retrieved_chunk_ids": psycopg.types.json.Json(row.get("retrieved_chunk_ids")),
                "cited_parent_ids":    psycopg.types.json.Json(row.get("cited_parent_ids")),
                "relevance_scores":    psycopg.types.json.Json(row.get("relevance_scores")),
            },
        )
        audit_id = cur.fetchone()["audit_id"]
        c.commit()
        return audit_id


def insert_refusal(audit_id: UUID, query: str, reason: str) -> None:
    with conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO refusal_log (audit_id, query, reason) VALUES (%s, %s, %s)",
            (audit_id, query, reason),
        )
        c.commit()
