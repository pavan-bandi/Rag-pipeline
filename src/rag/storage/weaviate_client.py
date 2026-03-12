"""Weaviate v4 client. Holds the Chunks collection: vector + BM25 + payload.

We bring our own vectors (Voyage), so the collection is configured with
`vectorizer=none`. BM25 is enabled per-field. Metadata fields are indexed
for `filter` so we can pre-filter to a few hundred thousand candidates
before ANN search even runs — the only realistic path at 10M docs.
"""
from __future__ import annotations

from typing import Any

import weaviate
import weaviate.classes as wvc
from weaviate.classes.config import (
    Configure,
    DataType,
    Property,
    Tokenization,
    VectorDistances,
)
from weaviate.client import WeaviateClient

from rag.config import Settings, get_settings
from rag.logging import get_logger

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Connection                                                                  #
# --------------------------------------------------------------------------- #


def connect(settings: Settings | None = None) -> WeaviateClient:
    """Open a Weaviate v4 connection. Caller is responsible for `.close()`."""
    s = settings or get_settings()
    client = weaviate.connect_to_custom(
        http_host=s.weaviate_host,
        http_port=s.weaviate_http_port,
        http_secure=False,
        grpc_host=s.weaviate_host,
        grpc_port=s.weaviate_grpc_port,
        grpc_secure=False,
        auth_credentials=weaviate.auth.AuthApiKey(s.weaviate_api_key),
        skip_init_checks=False,
    )
    return client


# --------------------------------------------------------------------------- #
# Schema                                                                      #
# --------------------------------------------------------------------------- #

CHUNKS_COLLECTION = "Chunks"


def ensure_schema(client: WeaviateClient, settings: Settings | None = None) -> None:
    """Create the Chunks collection if missing. Idempotent."""
    s = settings or get_settings()

    if client.collections.exists(CHUNKS_COLLECTION):
        log.info("weaviate.schema.exists", collection=CHUNKS_COLLECTION)
        return

    client.collections.create(
        name=CHUNKS_COLLECTION,
        description="Child chunks: dense vector (Voyage) + BM25 text + filterable payload.",
        vectorizer_config=Configure.Vectorizer.none(),
        vector_index_config=Configure.VectorIndex.hnsw(
            distance_metric=VectorDistances.COSINE,
            ef_construction=256,   # quality of graph build
            max_connections=32,    # higher recall, more memory
            ef=128,                # query-time search breadth (overridden per-query)
            quantizer=Configure.VectorIndex.Quantizer.bq(),  # binary quant for memory at scale
        ),
        inverted_index_config=Configure.inverted_index(
            bm25_b=0.75,
            bm25_k1=1.2,
            index_property_length=True,
        ),
        # Sharding: at 10M docs we split horizontally. Weaviate will
        # fan out queries and merge. Replication for durability.
        sharding_config=Configure.sharding(desired_count=4),
        replication_config=Configure.replication(factor=1),
        properties=[
            # Identity
            Property(name="chunk_id",     data_type=DataType.UUID,   index_filterable=True),
            Property(name="doc_id",       data_type=DataType.UUID,   index_filterable=True),
            Property(name="parent_id",    data_type=DataType.UUID,   index_filterable=True),
            Property(name="ordinal",      data_type=DataType.INT,    index_filterable=True),
            # Text (BM25-indexed)
            Property(
                name="text",
                data_type=DataType.TEXT,
                index_searchable=True,
                tokenization=Tokenization.WORD,
            ),
            # Metadata for pre-filtering — the *real* lever at 10M scale.
            Property(name="domain",       data_type=DataType.TEXT,   index_filterable=True),
            Property(name="doc_type",     data_type=DataType.TEXT,   index_filterable=True),
            Property(name="language",     data_type=DataType.TEXT,   index_filterable=True),
            Property(name="section_path", data_type=DataType.TEXT,   index_filterable=True),
            Property(name="date_published", data_type=DataType.DATE, index_filterable=True),
            Property(
                name="authority_score",
                data_type=DataType.NUMBER,
                index_filterable=True,
                index_range_filters=True,
            ),
            Property(name="title",        data_type=DataType.TEXT,   index_searchable=True),
            Property(name="source_uri",   data_type=DataType.TEXT,   index_filterable=True),
            # Versioning: never overwrite, mark superseded so temporal queries work.
            Property(name="superseded",   data_type=DataType.BOOL,   index_filterable=True),
            Property(name="ingested_at",  data_type=DataType.DATE,   index_filterable=True),
        ],
    )
    log.info("weaviate.schema.created", collection=CHUNKS_COLLECTION, dim=s.voyage_embed_dim)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #


def chunks(client: WeaviateClient):
    return client.collections.get(CHUNKS_COLLECTION)


def upsert_chunks(
    client: WeaviateClient,
    items: list[dict[str, Any]],
    vectors: list[list[float]],
) -> int:
    """Bulk upsert. `items[i]` payload is paired with `vectors[i]`."""
    if not items:
        return 0
    if len(items) != len(vectors):
        raise ValueError("items and vectors length mismatch")

    col = chunks(client)
    written = 0
    with col.batch.dynamic() as batch:
        for payload, vec in zip(items, vectors, strict=True):
            batch.add_object(
                properties=payload,
                uuid=payload["chunk_id"],
                vector=vec,
            )
            written += 1
            if batch.number_errors > 0:
                # fail loud — never silently drop ingest rows
                raise RuntimeError(f"weaviate batch errors: {batch.number_errors}")
    return written


def mark_superseded(client: WeaviateClient, doc_id: str) -> None:
    """Mark every chunk for a doc as superseded (soft delete for temporal queries)."""
    col = chunks(client)
    col.data.update_many(
        where=wvc.query.Filter.by_property("doc_id").equal(doc_id),
        properties={"superseded": True},
    )
