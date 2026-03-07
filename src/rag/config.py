"""Centralized config. Every knob is here, nothing is read from os.environ elsewhere."""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    env: Literal["dev", "staging", "prod"] = "dev"
    log_level: str = "INFO"
    service_name: str = "rag-10m"

    # Anthropic
    anthropic_api_key: str = ""
    anthropic_gen_model: str = "claude-opus-4-7"
    anthropic_verifier_model: str = "claude-haiku-4-5-20251001"
    anthropic_max_retries: int = 4

    # Voyage
    voyage_api_key: str = ""
    voyage_embed_model: str = "voyage-3-large"
    voyage_embed_dim: int = 1024
    voyage_rerank_model: str = "rerank-2"

    # Weaviate
    weaviate_host: str = "weaviate"
    weaviate_http_port: int = 8080
    weaviate_grpc_port: int = 50051
    weaviate_api_key: str = "local-dev-key"
    weaviate_collection: str = "Chunks"

    # Postgres
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "rag"
    postgres_user: str = "rag"
    postgres_password: str = "rag-local-dev"

    # Redis / Celery
    redis_url: str = "redis://redis:6379/0"
    celery_broker_url: str = "redis://redis:6379/1"
    celery_result_backend: str = "redis://redis:6379/2"

    # MinIO
    minio_endpoint: str = "minio:9000"
    minio_access_key: str = "rag-minio"
    minio_secret_key: str = "rag-minio-local-dev"
    minio_bucket: str = "rag-documents"
    minio_secure: bool = False

    # Retrieval
    retrieval_top_k_dense: int = 50
    retrieval_top_k_sparse: int = 50
    retrieval_rrf_k: int = 60
    retrieval_rerank_top_n: int = 12
    retrieval_relevance_threshold: float = 0.40
    retrieval_hyde_enabled: bool = True

    # Chunking
    chunk_child_tokens: int = 256
    chunk_parent_tokens: int = 1024
    chunk_overlap_tokens: int = 40

    # Grounding
    grounding_nli_threshold: float = 0.65
    grounding_falsification_enabled: bool = True
    grounding_min_cited_chunks: int = 1

    # Generation
    gen_temperature: float = 0.0
    gen_max_output_tokens: int = 1024

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
