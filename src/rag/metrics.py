"""Prometheus metrics. Every layer exports counters + histograms."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# Ingestion
ingest_documents_total = Counter(
    "rag_ingest_documents_total", "Documents accepted for ingestion", ["status"]
)
ingest_chunks_total = Counter("rag_ingest_chunks_total", "Chunks indexed", ["kind"])
ingest_dedupe_skipped_total = Counter(
    "rag_ingest_dedupe_skipped_total", "Documents skipped due to dedupe", ["reason"]
)
ingest_duration_seconds = Histogram(
    "rag_ingest_duration_seconds", "Ingestion stage latency", ["stage"]
)

# Retrieval
retrieval_queries_total = Counter("rag_retrieval_queries_total", "Queries served", ["route"])
retrieval_duration_seconds = Histogram(
    "rag_retrieval_duration_seconds", "Retrieval pipeline latency", ["stage"]
)
retrieval_candidates_count = Histogram(
    "rag_retrieval_candidates_count",
    "Candidates returned per stage",
    ["stage"],
    buckets=(1, 5, 10, 20, 50, 100, 200, 500),
)

# Grounding
grounding_decisions_total = Counter(
    "rag_grounding_decisions_total", "Grounding decisions", ["decision"]
)
grounding_score = Histogram(
    "rag_grounding_score", "Per-claim NLI entailment score",
    buckets=(0.0, 0.2, 0.4, 0.5, 0.6, 0.65, 0.7, 0.8, 0.9, 1.0),
)

# Generation
generation_duration_seconds = Histogram(
    "rag_generation_duration_seconds", "Claude generation latency", ["model"]
)
generation_tokens_total = Counter(
    "rag_generation_tokens_total", "Tokens consumed by Claude", ["model", "kind"]
)
refusals_total = Counter("rag_refusals_total", "Refusals by reason", ["reason"])

# System
inflight_requests = Gauge("rag_inflight_requests", "In-flight HTTP requests")
