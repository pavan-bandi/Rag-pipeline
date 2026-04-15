# rag-10m

Production-grade, zero-hallucination RAG. Designed for a 10M-document corpus.

* **Generation:** Claude Opus 4.7 (synthesis), Claude Haiku 4.5 (NLI/verifiers, claim extraction, falsification queries) — with prompt caching on system prompts.
* **Embeddings:** Voyage `voyage-3-large` (1024-dim) with asymmetric `document` / `query` input types; cross-encoder reranking via Voyage `rerank-2`.
* **Vector + BM25:** Weaviate v1.28 (HNSW + binary-quantized vectors, native BM25, payload-filterable, 4 shards).
* **Metadata + audit + parents:** Postgres 16.
* **Object storage:** MinIO (content-addressed by SHA-256).
* **Workers:** Celery on Redis.
* **API:** FastAPI 0.118 + uvicorn.

## Why this design refuses to hallucinate

Hallucination is suppressed at four boundaries, in order:

1. **Pre-retrieval** — query decomposition + HyDE expand recall; metadata pre-filters cut the candidate pool 10–100× before ANN search.
2. **Retrieval** — hybrid dense + BM25 fused via RRF; cross-encoder reranks top-100; **anything below the relevance threshold is dropped**, so the LLM never sees weak context.
3. **Generation** — temperature 0; constrained system prompt forbids prior knowledge; mandatory `[Sn]` citations; literal `INSUFFICIENT_CONTEXT` sentinel as the refusal path.
4. **Post-generation** — RAG triad (context relevance, NLI groundedness, answer relevance) + adversarial falsification retrieval. Any claim that NLI marks contradicted, or any falsification query that surfaces counter-evidence, → refusal.

If any gate trips, the system returns a structured refusal — never an unverified answer. Refusals are logged to `refusal_log` so they double as a corpus-expansion signal.

## Quickstart

```bash
cp .env.example .env
# fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY

make up                 # docker compose up
make init-schema        # idempotent Weaviate + MinIO bootstrap
make seed               # tiny demo corpus
```

```bash
# Query
curl -s http://localhost:8000/query \
  -H 'content-type: application/json' \
  -d '{"query": "How long can PII be retained?"}' | jq
```

```bash
# Ingest a real document
curl -s http://localhost:8000/ingest/sync \
  -F 'file=@./mydoc.pdf' \
  -F 'metadata={"source_uri":"local://mydoc.pdf","domain":"compliance","authority_score":0.9}'
```

## Ports

| Service       | Port  | Notes                                  |
| ---           | ---   | ---                                    |
| API           | 8000  | `/health/live`, `/health/ready`, `/metrics` |
| Weaviate      | 8080, 50051 | HTTP + gRPC                       |
| Postgres      | 5432  | DB `rag`, user `rag`                   |
| Redis         | 6379  |                                        |
| MinIO         | 9000 (S3), 9001 (console) |              |
| Flower        | 5555  | Celery UI                              |

## Endpoints

* `GET  /health/live` — process is up
* `GET  /health/ready` — Weaviate + MinIO reachable
* `GET  /metrics` — Prometheus
* `POST /ingest/sync` — multipart, blocks until indexed
* `POST /ingest/async` — multipart, enqueues and returns `job_id`
* `POST /query` — JSON `{ query, filters? }`

## Eval

```bash
python -m scripts.run_eval data/eval_sample.jsonl
```

Reports: `refusal_recall`, `citation_precision_mean`, `groundedness_mean`,
`answer_relevance_mean`, `latency_ms_p50`, `latency_ms_p95`. Each run
persists to `eval_runs`.

## Tests

```bash
make test                  # in-container
pytest tests/unit -q       # locally; no upstream services required
```

Critical tests (the "zero-hallucination" contract):

* `test_refusal_contract.py` — every refusal path is exercised with
  mocked boundaries: empty retrieval, no citations, low groundedness,
  contradicted claim, falsification finds counter-evidence, all-green path.
* `test_synthesizer.py` — citation parsing, refusal sentinel handling,
  out-of-range citation tolerance.
* `test_chunker.py` — small-to-big invariants, token-count bounds.
* `test_dedupe.py` — sha256 normalization, MinHash round-trip.
* `test_rrf.py` — fusion correctness.

## Scaling notes

10M documents × ~5 child chunks ≈ 50M vectors.

* Voyage `voyage-3-large` at 1024 dims, float32 ≈ 200 GB raw.
* Weaviate **binary quantization** (configured in `weaviate_client.ensure_schema`) compresses by 32× → ~6 GB in memory.
* Sharding configured to 4; raise to 16+ for 10M-scale and add replicas.
* Metadata pre-filtering is the primary lever — `domain`, `doc_type`,
  `language`, `date_published`, `authority_score` are all filter-indexed.
* HNSW handles incremental inserts well — delta ingestion does not
  require full reindex. Old chunks are not deleted; they're flagged
  `superseded=true` so temporal queries still work.

## Layout

```
src/rag/
├── api/                 FastAPI: routes, schemas, lifespan
├── ingestion/           parse → dedupe → chunk (small-to-big) → pipeline
├── embedding/           Voyage embed + rerank wrappers (retry, batch)
├── retrieval/           query understanding, hybrid + RRF, orchestrator
├── grounding/           NLI claim verifier, falsification, RAG triad
├── generation/          Claude client (cached), prompts, synthesizer
├── storage/             Weaviate schema, Postgres DAOs, MinIO, bootstrap
├── workers/             Celery app + ingestion tasks
├── eval/                Triad eval harness
├── answer.py            The single entrypoint that ties it all together
├── config.py            Centralized settings (pydantic-settings)
├── logging.py           structlog (console in dev, JSON in prod)
└── metrics.py           Prometheus counters + histograms
```

## Production hardening checklist (non-exhaustive)

* [ ] Replace dev API keys (`AUTHENTICATION_APIKEY_ALLOWED_KEYS`, MinIO root creds, Postgres password).
* [ ] Set `ENV=prod` to flip structlog to JSON output.
* [ ] Move secrets to a real secret manager (Vault, AWS SM, etc.).
* [ ] Run Weaviate as a multi-node cluster, raise `desired_count` shards, add replicas.
* [ ] Tune `chunk_*` sizes to your domain — narrative docs vs. structured policy docs want different windows.
* [ ] Curate an offline eval set of ~500–1000 Q/A pairs per domain; gate deploys on its results.
* [ ] Add a PII redactor in the ingestion pipeline before `put_document` for regulated domains.
* [ ] Front the API with an auth proxy (Envoy + JWT, etc.) — the service trusts the network today.
