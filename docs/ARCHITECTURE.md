# Architecture

```
                         ┌────────────────────────────────────────┐
                         │        ANSWER PIPELINE                 │
                         │         rag.answer.answer()            │
                         └─────────────────┬──────────────────────┘
                                           │
   ┌───────────────────────────────────────┼───────────────────────────────────────┐
   │                                       │                                       │
   ▼                                       ▼                                       ▼
┌───────────────┐    ┌────────────────────────────────────┐    ┌─────────────────────┐
│ INGESTION     │    │ RETRIEVAL                          │    │ GROUNDING (Triad +  │
│ (Celery)      │    │ rag.retrieval.orchestrator         │    │  Falsification)     │
├───────────────┤    ├────────────────────────────────────┤    ├─────────────────────┤
│ parse         │    │ understand: decompose + HyDE       │    │ context relevance   │
│ dedupe (sha + │    │   (Haiku, cached)                  │    │ extract_claims      │
│  MinHash)     │    │ hybrid_search (per sub-query):     │    │   (Haiku)           │
│ store raw     │    │   ├─ dense (Voyage 1024 + HyDE)    │    │ NLI per claim       │
│   (MinIO)     │    │   ├─ sparse (Weaviate BM25)        │    │   (Haiku)           │
│ chunk small-  │    │   └─ RRF fuse                      │    │ falsification:      │
│   to-big      │    │ collapse children → parents        │    │   ├─ counter query  │
│ embed (Voyage)│    │ cross-rerank (Voyage rerank-2)     │    │   ├─ retrieve       │
│ index Weaviate│    │ relevance gate ≥ 0.40              │    │   └─ NLI            │
│ insert audit  │    │ child→parent hop (Postgres)        │    │ answer relevance    │
└───────┬───────┘    └────────────────┬───────────────────┘    └──────────┬──────────┘
        │                             │                                   │
        ▼                             ▼                                   ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                                STORAGE                                               │
│  Weaviate    chunks: vector (BQ-quantized HNSW) + BM25 + filterable payload          │
│  Postgres    documents · parent_chunks · query_audit · refusal_log · eval_runs       │
│  MinIO       raw docs (content-addressed)                                            │
│  Redis       Celery broker · cache                                                   │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

## Decision log

| Choice                       | Why                                                                    |
| ---                          | ---                                                                    |
| **Weaviate over Qdrant/Milvus** | Native BM25 in the same index as vectors. One filter query covers both modalities — simpler at this scale than running ES side-by-side. |
| **Voyage embeddings + rerank** | Top of MTEB end-2025, asymmetric `document/query` types are correctly modeled, and the rerank model is a true cross-encoder usable as the relevance probability. |
| **Anthropic for both gen + verifiers** | Prompt caching collapses verifier cost ~10×; same vendor avoids a second SLA. |
| **Postgres for metadata/audit** | Vector DBs are weak at relational/audit workloads. Postgres is the right tool for `documents`, parent-chunk text, and the refusal log. |
| **Small-to-big chunking**    | Embed precise 256-token children for matching, feed 1024-token parents to the LLM. Best of both worlds. |
| **RRF fusion**               | No score-scale tuning between BM25 and cosine. Boring and durable. |
| **Mandatory citations + parser** | An answer without parseable `[Sn]` markers is rejected — we don't serve unauditable text. |
| **Per-claim NLI as the groundedness floor (min, not mean)** | One ungrounded claim sinks the response. Right semantics for zero-hallucination. |
| **Falsification retrieval** | RAG normally only confirms; we actively hunt counter-evidence and refuse on contradiction. |
| **Binary quantization in HNSW** | 32× memory reduction on 50M vectors at small recall cost. Unavoidable at 10M docs. |
| **Idempotent ingestion**     | SHA-256 + MinHash + UPSERT on doc constraint → re-uploads are free; the worker can retry without duplicating. |

## Data flow examples

### Ingestion

```
upload bytes
  → parse() → text + sections
  → check_duplicate() → exact-sha or near-MinHash hit ⇒ early return
  → put_document(MinIO, sha-keyed)
  → insert_document(Postgres, status=pending)
  → chunk_document() → parents + children (with parent_id back-reference)
  → insert_parent_chunks(Postgres)
  → embed_passages(Voyage)
  → upsert_chunks(Weaviate, vectors+payload)
  → mark_document_indexed(Postgres)
```

### Query

```
POST /query
  → understand() → sub_queries[] + hyde_text
  → for each sub_query:
       hybrid_search(): dense + sparse → RRF
  → merge + dedupe by parent_id
  → cross-rerank top N
  → drop chunks below relevance threshold
  → fetch_parents(Postgres)
  → synthesize() → Opus 4.7 with constrained system prompt
       ↳ if "INSUFFICIENT_CONTEXT" or no citations → REFUSE
  → triad.evaluate():
       ↳ context relevance < threshold       → REFUSE
       ↳ NLI contradiction on any claim      → REFUSE
       ↳ NLI min entailment < threshold      → REFUSE
       ↳ falsification finds counter-evidence → REFUSE
       ↳ answer relevance < 0.5              → REFUSE
  → audit row written
  → return answer + citations + grounding scores
```

## Failure modes worth knowing

* **Voyage rate limits** — the embed client retries with exponential backoff; ingestion is async via Celery so backpressure is absorbed by the queue.
* **Weaviate batch errors** — we fail loud (raise on `batch.number_errors`); Celery retries the whole task. Better than silent partial indexing.
* **Anthropic 5xx / timeouts** — both gen and verifier calls retry up to 4 times with exponential backoff. If the verifier dies, the answer is refused (we fail closed).
* **Postgres unavailable** — fatal. The whole answer pipeline depends on parent fetch and audit; we'd rather refuse than serve unaudited answers.
* **MinIO unavailable** — ingestion fails, document is marked `failed`. Reads of original PDFs fail gracefully (we never serve original bytes to the LLM — only chunk text).
