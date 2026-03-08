-- Authoritative metadata + audit store. Vector embeddings + child-chunk
-- payload live in Weaviate; the original text + structured fields + audit log
-- live here so every claim returned to a user is traceable and durable.

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Documents: one row per logical source document.
CREATE TABLE IF NOT EXISTS documents (
    doc_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_uri          TEXT NOT NULL,
    object_key          TEXT NOT NULL,           -- key in MinIO/S3
    content_sha256      CHAR(64) NOT NULL UNIQUE,-- exact-dup detection
    minhash             BYTEA,                   -- near-dup detection
    title               TEXT,
    domain              TEXT,
    doc_type            TEXT,
    language            TEXT,
    authority_score     REAL DEFAULT 0.5,        -- weight for ranking
    date_published      TIMESTAMPTZ,
    metadata            JSONB DEFAULT '{}'::jsonb,
    status              TEXT NOT NULL DEFAULT 'pending', -- pending|indexed|superseded|failed
    superseded_by       UUID REFERENCES documents(doc_id),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    indexed_at          TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_documents_status        ON documents(status);
CREATE INDEX IF NOT EXISTS idx_documents_domain        ON documents(domain);
CREATE INDEX IF NOT EXISTS idx_documents_date_published ON documents(date_published);
CREATE INDEX IF NOT EXISTS idx_documents_metadata      ON documents USING gin (metadata);

-- Parent chunks (small-to-big): the wider context fed to the LLM.
-- Child chunks live in Weaviate (with the embedding). Only the parent
-- block we feed to Claude needs durable text storage with structure.
CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id              UUID NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    ordinal             INTEGER NOT NULL,
    text                TEXT NOT NULL,
    token_count         INTEGER NOT NULL,
    section_path        TEXT,                    -- e.g. "Chapter 3 > 3.1"
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (doc_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc ON parent_chunks(doc_id);

-- Query audit log. Every served answer is logged with the chunks cited,
-- the grounding scores, and either the answer or the refusal reason.
CREATE TABLE IF NOT EXISTS query_audit (
    audit_id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    request_id          TEXT NOT NULL,
    query               TEXT NOT NULL,
    decomposed          JSONB,
    retrieved_chunk_ids JSONB,                   -- array of weaviate ids
    cited_parent_ids    JSONB,                   -- array of parent_id uuids
    relevance_scores    JSONB,
    groundedness_score  REAL,
    answer_relevance    REAL,
    decision            TEXT NOT NULL,           -- answered|refused
    refusal_reason      TEXT,
    answer              TEXT,
    model_gen           TEXT,
    model_verifier      TEXT,
    latency_ms          INTEGER,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_query_audit_decision ON query_audit(decision);
CREATE INDEX IF NOT EXISTS idx_query_audit_created  ON query_audit(created_at DESC);

-- Refusal log: every refusal is a signal for corpus expansion.
CREATE TABLE IF NOT EXISTS refusal_log (
    id                  BIGSERIAL PRIMARY KEY,
    audit_id            UUID REFERENCES query_audit(audit_id),
    query               TEXT NOT NULL,
    reason              TEXT NOT NULL,           -- no_relevant_chunks|low_groundedness|conflict
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_refusal_log_reason ON refusal_log(reason);

-- Eval set + results.
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    suite               TEXT NOT NULL,
    started_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at         TIMESTAMPTZ,
    metrics             JSONB
);
