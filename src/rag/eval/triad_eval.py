"""Offline eval. Reads a JSONL of {query, expected_doc_ids, must_refuse?}
and computes:

  * Refusal-precision / refusal-recall — every "must_refuse" query must
    produce a refusal; every answerable query should NOT refuse.
  * Citation-precision@k — fraction of cited doc_ids in expected_doc_ids.
  * Mean groundedness / answer-relevance — produced by the live pipeline.
  * End-to-end latency.

Critically: zero-hallucination is operationalized as "every served
answer has groundedness >= threshold AND refusal-recall on the unanswerable
slice is 100%". A well-tuned system will refuse ~5–15% of real traffic.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

from rag.answer import answer
from rag.logging import get_logger
from rag.storage import postgres

log = get_logger(__name__)


def run(
    jsonl_path: str,
    *,
    suite: str = "default",
    limit: int | None = None,
) -> dict:
    rows: list[dict] = []
    with Path(jsonl_path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    if limit:
        rows = rows[:limit]

    started = time.perf_counter()

    refusal_recall_total = 0
    refusal_recall_hit = 0
    false_refusals = 0
    answered = 0

    citation_precisions: list[float] = []
    groundedness: list[float] = []
    answer_relevance: list[float] = []
    latencies: list[int] = []

    for row in rows:
        q = row["query"]
        must_refuse = bool(row.get("must_refuse", False))
        expected = set(row.get("expected_doc_ids", []))

        res = answer(q)
        latencies.append(res.latency_ms)

        if must_refuse:
            refusal_recall_total += 1
            if not res.answered:
                refusal_recall_hit += 1
            continue

        if not res.answered:
            false_refusals += 1
            continue

        answered += 1
        if expected:
            cited_docs = {c["doc_id"] for c in res.citations}
            inter = len(cited_docs & expected)
            citation_precisions.append(inter / len(cited_docs) if cited_docs else 0.0)
        groundedness.append(res.grounding.get("groundedness_score", 0.0) or 0.0)
        answer_relevance.append(res.grounding.get("answer_relevance", 0.0) or 0.0)

    duration_s = time.perf_counter() - started

    metrics = {
        "n":                          len(rows),
        "answered":                   answered,
        "false_refusals":             false_refusals,
        "refusal_recall":             (refusal_recall_hit / refusal_recall_total) if refusal_recall_total else None,
        "citation_precision_mean":    statistics.mean(citation_precisions) if citation_precisions else None,
        "groundedness_mean":          statistics.mean(groundedness) if groundedness else None,
        "answer_relevance_mean":      statistics.mean(answer_relevance) if answer_relevance else None,
        "latency_ms_p50":             statistics.median(latencies) if latencies else None,
        "latency_ms_p95":             _percentile(latencies, 95),
        "duration_s":                 duration_s,
    }

    # Persist run.
    with postgres.conn() as c, c.cursor() as cur:
        cur.execute(
            "INSERT INTO eval_runs (suite, finished_at, metrics) VALUES (%s, now(), %s::jsonb) RETURNING run_id",
            (suite, json.dumps(metrics)),
        )
        run_id = cur.fetchone()["run_id"]
        c.commit()
    metrics["run_id"] = str(run_id)
    return metrics


def _percentile(xs: list[int], p: int) -> int | None:
    if not xs:
        return None
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round((p / 100) * (len(s) - 1)))))
    return s[k]
