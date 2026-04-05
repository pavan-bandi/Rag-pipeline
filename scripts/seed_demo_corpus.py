"""Tiny demo corpus loader. Lets you smoke-test the whole pipeline
without bringing your own documents. Run after `make up && make init-schema`:

    python -m scripts.seed_demo_corpus
"""
from __future__ import annotations

from rag.ingestion.pipeline import IngestRequest, ingest
from rag.logging import configure_logging, get_logger

DOCS = [
    {
        "filename": "compliance_policy_2025.txt",
        "source_uri": "internal://compliance/policy/2025",
        "domain": "compliance",
        "doc_type": "policy",
        "language": "en",
        "authority_score": 0.95,
        "text": (
            "Section 1 — Scope.\n\n"
            "This policy applies to all employees and contractors processing "
            "customer personally identifiable information (PII).\n\n"
            "Section 2 — Storage.\n\n"
            "PII must be stored encrypted at rest using AES-256 keys managed "
            "by the corporate key-management service. Field-level encryption "
            "is required for social security numbers and financial account "
            "numbers.\n\n"
            "Section 3 — Retention.\n\n"
            "PII may be retained for no longer than 36 months from the date "
            "of last customer activity. After that period, records must be "
            "deleted or anonymized within 30 days.\n\n"
            "Section 4 — Access.\n\n"
            "Access to PII is granted on a need-to-know basis and must be "
            "approved by a data steward. All access is logged to the central "
            "audit pipeline.\n"
        ),
    },
    {
        "filename": "incident_runbook.txt",
        "source_uri": "internal://ops/runbooks/incident-response",
        "domain": "operations",
        "doc_type": "runbook",
        "language": "en",
        "authority_score": 0.85,
        "text": (
            "Incident Response Runbook.\n\n"
            "Step 1 — Triage.\n\n"
            "On page, the on-call engineer acknowledges within 5 minutes and "
            "creates an incident channel #incident-<date>-<short-id>.\n\n"
            "Step 2 — Classify.\n\n"
            "Severity is set based on user impact: SEV1 = total outage; "
            "SEV2 = major degradation; SEV3 = limited impact.\n\n"
            "Step 3 — Communicate.\n\n"
            "For SEV1, status page is updated within 15 minutes. For SEV2, "
            "within 30 minutes.\n\n"
            "Step 4 — Resolve and review.\n\n"
            "After mitigation, a blameless post-mortem is required within 5 "
            "business days for SEV1 / SEV2.\n"
        ),
    },
]


def main() -> None:
    configure_logging()
    log = get_logger(__name__)
    for d in DOCS:
        text = d.pop("text")
        req = IngestRequest(
            filename=d["filename"],
            data=text.encode("utf-8"),
            source_uri=d["source_uri"],
            domain=d["domain"],
            doc_type=d["doc_type"],
            language=d["language"],
            authority_score=d["authority_score"],
            mimetype="text/plain",
        )
        result = ingest(req)
        log.info("seed.doc", doc_id=result.doc_id, status=result.status, chunks=result.chunks_indexed)


if __name__ == "__main__":
    main()
