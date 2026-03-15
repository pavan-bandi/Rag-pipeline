"""Two-stage deduplication.

Stage 1 (exact): SHA-256 of normalized text. O(1) lookup against the
`documents.content_sha256` UNIQUE constraint. Catches re-uploads.

Stage 2 (near-dup): MinHash signature stored as bytes; we keep an
in-memory LSH index per domain so we can scan candidates at retrieval
time. ~80% Jaccard overlap is treated as a near-duplicate — common for
boilerplate docs that drift only by date or footer.
"""
from __future__ import annotations

import hashlib
import pickle
import re
from dataclasses import dataclass

from datasketch import MinHash, MinHashLSH

from rag.logging import get_logger
from rag.storage import postgres

log = get_logger(__name__)

NUM_PERM = 128
NEAR_DUP_THRESHOLD = 0.80
SHINGLE_SIZE = 5

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


@dataclass
class DupResult:
    is_exact_dup: bool
    exact_doc_id: str | None
    is_near_dup: bool
    near_doc_id: str | None
    sha256: str
    minhash_bytes: bytes


def _normalize(text: str) -> str:
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    text = _WS.sub(" ", text).strip()
    return text


def _shingles(text: str, k: int = SHINGLE_SIZE) -> list[str]:
    tokens = _normalize(text).split()
    if len(tokens) < k:
        return [" ".join(tokens)] if tokens else []
    return [" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)]


def content_sha256(text: str) -> str:
    return hashlib.sha256(_normalize(text).encode("utf-8")).hexdigest()


def compute_minhash(text: str) -> MinHash:
    mh = MinHash(num_perm=NUM_PERM)
    for s in _shingles(text):
        mh.update(s.encode("utf-8"))
    return mh


def serialize_minhash(mh: MinHash) -> bytes:
    return pickle.dumps(mh.hashvalues, protocol=4)


def deserialize_minhash(blob: bytes) -> MinHash:
    mh = MinHash(num_perm=NUM_PERM)
    mh.hashvalues = pickle.loads(blob)
    return mh


def check_duplicate(text: str, domain: str | None) -> DupResult:
    """Return (exact_dup?, near_dup?). Domain-scoped to bound LSH size."""
    sha = content_sha256(text)

    exact = postgres.get_doc_by_sha(sha)
    if exact:
        return DupResult(
            is_exact_dup=True,
            exact_doc_id=str(exact["doc_id"]),
            is_near_dup=False,
            near_doc_id=None,
            sha256=sha,
            minhash_bytes=exact["minhash"] or b"",
        )

    mh = compute_minhash(text)
    mh_bytes = serialize_minhash(mh)

    # Build an LSH index over existing docs in this domain and query.
    lsh = MinHashLSH(threshold=NEAR_DUP_THRESHOLD, num_perm=NUM_PERM)
    for doc_id, blob in postgres.get_minhashes(domain=domain):
        if not blob:
            continue
        try:
            lsh.insert(str(doc_id), deserialize_minhash(blob))
        except Exception as e:  # noqa: BLE001 - never let one bad blob block ingest
            log.warning("dedupe.bad_minhash", doc_id=str(doc_id), error=str(e))

    near = lsh.query(mh)
    if near:
        return DupResult(
            is_exact_dup=False,
            exact_doc_id=None,
            is_near_dup=True,
            near_doc_id=near[0],
            sha256=sha,
            minhash_bytes=mh_bytes,
        )

    return DupResult(
        is_exact_dup=False,
        exact_doc_id=None,
        is_near_dup=False,
        near_doc_id=None,
        sha256=sha,
        minhash_bytes=mh_bytes,
    )
