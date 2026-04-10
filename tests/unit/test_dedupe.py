"""Dedup primitives. The DB-backed `check_duplicate` is covered by
integration tests; here we verify the pure functions."""
from __future__ import annotations

from rag.ingestion.dedupe import (
    compute_minhash,
    content_sha256,
    deserialize_minhash,
    serialize_minhash,
)


def test_sha256_is_normalization_invariant():
    a = "Hello, WORLD!\n\n  this is a doc."
    b = "hello world this is a doc"
    assert content_sha256(a) == content_sha256(b)


def test_sha256_changes_on_real_difference():
    assert content_sha256("contract A") != content_sha256("contract B")


def test_minhash_round_trip():
    mh = compute_minhash("the quick brown fox jumps over the lazy dog")
    blob = serialize_minhash(mh)
    mh2 = deserialize_minhash(blob)
    assert mh.jaccard(mh2) == 1.0


def test_near_duplicate_jaccard_above_threshold():
    a = compute_minhash("the quick brown fox jumps over the lazy dog " * 10)
    b = compute_minhash("the quick brown fox jumps over the lazy dog. extra trailing words. " * 10)
    assert a.jaccard(b) > 0.5


def test_unrelated_documents_low_jaccard():
    a = compute_minhash("policy document about data retention requirements")
    b = compute_minhash("baseball statistics from the 1995 world series")
    assert a.jaccard(b) < 0.2
