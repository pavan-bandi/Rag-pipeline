"""RRF unit test. Pure function; no external deps."""
from __future__ import annotations

from rag.retrieval.hybrid_search import Candidate, reciprocal_rank_fusion


def _c(chunk_id: str, doc: str = "d", parent: str = "p") -> Candidate:
    return Candidate(
        chunk_id=chunk_id, doc_id=doc, parent_id=parent, text="t",
        section_path="", title="", source_uri="", domain="",
        authority_score=0.5,
    )


def test_rrf_promotes_items_in_both_lists():
    dense = [_c("a"), _c("b"), _c("c")]
    sparse = [_c("c"), _c("b"), _c("d")]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    ids = [c.chunk_id for c in fused]
    # 'b' and 'c' appear in both — should rank above 'a' and 'd'.
    assert ids.index("b") < ids.index("a")
    assert ids.index("c") < ids.index("d")


def test_rrf_handles_disjoint_lists():
    dense = [_c("x")]
    sparse = [_c("y")]
    fused = reciprocal_rank_fusion(dense, sparse, k=60)
    assert {c.chunk_id for c in fused} == {"x", "y"}
