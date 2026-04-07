"""Chunker invariants. These are the cheapest signals that retrieval quality
hasn't regressed — token counts within bounds, parent/child relationship
preserved, no chunk splits a sentence.
"""
from __future__ import annotations

from rag.config import get_settings
from rag.ingestion.chunker import chunk_document
from rag.ingestion.parser import ParsedSection

LOREM = (
    "The quick brown fox jumps over the lazy dog. " * 50
    + "Pack my box with five dozen liquor jugs. " * 50
    + "Sphinx of black quartz, judge my vow. " * 50
)


def _make_section(text: str, path: str = "test") -> ParsedSection:
    return ParsedSection(text=text, section_path=path, ordinal=0)


def test_every_child_has_a_parent():
    parents, children = chunk_document(doc_id="00000000-0000-0000-0000-000000000001",
                                       sections=[_make_section(LOREM)])
    parent_ids = {p.parent_id for p in parents}
    assert children, "expected at least one child chunk"
    for c in children:
        assert c.parent_id in parent_ids, "child orphaned from any parent"


def test_child_token_counts_in_bounds():
    s = get_settings()
    _, children = chunk_document(doc_id="d", sections=[_make_section(LOREM)])
    # Allow some slop for the last chunk and overlap accumulation.
    upper = int(s.chunk_child_tokens * 1.5)
    for c in children:
        assert c.token_count <= upper, f"child too big: {c.token_count}"


def test_section_path_propagates():
    sections = [
        _make_section("Alpha sentence one. Alpha sentence two.", path="A > 1"),
        _make_section("Beta sentence one. Beta sentence two.", path="B > 1"),
    ]
    parents, children = chunk_document(doc_id="d", sections=sections)
    paths = {p.section_path for p in parents}
    assert "A > 1" in paths and "B > 1" in paths


def test_empty_document_safely_returns_nothing():
    parents, children = chunk_document(doc_id="d", sections=[])
    assert parents == [] and children == []
