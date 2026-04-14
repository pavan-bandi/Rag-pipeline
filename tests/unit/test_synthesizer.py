"""Synthesizer parsing + refusal contract. We monkeypatch `call_generator`
so we can simulate every model output we care about — the hardest cases
are the ones we never see organically."""
from __future__ import annotations

from rag.generation import synthesizer
from rag.retrieval.orchestrator import RetrievedContext


def _ctx(parent_id: str = "p1") -> RetrievedContext:
    return RetrievedContext(
        parent_id=parent_id,
        doc_id="d1",
        text="Some retrieved text that is relevant.",
        section_path="A > 1",
        title="Doc",
        source_uri="x://1",
        domain="test",
        authority_score=0.9,
        score_rerank=0.8,
    )


def test_refuses_when_no_context():
    res = synthesizer.synthesize("anything", contexts=[])
    assert not res.answered
    assert res.refusal_reason == "no_relevant_chunks"


def test_refuses_on_insufficient_sentinel(monkeypatch):
    monkeypatch.setattr(synthesizer, "call_generator", lambda **kw: "INSUFFICIENT_CONTEXT")
    res = synthesizer.synthesize("q", contexts=[_ctx()])
    assert not res.answered
    assert res.refusal_reason == "model_insufficient_context"


def test_refuses_when_no_citations_emitted(monkeypatch):
    """Model went off-prompt and produced prose without [Sn] markers."""
    monkeypatch.setattr(
        synthesizer, "call_generator",
        lambda **kw: "Here is a freeform answer with no citations.\n---SOURCES---\nS1: x",
    )
    res = synthesizer.synthesize("q", contexts=[_ctx()])
    assert not res.answered
    assert res.refusal_reason == "no_citations_emitted"


def test_parses_citations_correctly(monkeypatch):
    monkeypatch.setattr(
        synthesizer, "call_generator",
        lambda **kw: "PII may be retained for at most 36 months [S1]. Encryption is AES-256 [S1].\n"
                     "---SOURCES---\nS1: retention rules",
    )
    res = synthesizer.synthesize("q", contexts=[_ctx("p-A"), _ctx("p-B")])
    assert res.answered
    assert res.answer is not None and "[S1]" in res.answer
    assert len(res.citations) == 1
    assert res.citations[0].marker == "S1"
    assert res.citations[0].parent_id == "p-A"


def test_drops_out_of_range_citations(monkeypatch):
    monkeypatch.setattr(
        synthesizer, "call_generator",
        lambda **kw: "Claim one [S1]. Claim two [S5].\n---SOURCES---\nS1: ok",
    )
    res = synthesizer.synthesize("q", contexts=[_ctx("p-A")])
    assert res.answered
    assert {c.marker for c in res.citations} == {"S1"}
