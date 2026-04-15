"""End-to-end refusal contract. The whole system's claim to "zero
hallucination" hinges on these gates firing correctly. We mock the
boundary services so the test is hermetic.
"""
from __future__ import annotations

from rag import answer as answer_mod
from rag.grounding import nli_checker, triad
from rag.grounding.nli_checker import ClaimVerdict, GroundednessResult
from rag.grounding.falsification import FalsificationResult
from rag.retrieval.orchestrator import RetrievedContext


def _ctx(score: float = 0.8, parent_id: str = "p1") -> RetrievedContext:
    return RetrievedContext(
        parent_id=parent_id,
        doc_id="d1",
        text="Encryption uses AES-256.",
        section_path="A > 1",
        title="Policy",
        source_uri="x://1",
        domain="test",
        authority_score=0.9,
        score_rerank=score,
    )


def _stub_audit(monkeypatch):
    monkeypatch.setattr(answer_mod.postgres, "insert_audit", lambda row: "00000000-0000-0000-0000-000000000000")
    monkeypatch.setattr(answer_mod.postgres, "insert_refusal", lambda *a, **kw: None)


def test_refuses_when_retrieval_returns_nothing(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [])
    res = answer_mod.answer("anything")
    assert not res.answered
    assert res.refusal_reason == "no_relevant_chunks"


def test_refuses_when_synthesis_returns_no_citations(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [_ctx()])

    from rag.generation.synthesizer import SynthesisResult
    monkeypatch.setattr(
        answer_mod, "synthesize",
        lambda q, contexts: SynthesisResult(
            answered=False, answer=None, citations=[],
            refusal_reason="no_citations_emitted", raw_output="bad",
        ),
    )
    res = answer_mod.answer("q")
    assert not res.answered
    assert res.refusal_reason == "no_citations_emitted"


def test_refuses_on_low_groundedness(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [_ctx()])

    from rag.generation.synthesizer import Citation, SynthesisResult
    monkeypatch.setattr(
        answer_mod, "synthesize",
        lambda q, contexts: SynthesisResult(
            answered=True,
            answer="Encryption is AES-256 [S1].\n---SOURCES---\nS1: x",
            citations=[Citation(marker="S1", parent_id="p1", doc_id="d1",
                                title="Policy", source_uri="x://1", section_path="A>1")],
            refusal_reason=None, raw_output="ok",
        ),
    )
    # Force NLI to neutral with low score.
    monkeypatch.setattr(
        nli_checker, "extract_claims",
        lambda answer: ["encryption is AES-256"],
    )
    monkeypatch.setattr(
        nli_checker, "verify_claim",
        lambda claim, evidence: ClaimVerdict(claim=claim, label="neutral",
                                             score=0.2, rationale=""),
    )
    monkeypatch.setattr(
        triad, "attempt_falsification",
        lambda claims, filters=None: FalsificationResult(survived=True, counter_evidence=[]),
    )
    monkeypatch.setattr(triad, "_answer_relevance", lambda q, a: 0.95)

    res = answer_mod.answer("how is data encrypted?")
    assert not res.answered
    assert res.refusal_reason == "low_groundedness"


def test_refuses_on_contradiction_in_evidence(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [_ctx()])

    from rag.generation.synthesizer import Citation, SynthesisResult
    monkeypatch.setattr(
        answer_mod, "synthesize",
        lambda q, contexts: SynthesisResult(
            answered=True,
            answer="Encryption is RSA-2048 [S1].\n---SOURCES---\nS1: x",
            citations=[Citation(marker="S1", parent_id="p1", doc_id="d1",
                                title="Policy", source_uri="x://1", section_path="A>1")],
            refusal_reason=None, raw_output="ok",
        ),
    )
    monkeypatch.setattr(
        nli_checker, "extract_claims",
        lambda answer: ["encryption is RSA-2048"],
    )
    monkeypatch.setattr(
        nli_checker, "verify_claim",
        lambda claim, evidence: ClaimVerdict(claim=claim, label="contradicted",
                                             score=0.9, rationale="evidence says AES"),
    )
    monkeypatch.setattr(
        triad, "attempt_falsification",
        lambda claims, filters=None: FalsificationResult(survived=True, counter_evidence=[]),
    )
    monkeypatch.setattr(triad, "_answer_relevance", lambda q, a: 0.95)

    res = answer_mod.answer("how is data encrypted?")
    assert not res.answered
    assert res.refusal_reason == "claim_contradicted_by_context"


def test_refuses_when_falsification_finds_counter_evidence(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [_ctx()])

    from rag.generation.synthesizer import Citation, SynthesisResult
    monkeypatch.setattr(
        answer_mod, "synthesize",
        lambda q, contexts: SynthesisResult(
            answered=True,
            answer="Encryption is AES-256 [S1].\n---SOURCES---\nS1: x",
            citations=[Citation(marker="S1", parent_id="p1", doc_id="d1",
                                title="Policy", source_uri="x://1", section_path="A>1")],
            refusal_reason=None, raw_output="ok",
        ),
    )
    monkeypatch.setattr(
        nli_checker, "extract_claims",
        lambda answer: ["encryption is AES-256"],
    )
    monkeypatch.setattr(
        nli_checker, "verify_claim",
        lambda claim, evidence: ClaimVerdict(claim=claim, label="entailed",
                                             score=0.9, rationale=""),
    )
    monkeypatch.setattr(
        triad, "attempt_falsification",
        lambda claims, filters=None: FalsificationResult(
            survived=False,
            counter_evidence=[{"claim": claims[0], "counter_query": "x", "evidence_snippet": "y",
                               "source_uri": "z", "doc_id": "d", "score": 0.8, "rationale": ""}],
        ),
    )
    monkeypatch.setattr(triad, "_answer_relevance", lambda q, a: 0.95)

    res = answer_mod.answer("how is data encrypted?")
    assert not res.answered
    assert res.refusal_reason == "counter_evidence_found"


def test_passes_when_all_gates_green(monkeypatch):
    _stub_audit(monkeypatch)
    monkeypatch.setattr(answer_mod, "retrieve", lambda q, filters=None: [_ctx()])

    from rag.generation.synthesizer import Citation, SynthesisResult
    monkeypatch.setattr(
        answer_mod, "synthesize",
        lambda q, contexts: SynthesisResult(
            answered=True,
            answer="Encryption is AES-256 [S1].\n---SOURCES---\nS1: AES",
            citations=[Citation(marker="S1", parent_id="p1", doc_id="d1",
                                title="Policy", source_uri="x://1", section_path="A>1")],
            refusal_reason=None, raw_output="ok",
        ),
    )
    monkeypatch.setattr(
        nli_checker, "extract_claims",
        lambda answer: ["encryption is AES-256"],
    )
    monkeypatch.setattr(
        nli_checker, "verify_claim",
        lambda claim, evidence: ClaimVerdict(claim=claim, label="entailed",
                                             score=0.9, rationale="supported"),
    )
    monkeypatch.setattr(
        triad, "attempt_falsification",
        lambda claims, filters=None: FalsificationResult(survived=True, counter_evidence=[]),
    )
    monkeypatch.setattr(triad, "_answer_relevance", lambda q, a: 0.95)

    res = answer_mod.answer("how is data encrypted?")
    assert res.answered
    assert res.answer and "[S1]" in res.answer
    assert res.refusal_reason is None
    assert res.grounding["groundedness_score"] >= 0.65
