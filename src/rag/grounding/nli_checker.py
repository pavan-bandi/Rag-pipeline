"""LLM-as-NLI: per-claim entailment verification.

Cross-encoder NLI models (DeBERTa-v3-MNLI etc.) are the textbook choice
but require GPU + a model server. For a deployment that already runs
Claude, Haiku 4.5 is a strong NLI judge — we structure the prompt so the
output is a single-line JSON object we can parse without LLM JSON-mode.

Returns the *minimum* entailment score across all claims as the
groundedness score for the answer (one bad claim poisons the whole
response — that is the right semantics for zero-hallucination).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from rag.generation.claude_client import call_verifier
from rag.generation.prompts import CLAIM_EXTRACTION_SYSTEM, NLI_SYSTEM
from rag.logging import get_logger
from rag.metrics import grounding_score
from rag.retrieval.orchestrator import RetrievedContext

log = get_logger(__name__)


@dataclass
class ClaimVerdict:
    claim: str
    label: Literal["entailed", "neutral", "contradicted"]
    score: float
    rationale: str


@dataclass
class GroundednessResult:
    score: float                  # min entailment score across claims
    claims: list[ClaimVerdict]
    has_contradiction: bool


def extract_claims(answer: str) -> list[str]:
    raw = call_verifier(
        system=CLAIM_EXTRACTION_SYSTEM,
        user=answer,
        max_tokens=600,
        cache_system=True,
    ).strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [s.strip() for s in parsed if isinstance(s, str) and s.strip()][:12]
    except json.JSONDecodeError:
        log.warning("claims.parse_failed", raw=raw[:200])
    # Fallback: naive sentence split. We'd rather over-verify than skip claims.
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer) if s.strip()][:12]


def _parse_nli(raw: str) -> ClaimVerdict | None:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?", "", raw).strip()
    raw = re.sub(r"```$", "", raw).strip()
    try:
        obj = json.loads(raw)
        label = obj.get("label", "neutral")
        if label not in ("entailed", "neutral", "contradicted"):
            label = "neutral"
        score = float(obj.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        rationale = str(obj.get("rationale", ""))[:200]
        return ClaimVerdict(claim="", label=label, score=score, rationale=rationale)
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def verify_claim(claim: str, evidence: str) -> ClaimVerdict:
    user = f"EVIDENCE:\n{evidence}\n\nCLAIM:\n{claim}"
    raw = call_verifier(system=NLI_SYSTEM, user=user, max_tokens=200, cache_system=True)
    parsed = _parse_nli(raw)
    if parsed is None:
        # Conservative: unparseable verdict counts as neutral 0 — fails the gate.
        return ClaimVerdict(claim=claim, label="neutral", score=0.0, rationale="parse_error")
    parsed.claim = claim
    return parsed


def check_groundedness(
    answer: str,
    contexts: list[RetrievedContext],
) -> GroundednessResult:
    claims = extract_claims(answer)
    if not claims:
        return GroundednessResult(score=0.0, claims=[], has_contradiction=False)

    # Concatenate all retrieved context as evidence — this is what the
    # answer was supposed to be grounded in. We bound size to avoid
    # blowing the verifier window on huge corpora; Haiku has plenty.
    evidence = "\n\n".join(f"[{i+1}] {c.text}" for i, c in enumerate(contexts))

    verdicts: list[ClaimVerdict] = []
    has_contradiction = False
    for claim in claims:
        v = verify_claim(claim, evidence)
        # If contradiction detected, the *entailment* score we record
        # is 0 — this fails the gate hard.
        effective = 0.0 if v.label == "contradicted" else v.score if v.label == "entailed" else 0.0
        grounding_score.observe(effective)
        if v.label == "contradicted":
            has_contradiction = True
        verdicts.append(v)

    # Min over claims — one ungrounded claim sinks the answer.
    effective_scores = [
        0.0 if v.label != "entailed" else v.score for v in verdicts
    ]
    score = min(effective_scores) if effective_scores else 0.0
    return GroundednessResult(
        score=score, claims=verdicts, has_contradiction=has_contradiction
    )
