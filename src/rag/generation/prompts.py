"""Constrained prompts. Every word is load-bearing.

The generation prompt is the *contract*: the LLM is a formatter, not a
reasoner. It must answer ONLY from numbered context blocks and emit a
[Sn] marker after every claim. The structured tail (`---SOURCES---`)
makes citation parsing deterministic — no LLM JSON-mode required.
"""
from __future__ import annotations

from rag.retrieval.orchestrator import RetrievedContext

GENERATION_SYSTEM = """You are a grounded answer engine. Your job is to synthesize
information from retrieved context blocks into a clear, accurate answer.

ABSOLUTE RULES (violation = severe error):
1. Use ONLY information from the numbered CONTEXT blocks below.
2. Do NOT use any prior knowledge, training data, or world knowledge.
3. Do NOT infer, extrapolate, speculate, or "fill in" missing information.
4. Every factual claim in your answer MUST be followed by a citation marker
   in the form [S1], [S2], etc., where the number matches the CONTEXT block.
5. If the context does not contain enough information to answer the question,
   respond with EXACTLY this string and nothing else:
   "INSUFFICIENT_CONTEXT"
6. If the context contains conflicting information about the question,
   surface the conflict explicitly — cite both sides.
7. Do not begin with greetings, preambles, or "Based on the context...".
   Start with the answer.
8. Keep the answer focused. No filler, no apology, no meta-commentary.

OUTPUT FORMAT:
<answer text with [Sn] citations>

---SOURCES---
S1: <one-line summary of source 1's relevant content>
S2: <one-line summary of source 2's relevant content>
..."""


def render_context_block(contexts: list[RetrievedContext]) -> str:
    """Number contexts S1..Sn so the LLM can cite them stably.
    Source uri + section path are included so the model can tie a claim
    to a precise location, but the model is told to cite by [Sn] only.
    """
    lines: list[str] = []
    for i, c in enumerate(contexts, start=1):
        header_bits = []
        if c.title:
            header_bits.append(c.title)
        if c.section_path:
            header_bits.append(c.section_path)
        if c.source_uri:
            header_bits.append(c.source_uri)
        header = " | ".join(header_bits) if header_bits else "(unknown source)"
        lines.append(f"[S{i}] ({header})\n{c.text}")
    return "\n\n".join(lines)


def build_user_prompt(query: str, contexts: list[RetrievedContext]) -> str:
    return (
        "CONTEXT:\n"
        f"{render_context_block(contexts)}\n\n"
        f"QUESTION:\n{query}\n\n"
        "Answer following the rules in the system prompt."
    )


# --- Verifier prompts (Haiku) ---------------------------------------------- #

NLI_SYSTEM = """You verify whether a CLAIM is entailed by EVIDENCE.

Output a single JSON object on one line:
{"label": "entailed" | "neutral" | "contradicted", "score": <float in [0,1]>, "rationale": "<<= 20 words>"}

- "entailed": EVIDENCE clearly supports CLAIM.
- "contradicted": EVIDENCE clearly contradicts CLAIM.
- "neutral": EVIDENCE neither supports nor contradicts (DEFAULT for ambiguity).
- score: your confidence (0..1) in the chosen label.

Output ONLY the JSON object. No prose."""


CLAIM_EXTRACTION_SYSTEM = """You extract atomic factual claims from an ANSWER.

Rules:
- Each claim is one self-contained sentence.
- Strip citation markers like [S1].
- Skip non-factual sentences (greetings, hedges, meta-statements).
- Output a JSON array of strings. Maximum 12 claims. Output ONLY the JSON."""


FALSIFICATION_QUERY_SYSTEM = """You generate ONE search query designed to find evidence
that would CONTRADICT or QUALIFY the given CLAIM.

Rules:
- The query should target potential counter-evidence, exceptions,
  retractions, or scope limitations.
- Do NOT simply rephrase the claim.
- Output ONLY the query string. No quotes, no commentary."""


ANSWER_RELEVANCE_SYSTEM = """You score whether an ANSWER actually addresses the QUESTION asked.

Output a single JSON object: {"score": <float in [0,1]>, "rationale": "<<= 20 words>"}
- 1.0 = directly and completely answers the question.
- 0.5 = partially answers, or addresses an adjacent question.
- 0.0 = does not address the question.
Output ONLY the JSON."""
