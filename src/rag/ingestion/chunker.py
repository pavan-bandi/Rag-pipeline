"""Small-to-big semantic chunker.

The single most-impactful retrieval choice. Two outputs per document:

  * Child chunks  (~256 tokens)  → embedded + indexed in Weaviate
  * Parent chunks (~1024 tokens) → stored in Postgres, fed to the LLM

Each child carries the parent_id it belongs to so retrieval can hop
small-to-big at query time. Splits respect sentence boundaries via a
simple regex; we don't pull in spaCy/nltk just for this.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass

import tiktoken

from rag.config import get_settings
from rag.ingestion.parser import ParsedSection

# `cl100k_base` is the tokenizer used by every modern model we care about
# for *counting*. We don't tokenize for embeddings here — Voyage handles that.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

_SENT_SPLIT = re.compile(r"(?<=[\.\!\?])\s+(?=[A-Z0-9\(\"'])")


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    doc_id: str
    ordinal: int
    text: str
    section_path: str
    token_count: int


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    ordinal: int
    text: str
    section_path: str
    token_count: int


def _count_tokens(text: str) -> int:
    return len(_TOKENIZER.encode(text, disallowed_special=()))


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def _pack(units: list[str], target_tokens: int, overlap_tokens: int) -> list[str]:
    """Greedy packing of sentences into windows close to target_tokens.

    Overlap is implemented by re-prepending sentences from the tail of the
    previous window — never breaks mid-sentence.
    """
    out: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    overlap_buffer: list[str] = []
    overlap_tok = 0

    for s in units:
        s_tok = _count_tokens(s)
        if cur_tok + s_tok > target_tokens and cur:
            out.append(" ".join(cur))
            # Start next window with overlap from tail of current
            cur, cur_tok = [], 0
            for past in reversed(overlap_buffer):
                t = _count_tokens(past)
                if cur_tok + t > overlap_tokens:
                    break
                cur.insert(0, past)
                cur_tok += t
            overlap_buffer.clear()
            overlap_tok = 0

        cur.append(s)
        cur_tok += s_tok
        overlap_buffer.append(s)
        overlap_tok += s_tok
        # keep buffer bounded
        while overlap_tok > overlap_tokens * 4 and overlap_buffer:
            overlap_tok -= _count_tokens(overlap_buffer.pop(0))

    if cur:
        out.append(" ".join(cur))
    return out


def chunk_document(
    *,
    doc_id: str,
    sections: list[ParsedSection],
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Two-level chunking. Sections are processed independently so a heading
    boundary never gets glued into a neighboring window."""
    s = get_settings()

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    parent_ord = 0
    child_ord = 0

    for sec in sections:
        sentences = _sentences(sec.text)
        if not sentences:
            continue

        parent_texts = _pack(sentences, s.chunk_parent_tokens, s.chunk_overlap_tokens)
        for pt in parent_texts:
            parent_id = str(uuid.uuid4())
            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_id=doc_id,
                    ordinal=parent_ord,
                    text=pt,
                    section_path=sec.section_path,
                    token_count=_count_tokens(pt),
                )
            )
            parent_ord += 1

            # Children inside *this* parent only — keeps the small-to-big
            # invariant: every child knows its parent.
            child_texts = _pack(
                _sentences(pt), s.chunk_child_tokens, s.chunk_overlap_tokens
            )
            for ct in child_texts:
                children.append(
                    ChildChunk(
                        chunk_id=str(uuid.uuid4()),
                        parent_id=parent_id,
                        doc_id=doc_id,
                        ordinal=child_ord,
                        text=ct,
                        section_path=sec.section_path,
                        token_count=_count_tokens(ct),
                    )
                )
                child_ord += 1

    return parents, children
