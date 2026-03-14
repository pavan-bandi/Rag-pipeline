"""Format-aware text extraction.

Garbage in → hallucination out. Each parser preserves a `section_path`
so chunks can carry "Chapter 3 > 3.1 > Definitions" up to retrieval time.
"""
from __future__ import annotations

import io
import mimetypes
from dataclasses import dataclass, field

import trafilatura
from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader

from rag.logging import get_logger

log = get_logger(__name__)


@dataclass
class ParsedSection:
    text: str
    section_path: str = ""
    ordinal: int = 0


@dataclass
class ParsedDocument:
    text: str                          # full text (used for sha256 + minhash)
    sections: list[ParsedSection]      # structured for chunking
    title: str | None = None
    language: str | None = None
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #


def detect_mimetype(filename: str, declared: str | None = None) -> str:
    if declared:
        return declared
    mt, _ = mimetypes.guess_type(filename)
    return mt or "application/octet-stream"


def parse(filename: str, data: bytes, mimetype: str | None = None) -> ParsedDocument:
    mt = detect_mimetype(filename, mimetype)

    if mt == "application/pdf":
        return _parse_pdf(data)
    if mt in ("text/html", "application/xhtml+xml"):
        return _parse_html(data)
    if mt in (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ):
        return _parse_docx(data)
    if mt.startswith("text/"):
        return _parse_plain(data)

    # Fallback: try as plain text
    return _parse_plain(data)


# --------------------------------------------------------------------------- #
# Per-format parsers                                                          #
# --------------------------------------------------------------------------- #


def _parse_pdf(data: bytes) -> ParsedDocument:
    reader = PdfReader(io.BytesIO(data))
    sections: list[ParsedSection] = []
    chunks: list[str] = []
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        sections.append(ParsedSection(text=text, section_path=f"page {i + 1}", ordinal=i))
        chunks.append(text)

    title = None
    if reader.metadata:
        title = reader.metadata.title or None

    return ParsedDocument(
        text="\n\n".join(chunks),
        sections=sections,
        title=title,
        metadata={"page_count": len(reader.pages)},
    )


def _parse_html(data: bytes) -> ParsedDocument:
    # trafilatura strips boilerplate (nav, headers, ads) — way better than
    # raw BeautifulSoup for retrieval quality.
    extracted = trafilatura.extract(
        data.decode("utf-8", errors="replace"),
        favor_recall=False,
        include_comments=False,
        include_tables=True,
        deduplicate=True,
    ) or ""

    soup = BeautifulSoup(data, "lxml")
    title = (soup.title.string.strip() if soup.title and soup.title.string else None)

    sections: list[ParsedSection] = []
    current_path: list[str] = []
    ordinal = 0
    for el in soup.find_all(["h1", "h2", "h3", "p", "li"]):
        tag = el.name
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if tag in ("h1", "h2", "h3"):
            depth = int(tag[1])
            current_path = current_path[: depth - 1] + [text]
            continue
        sections.append(
            ParsedSection(
                text=text,
                section_path=" > ".join(current_path),
                ordinal=ordinal,
            )
        )
        ordinal += 1

    return ParsedDocument(
        text=extracted or soup.get_text(" ", strip=True),
        sections=sections or [ParsedSection(text=extracted, ordinal=0)],
        title=title,
    )


def _parse_docx(data: bytes) -> ParsedDocument:
    doc = DocxDocument(io.BytesIO(data))
    sections: list[ParsedSection] = []
    current_path: list[str] = []
    ordinal = 0
    full: list[str] = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        full.append(text)
        style = (para.style.name or "").lower() if para.style else ""
        if style.startswith("heading"):
            try:
                depth = int(style.replace("heading", "").strip() or "1")
            except ValueError:
                depth = 1
            current_path = current_path[: depth - 1] + [text]
            continue
        sections.append(
            ParsedSection(text=text, section_path=" > ".join(current_path), ordinal=ordinal)
        )
        ordinal += 1
    return ParsedDocument(text="\n\n".join(full), sections=sections)


def _parse_plain(data: bytes) -> ParsedDocument:
    text = data.decode("utf-8", errors="replace").strip()
    # Split on blank lines for naive section structure.
    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
    sections = [ParsedSection(text=b, ordinal=i) for i, b in enumerate(blocks)]
    return ParsedDocument(text=text, sections=sections or [ParsedSection(text=text, ordinal=0)])
