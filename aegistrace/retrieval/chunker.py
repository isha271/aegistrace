"""Sentence-aware overlapping chunker preserving document provenance."""

from __future__ import annotations

import re
from dataclasses import dataclass

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[])")


@dataclass(frozen=True)
class TextChunk:
    """Indexed document chunk with provenance metadata."""

    chunk_id: str
    doc_id: str
    title: str
    source: str
    classification: str
    text: str


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences while keeping PII tokens intact."""
    cleaned = " ".join(text.strip().split())
    if not cleaned:
        return []
    parts = [s.strip() for s in SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    return parts


def chunk_document(
    doc_id: str,
    title: str,
    source: str,
    classification: str,
    content: str,
    max_chars: int = 420,
    overlap_sentences: int = 1,
) -> list[TextChunk]:
    """Pack sentences into bounded chunks with configurable sentence overlap."""
    sentences = split_sentences(content)
    if not sentences:
        return []

    chunks: list[TextChunk] = []
    idx = 0
    chunk_num = 0
    while idx < len(sentences):
        current: list[str] = []
        current_len = 0
        cursor = idx
        while cursor < len(sentences):
            sent = sentences[cursor]
            added_len = len(sent) + (1 if current else 0)
            if current and current_len + added_len > max_chars:
                break
            current.append(sent)
            current_len += added_len
            cursor += 1

        chunks.append(
            TextChunk(
                chunk_id=f"{doc_id}#c{chunk_num}",
                doc_id=doc_id,
                title=title,
                source=source,
                classification=classification,
                text=" ".join(current),
            )
        )
        chunk_num += 1
        if cursor >= len(sentences):
            break
        step = max(1, len(current) - overlap_sentences)
        idx += step

    return chunks
