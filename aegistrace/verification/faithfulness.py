"""Atomic claim decomposition, evidence alignment, and faithfulness scoring."""

from __future__ import annotations

import re
from typing import Protocol

from aegistrace.models import ClaimVerification
from aegistrace.retrieval.chunker import split_sentences
from aegistrace.retrieval.hybrid import RankedChunk, tokenize

NUMERIC_OR_CODE_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b|\[[A-Z]+_[0-9a-f]{8}\]")


class AnswerGenerator(Protocol):
    """Protocol for pluggable grounded answer generators (local or remote LLM)."""

    def generate(self, query: str, evidence: list[RankedChunk]) -> str:
        """Synthesize an answer strictly grounded in ``evidence``."""


class ExtractiveGroundedGenerator:
    """Deterministic, citation-annotated extractive synthesizer for offline/CI reliability."""

    def generate(self, query: str, evidence: list[RankedChunk]) -> str:
        if not evidence:
            return "Insufficient verified evidence in the knowledge base to answer this query."

        q_tokens = set(tokenize(query))
        scored_sentences: list[tuple[float, str, str]] = []
        seen_sentences: set[str] = set()

        for item in evidence:
            for sent in split_sentences(item.chunk.text):
                norm = sent.lower()
                if norm in seen_sentences:
                    continue
                seen_sentences.add(norm)
                s_tokens = set(tokenize(sent))
                overlap = len(q_tokens & s_tokens)
                score = overlap / max(1, len(q_tokens)) + item.rrf_score
                scored_sentences.append((score, sent, item.chunk.chunk_id))

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        top_sents = scored_sentences[:3]
        if not top_sents:
            return "Insufficient verified evidence in the knowledge base to answer this query."

        return " ".join(f"{sent} [{cid}]" for _, sent, cid in top_sents)


class FaithfulnessVerifier:
    """Verifies each atomic claim in an answer against retrieved evidence chunks."""

    def __init__(self, support_threshold: float = 0.55) -> None:
        self._threshold = support_threshold

    def verify(
        self,
        answer: str,
        evidence: list[RankedChunk],
    ) -> tuple[float, bool, list[ClaimVerification]]:
        """Decompose ``answer`` into claims and score entailment against ``evidence``."""
        claims_raw = split_sentences(re.sub(r"\s*\[[^\]]+#c\d+\]", "", answer))
        if not claims_raw or not evidence:
            return 0.0, False, []

        # Refuse-to-answer statements are faithful by abstention if no claims are asserted.
        if len(claims_raw) == 1 and "insufficient verified evidence" in claims_raw[0].lower():
            return 1.0, True, [
                ClaimVerification(
                    claim=claims_raw[0],
                    supported=True,
                    confidence=1.0,
                    supporting_chunk_id=None,
                    matched_terms=[],
                )
            ]

        chunk_token_sets = [
            (item.chunk.chunk_id, set(tokenize(item.chunk.text)), set(NUMERIC_OR_CODE_RE.findall(item.chunk.text)))
            for item in evidence
        ]

        results: list[ClaimVerification] = []
        for claim in claims_raw:
            c_tokens = set(tokenize(claim))
            c_numbers = set(NUMERIC_OR_CODE_RE.findall(claim))
            if not c_tokens:
                continue

            best_conf = 0.0
            best_cid: str | None = None
            best_matched: list[str] = []

            for cid, e_tokens, e_numbers in chunk_token_sets:
                matched = sorted(c_tokens & e_tokens)
                lexical_cov = len(matched) / len(c_tokens)
                # Penalize hallucinated numbers or PII tokens absent from the evidence chunk.
                num_penalty = 0.0
                if c_numbers and not c_numbers.issubset(e_numbers):
                    num_penalty = 0.45
                conf = max(0.0, round(lexical_cov - num_penalty, 4))
                if conf > best_conf:
                    best_conf = conf
                    best_cid = cid
                    best_matched = matched

            results.append(
                ClaimVerification(
                    claim=claim,
                    supported=best_conf >= self._threshold,
                    confidence=best_conf,
                    supporting_chunk_id=best_cid,
                    matched_terms=best_matched[:8],
                )
            )

        if not results:
            return 0.0, False, []

        avg_score = round(sum(r.confidence for r in results) / len(results), 4)
        all_supported = all(r.supported for r in results) and avg_score >= self._threshold
        return avg_score, all_supported, results
