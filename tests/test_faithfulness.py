"""Tests for claim-level faithfulness verification and hallucination detection."""

from aegistrace.retrieval.chunker import TextChunk
from aegistrace.retrieval.hybrid import RankedChunk
from aegistrace.verification.faithfulness import FaithfulnessVerifier


def _sample_evidence() -> list[RankedChunk]:
    chunk = TextChunk(
        chunk_id="fin#c0",
        doc_id="fin",
        title="FinTech Policy",
        source="vault",
        classification="CONFIDENTIAL",
        text="Cross-border wire transfers exceeding $10,000 require dual-officer sign-off within 15 minutes.",
    )
    return [RankedChunk(chunk=chunk, rrf_score=0.032, bm25_rank=1, dense_rank=1)]


def test_supported_claim_passes_verification() -> None:
    verifier = FaithfulnessVerifier(support_threshold=0.55)
    score, verified, claims = verifier.verify(
        "Cross-border wire transfers exceeding $10,000 require dual-officer sign-off within 15 minutes. [fin#c0]",
        _sample_evidence(),
    )
    assert verified is True
    assert score >= 0.85
    assert len(claims) == 1
    assert claims[0].supported is True


def test_hallucinated_number_fails_verification() -> None:
    verifier = FaithfulnessVerifier(support_threshold=0.55)
    score, verified, claims = verifier.verify(
        "Cross-border wire transfers exceeding $99,999 require dual-officer sign-off within 48 hours.",
        _sample_evidence(),
    )
    assert verified is False
    assert claims[0].supported is False
    assert score < 0.55
