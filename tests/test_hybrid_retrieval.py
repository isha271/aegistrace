"""Tests for chunking and Hybrid BM25 + TF-IDF RRF retrieval."""

from aegistrace.retrieval.chunker import chunk_document
from aegistrace.retrieval.hybrid import HybridRetriever


def test_hybrid_rrf_ranks_relevant_chunk_first() -> None:
    chunks = []
    chunks.extend(
        chunk_document(
            doc_id="doc-aml",
            title="AML Wire Policy",
            source="policy",
            classification="CONFIDENTIAL",
            content="Cross-border wire transfers above $10,000 require dual-officer sign-off within 15 minutes.",
        )
    )
    chunks.extend(
        chunk_document(
            doc_id="doc-ppg",
            title="Biosensor PPG",
            source="med",
            classification="CONFIDENTIAL",
            content="Dual-wavelength 660nm and 940nm PPG sensors measure blood glucose non-invasively.",
        )
    )

    retriever = HybridRetriever()
    retriever.add_chunks(chunks)
    results = retriever.search("dual-officer sign-off for wire transfers", top_k=2)

    assert len(results) >= 1
    assert results[0].chunk.doc_id == "doc-aml"
