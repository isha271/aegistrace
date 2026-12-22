"""Hybrid BM25Okapi + TF-IDF Cosine Vector Retrieval with Reciprocal Rank Fusion."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from aegistrace.retrieval.chunker import TextChunk

TOKEN_RE = re.compile(r"\[[A-Z]+_[0-9a-f]{8}\]|[a-z0-9]+(?:[-_][a-z0-9]+)*", re.I)

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were", "will",
    "with", "what", "which", "who", "whom", "when", "where", "why", "how", "this",
})


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize text while preserving redacted PII tokens as atomic terms."""
    tokens = [t.lower() for t in TOKEN_RE.findall(text)]
    if not remove_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


@dataclass(frozen=True)
class RankedChunk:
    """Retrieved chunk with hybrid RRF score and individual retriever ranks."""

    chunk: TextChunk
    rrf_score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridRetriever:
    """In-memory hybrid search combining BM25Okapi and L2-normalized TF-IDF cosine."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, rrf_k: int = 60) -> None:
        self._k1 = k1
        self._b = b
        self._rrf_k = rrf_k
        self._chunks: list[TextChunk] = []
        self._chunk_ids: set[str] = set()
        self._doc_tokens: list[list[str]] = []
        self._doc_freqs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._tfidf_norms: list[float] = []
        self._avg_dl: float = 0.0

    def add_chunks(self, chunks: list[TextChunk]) -> int:
        """Index new chunks (deduplicated by chunk_id) and rebuild IDF/BM25 statistics."""
        added = 0
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            self._chunk_ids.add(chunk.chunk_id)
            tokens = tokenize(f"{chunk.title} {chunk.text}")
            self._chunks.append(chunk)
            self._doc_tokens.append(tokens)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            for term in tf:
                self._df[term] += 1
            added += 1

        if added:
            self._rebuild_stats()
        return added

    def _rebuild_stats(self) -> None:
        n_docs = len(self._chunks)
        if n_docs == 0:
            self._avg_dl = 0.0
            return
        self._avg_dl = sum(len(t) for t in self._doc_tokens) / n_docs
        self._idf = {
            term: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self._df.items()
        }
        self._tfidf_norms = []
        for tf in self._doc_freqs:
            sq_sum = sum(((1.0 + math.log(count)) * self._idf.get(term, 0.0)) ** 2 for term, count in tf.items())
            self._tfidf_norms.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def _bm25_scores(self, query_tokens: list[str]) -> list[tuple[int, float]]:
        scores: list[tuple[int, float]] = []
        avg_dl = self._avg_dl or 1.0
        for idx, tf in enumerate(self._doc_freqs):
            dl = len(self._doc_tokens[idx])
            score = 0.0
            for term in query_tokens:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = f + self._k1 * (1.0 - self._b + self._b * (dl / avg_dl))
                score += idf * ((f * (self._k1 + 1.0)) / denom)
            if score > 0.0:
                scores.append((idx, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def _dense_cosine_scores(self, query_tokens: list[str]) -> list[tuple[int, float]]:
        q_tf = Counter(query_tokens)
        q_vec: dict[str, float] = {
            term: (1.0 + math.log(cnt)) * self._idf.get(term, 0.0)
            for term, cnt in q_tf.items()
            if term in self._idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values()))
        if q_norm == 0.0:
            return []

        scores: list[tuple[int, float]] = []
        for idx, tf in enumerate(self._doc_freqs):
            dot = 0.0
            for term, q_w in q_vec.items():
                cnt = tf.get(term, 0)
                if cnt > 0:
                    d_w = (1.0 + math.log(cnt)) * self._idf[term]
                    dot += q_w * d_w
            if dot > 0.0:
                scores.append((idx, dot / (q_norm * self._tfidf_norms[idx])))
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    def search(self, query: str, top_k: int = 4) -> list[RankedChunk]:
        """Run BM25 + TF-IDF cosine and fuse rankings with Reciprocal Rank Fusion."""
        if not self._chunks:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        pool_k = max(top_k * 3, 12)
        bm25_ranked = self._bm25_scores(query_tokens)[:pool_k]
        dense_ranked = self._dense_cosine_scores(query_tokens)[:pool_k]

        bm25_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_ranked)}
        dense_rank_map = {idx: rank + 1 for rank, (idx, _) in enumerate(dense_ranked)}

        rrf_scores: dict[int, float] = {}
        for idx, rank in bm25_rank_map.items():
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self._rrf_k + rank)
        for idx, rank in dense_rank_map.items():
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (self._rrf_k + rank)

        ordered = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            RankedChunk(
                chunk=self._chunks[idx],
                rrf_score=round(score, 6),
                bm25_rank=bm25_rank_map.get(idx),
                dense_rank=dense_rank_map.get(idx),
            )
            for idx, score in ordered
        ]

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)
