"""Semantic query cache and adaptive cost/latency router."""

from __future__ import annotations

import math
from collections import Counter, OrderedDict
from dataclasses import dataclass

from aegistrace.models import QueryResponse
from aegistrace.retrieval.hybrid import tokenize


def _cosine_text_sim(a: str, b: str) -> float:
    ta = Counter(tokenize(a))
    tb = Counter(tokenize(b))
    if not ta or not tb:
        return 0.0
    dot = sum(ta[k] * tb[k] for k in ta.keys() & tb.keys())
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    redacted_query: str
    response: QueryResponse


class SemanticCacheRouter:
    """LRU semantic cache + query complexity router with percentile latency tracking."""

    DEEP_SYNTHESIS_COST_USD = 0.0042
    FAST_EXTRACTIVE_COST_USD = 0.0004

    def __init__(self, similarity_threshold: float = 0.88, max_entries: int = 256) -> None:
        self._threshold = similarity_threshold
        self._max_entries = max_entries
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._latencies_ms: list[float] = []
        self._total_queries: int = 0
        self._cache_hits: int = 0
        self._total_cost_saved_usd: float = 0.0

    def lookup(self, redacted_query: str) -> tuple[QueryResponse | None, float]:
        """Return cached ``QueryResponse`` and similarity if above threshold."""
        best_key: str | None = None
        best_sim = 0.0
        for key, entry in self._entries.items():
            sim = _cosine_text_sim(redacted_query, entry.redacted_query)
            if sim > best_sim:
                best_sim = sim
                best_key = key

        if best_key is not None and best_sim >= self._threshold:
            self._entries.move_to_end(best_key)
            return self._entries[best_key].response, round(best_sim, 4)
        return None, round(best_sim, 4)

    def store(self, redacted_query: str, response: QueryResponse) -> None:
        """Store a verified response in the LRU semantic cache."""
        if not response.verified:
            return
        if len(self._entries) >= self._max_entries:
            self._entries.popitem(last=False)
        self._entries[redacted_query] = _CacheEntry(redacted_query=redacted_query, response=response)

    def select_tier(self, redacted_query: str) -> str:
        """Route simple factoid queries to FAST_EXTRACTIVE and multi-clause to DEEP_SYNTHESIS."""
        tokens = tokenize(redacted_query)
        has_multi_hop = any(w in redacted_query.lower() for w in ("compare", "contrast", "analyze", "why", "summarize"))
        if len(tokens) > 10 or has_multi_hop:
            return "DEEP_SYNTHESIS"
        return "FAST_EXTRACTIVE"

    def record_telemetry(self, latency_ms: float, cache_hit: bool, tier: str) -> tuple[float, float]:
        """Record latency and return ``(estimated_cost_usd, cost_saved_usd)``."""
        self._total_queries += 1
        self._latencies_ms.append(latency_ms)
        if cache_hit:
            self._cache_hits += 1
            saved = self.DEEP_SYNTHESIS_COST_USD
            self._total_cost_saved_usd += saved
            return 0.0, round(saved, 6)

        cost = self.DEEP_SYNTHESIS_COST_USD if tier == "DEEP_SYNTHESIS" else self.FAST_EXTRACTIVE_COST_USD
        saved = max(0.0, self.DEEP_SYNTHESIS_COST_USD - cost)
        self._total_cost_saved_usd += saved
        return round(cost, 6), round(saved, 6)

    def percentile(self, p: float) -> float:
        """Compute nearest-rank percentile latency in milliseconds."""
        if not self._latencies_ms:
            return 0.0
        ordered = sorted(self._latencies_ms)
        idx = min(len(ordered) - 1, max(0, math.ceil((p / 100.0) * len(ordered)) - 1))
        return round(ordered[idx], 3)

    @property
    def stats(self) -> dict[str, float | int]:
        rate = (self._cache_hits / self._total_queries) if self._total_queries else 0.0
        return {
            "total_queries": self._total_queries,
            "cache_hits": self._cache_hits,
            "cache_hit_rate": round(rate, 4),
            "p50_latency_ms": self.percentile(50),
            "p95_latency_ms": self.percentile(95),
            "total_cost_saved_usd": round(self._total_cost_saved_usd, 6),
        }
