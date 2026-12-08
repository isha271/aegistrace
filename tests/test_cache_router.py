"""Tests for semantic query cache, complexity router, and percentile telemetry."""

from aegistrace.engine import AegisEngine, default_demo_documents
from aegistrace.models import QueryRequest
from aegistrace.routing.cache_router import SemanticCacheRouter


def test_semantic_cache_eviction_and_percentiles() -> None:
    router = SemanticCacheRouter(similarity_threshold=0.85, max_entries=2)
    router.record_telemetry(1.0, False, "FAST_EXTRACTIVE")
    router.record_telemetry(5.0, False, "DEEP_SYNTHESIS")
    router.record_telemetry(10.0, True, "CACHE_HIT")

    assert router.percentile(50) == 5.0
    assert router.percentile(95) == 10.0
    assert router.stats["cache_hits"] == 1
    assert router.select_tier("Compare and analyze AML wire rules across regions") == "DEEP_SYNTHESIS"
    assert router.select_tier("Wire limit?") == "FAST_EXTRACTIVE"


def test_near_duplicate_query_hits_semantic_cache() -> None:
    engine = AegisEngine()
    engine.ingest(default_demo_documents())
    r1 = engine.query(QueryRequest(query="What is the AML Rule 4.2 wire transfer policy?"))
    r2 = engine.query(QueryRequest(query="What is AML Rule 4.2 wire transfer policy"))
    assert r1.verified is True
    assert r2.routing.cache_hit is True
    assert r2.routing.cache_similarity >= 0.88
