"""Pydantic v2 schemas for AegisTrace API, verification, and auditability."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DocumentInput(BaseModel):
    """Input document submitted for zero-trust ingestion."""

    doc_id: str = Field(..., min_length=1, max_length=128)
    title: str = Field(..., min_length=1, max_length=256)
    source: str = Field(default="internal-kb", max_length=128)
    classification: Literal["PUBLIC", "CONFIDENTIAL", "RESTRICTED"] = "CONFIDENTIAL"
    content: str = Field(..., min_length=10)


class IngestResponse(BaseModel):
    """Summary returned after redacting, chunking, and indexing documents."""

    documents_ingested: int
    chunks_indexed: int
    pii_entities_redacted: int
    injection_flags: list[str] = Field(default_factory=list)


class QueryRequest(BaseModel):
    """Inference request sent to the AegisTrace control plane."""

    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=4, ge=1, le=10)
    reveal_pii: bool = Field(
        default=False,
        description="If true, authorized caller receives re-hydrated PII at the boundary.",
    )


class EvidenceSpan(BaseModel):
    """Retrieved chunk and its hybrid RRF ranking breakdown."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    rrf_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class ClaimVerification(BaseModel):
    """Per-claim faithfulness verification against retrieved evidence."""

    claim: str
    supported: bool
    confidence: float
    supporting_chunk_id: str | None = None
    matched_terms: list[str] = Field(default_factory=list)


class SecurityReport(BaseModel):
    """Security posture telemetry for a single request."""

    injection_blocked: bool
    injection_risk_score: float
    triggered_rules: list[str] = Field(default_factory=list)
    query_pii_redacted: int = 0
    redacted_query: str


class RoutingTelemetry(BaseModel):
    """Latency, semantic cache, and cost-savings metrics."""

    route_tier: Literal["CACHE_HIT", "FAST_EXTRACTIVE", "DEEP_SYNTHESIS"]
    cache_hit: bool
    cache_similarity: float = 0.0
    latency_ms: float
    estimated_cost_usd: float
    cost_saved_usd: float


class AuditEntry(BaseModel):
    """Tamper-evident hash-chained audit record."""

    index: int
    timestamp_utc: str
    request_id: str
    query_sha256: str
    evidence_hashes: list[str]
    faithfulness_score: float
    injection_blocked: bool
    route_tier: str
    latency_ms: float
    prev_hash: str
    entry_hash: str


class AuditVerifyResponse(BaseModel):
    """Result of cryptographic chain verification across the audit ledger."""

    valid: bool
    total_entries: int
    broken_at_index: int | None = None
    head_hash: str


class MetricsSnapshot(BaseModel):
    """Aggregate control-plane observability metrics."""

    total_queries: int
    cache_hits: int
    cache_hit_rate: float
    blocked_injections: int
    avg_faithfulness: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_cost_saved_usd: float
    indexed_chunks: int
    audit_chain_valid: bool
    persistence_mode: str = "in_memory"


class QueryResponse(BaseModel):
    """Full verifiable, explainable response from AegisTrace."""

    request_id: str
    answer: str
    faithfulness_score: float
    verified: bool
    claims: list[ClaimVerification]
    evidence: list[EvidenceSpan]
    security: SecurityReport
    routing: RoutingTelemetry
    audit_entry_hash: str
    audit_entry: AuditEntry | None = None
    metrics_snapshot: MetricsSnapshot | None = None


class ProxyChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    role: Literal["system", "user", "assistant"]
    content: str


class ProxyChatRequest(BaseModel):
    """Drop-in OpenAI-compatible chat completions request proxied through AegisTrace."""

    model: str = "gpt-4o-mini"
    messages: list[ProxyChatMessage] = Field(..., min_length=1)
    reveal_pii: bool = False
