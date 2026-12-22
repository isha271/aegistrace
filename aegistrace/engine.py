"""End-to-end AegisTrace zero-trust RAG & verification orchestrator."""

from __future__ import annotations

import os
import time
import uuid

from aegistrace.audit.ledger import AuditLedger
from aegistrace.config import AegisConfig
from aegistrace.models import (
    AuditEntry,
    AuditVerifyResponse,
    DocumentInput,
    EvidenceSpan,
    IngestResponse,
    MetricsSnapshot,
    QueryRequest,
    QueryResponse,
    RoutingTelemetry,
    SecurityReport,
)
from aegistrace.retrieval.chunker import chunk_document
from aegistrace.retrieval.hybrid import HybridRetriever
from aegistrace.routing.cache_router import SemanticCacheRouter
from aegistrace.security.injection_guard import InjectionGuard
from aegistrace.security.pii_vault import PIIVault
from aegistrace.storage import MemoryStateStore, StateStore
from aegistrace.verification.faithfulness import (
    AnswerGenerator,
    ExtractiveGroundedGenerator,
    FaithfulnessVerifier,
)
from aegistrace.verification.llm_adapter import OpenAICompatibleGenerator

TELEMETRY_KEY = "telemetry_state"
CUSTOM_DOCS_KEY = "custom_documents"


class AegisEngine:
    """Coordinates zero-trust ingestion, hybrid retrieval, verification, and auditability."""

    def __init__(
        self,
        config: AegisConfig | None = None,
        generator: AnswerGenerator | None = None,
        store: StateStore | None = None,
    ) -> None:
        self.config = config or AegisConfig()
        self.store: StateStore = store or MemoryStateStore()
        self.vault = PIIVault(self.config.hmac_secret_hex)
        self.guard = InjectionGuard(self.config.injection_block_threshold)
        self.retriever = HybridRetriever(
            k1=self.config.bm25_k1,
            b=self.config.bm25_b,
            rrf_k=self.config.rrf_k,
        )
        if generator is not None:
            self.generator: AnswerGenerator = generator
        elif os.getenv("AEGISTRACE_LLM_API_KEY", "").strip():
            self.generator = OpenAICompatibleGenerator()
        else:
            self.generator = ExtractiveGroundedGenerator()
        self.verifier = FaithfulnessVerifier(self.config.faithfulness_threshold)
        self.router = SemanticCacheRouter(
            similarity_threshold=self.config.semantic_cache_threshold,
            max_entries=self.config.semantic_cache_max_entries,
        )
        self.ledger = AuditLedger(store=self.store)
        self._blocked_injections: int = 0
        self._faithfulness_scores: list[float] = []
        self._load_persisted_state()

    def _load_persisted_state(self) -> None:
        if self.store.mode == "in_memory":
            return
        t_state = self.store.get_json(TELEMETRY_KEY, {})
        if isinstance(t_state, dict) and t_state:
            self._blocked_injections = int(t_state.get("blocked_injections", 0))
            self._faithfulness_scores = [float(x) for x in t_state.get("faithfulness_scores", [])]
            self.router._total_queries = int(t_state.get("total_queries", 0))
            self.router._cache_hits = int(t_state.get("cache_hits", 0))
            self.router._total_cost_saved_usd = float(t_state.get("total_cost_saved_usd", 0.0))
            self.router._latencies_ms = [float(x) for x in t_state.get("latencies_ms", [])]

        custom_docs = self.store.get_json(CUSTOM_DOCS_KEY, [])
        if isinstance(custom_docs, list) and custom_docs:
            self._index_documents([DocumentInput(**d) for d in custom_docs], persist=False)

    def _save_telemetry_state(self) -> None:
        if self.store.mode == "in_memory":
            return
        self.store.set_json(
            TELEMETRY_KEY,
            {
                "blocked_injections": self._blocked_injections,
                "faithfulness_scores": self._faithfulness_scores[-200:],
                "total_queries": self.router._total_queries,
                "cache_hits": self.router._cache_hits,
                "total_cost_saved_usd": self.router._total_cost_saved_usd,
                "latencies_ms": self.router._latencies_ms[-200:],
            },
        )

    def _index_documents(self, documents: list[DocumentInput], persist: bool) -> IngestResponse:
        total_chunks = 0
        total_pii = 0
        injection_flags: list[str] = []
        accepted_docs: list[dict[str, object]] = []

        for doc in documents:
            guard_res = self.guard.inspect(doc.content)
            if guard_res.blocked:
                injection_flags.append(f"{doc.doc_id}:{','.join(guard_res.triggered_rules)}")
                continue

            redacted_text, pii_count = self.vault.redact(doc.content)
            total_pii += pii_count
            chunks = chunk_document(
                doc_id=doc.doc_id,
                title=doc.title,
                source=doc.source,
                classification=doc.classification,
                content=redacted_text,
                max_chars=self.config.chunk_max_chars,
                overlap_sentences=self.config.chunk_overlap_sentences,
            )
            total_chunks += self.retriever.add_chunks(chunks)
            accepted_docs.append(doc.model_dump())

        if persist and accepted_docs and self.store.mode != "in_memory":
            existing = self.store.get_json(CUSTOM_DOCS_KEY, [])
            if not isinstance(existing, list):
                existing = []
            existing_ids = {d.get("doc_id") for d in existing if isinstance(d, dict)}
            for d in accepted_docs:
                if d["doc_id"] not in existing_ids:
                    existing.append(d)
            self.store.set_json(CUSTOM_DOCS_KEY, existing)

        return IngestResponse(
            documents_ingested=len(documents) - len(injection_flags),
            chunks_indexed=total_chunks,
            pii_entities_redacted=total_pii,
            injection_flags=injection_flags,
        )

    def ingest(self, documents: list[DocumentInput], persist: bool = True) -> IngestResponse:
        """Redact PII, scan for indirect prompt injections, chunk, and index documents."""
        return self._index_documents(documents, persist=persist)

    def query(self, request: QueryRequest) -> QueryResponse:
        """Execute zero-trust RAG inference with verification, caching, and audit logging."""
        t0 = time.perf_counter()
        request_id = f"req_{uuid.uuid4().hex[:12]}"

        if self.store.mode != "in_memory":
            self._load_persisted_state()

        redacted_query, q_pii_count = self.vault.redact(request.query)
        guard_res = self.guard.inspect(redacted_query)

        if guard_res.blocked:
            self._blocked_injections += 1
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            cost_usd, saved_usd = self.router.record_telemetry(latency_ms, False, "FAST_EXTRACTIVE")
            audit_entry = self.ledger.append(
                request_id=request_id,
                redacted_query=redacted_query,
                evidence_texts=[],
                faithfulness_score=0.0,
                injection_blocked=True,
                route_tier="FAST_EXTRACTIVE",
                latency_ms=latency_ms,
            )
            self._save_telemetry_state()
            return QueryResponse(
                request_id=request_id,
                answer="Request blocked by AegisTrace InjectionGuard due to adversarial instruction pattern.",
                faithfulness_score=0.0,
                verified=False,
                claims=[],
                evidence=[],
                security=SecurityReport(
                    injection_blocked=True,
                    injection_risk_score=guard_res.risk_score,
                    triggered_rules=guard_res.triggered_rules,
                    query_pii_redacted=q_pii_count,
                    redacted_query=redacted_query,
                ),
                routing=RoutingTelemetry(
                    route_tier="FAST_EXTRACTIVE",
                    cache_hit=False,
                    cache_similarity=0.0,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost_usd,
                    cost_saved_usd=saved_usd,
                ),
                audit_entry_hash=audit_entry.entry_hash,
                audit_entry=audit_entry,
                metrics_snapshot=self.metrics(),
            )

        cached_resp, cache_sim = self.router.lookup(redacted_query)
        if cached_resp is not None:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            cost_usd, saved_usd = self.router.record_telemetry(latency_ms, True, "CACHE_HIT")
            self._faithfulness_scores.append(cached_resp.faithfulness_score)
            audit_entry = self.ledger.append(
                request_id=request_id,
                redacted_query=redacted_query,
                evidence_texts=[e.text for e in cached_resp.evidence],
                faithfulness_score=cached_resp.faithfulness_score,
                injection_blocked=False,
                route_tier="CACHE_HIT",
                latency_ms=latency_ms,
            )
            self._save_telemetry_state()
            answer_out = self.vault.rehydrate(cached_resp.answer) if request.reveal_pii else cached_resp.answer
            return QueryResponse(
                request_id=request_id,
                answer=answer_out,
                faithfulness_score=cached_resp.faithfulness_score,
                verified=cached_resp.verified,
                claims=cached_resp.claims,
                evidence=cached_resp.evidence,
                security=SecurityReport(
                    injection_blocked=False,
                    injection_risk_score=guard_res.risk_score,
                    triggered_rules=guard_res.triggered_rules,
                    query_pii_redacted=q_pii_count,
                    redacted_query=redacted_query,
                ),
                routing=RoutingTelemetry(
                    route_tier="CACHE_HIT",
                    cache_hit=True,
                    cache_similarity=cache_sim,
                    latency_ms=latency_ms,
                    estimated_cost_usd=cost_usd,
                    cost_saved_usd=saved_usd,
                ),
                audit_entry_hash=audit_entry.entry_hash,
                audit_entry=audit_entry,
                metrics_snapshot=self.metrics(),
            )

        tier = self.router.select_tier(redacted_query)
        ranked = self.retriever.search(redacted_query, top_k=request.top_k)
        raw_answer = self.generator.generate(redacted_query, ranked)
        faithfulness_score, verified, claims = self.verifier.verify(raw_answer, ranked)
        self._faithfulness_scores.append(faithfulness_score)

        evidence_spans = [
            EvidenceSpan(
                chunk_id=r.chunk.chunk_id,
                doc_id=r.chunk.doc_id,
                title=r.chunk.title,
                text=r.chunk.text,
                rrf_score=r.rrf_score,
                bm25_rank=r.bm25_rank,
                dense_rank=r.dense_rank,
            )
            for r in ranked
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        cost_usd, saved_usd = self.router.record_telemetry(latency_ms, False, tier)
        audit_entry = self.ledger.append(
            request_id=request_id,
            redacted_query=redacted_query,
            evidence_texts=[r.chunk.text for r in ranked],
            faithfulness_score=faithfulness_score,
            injection_blocked=False,
            route_tier=tier,
            latency_ms=latency_ms,
        )
        self._save_telemetry_state()
        snapshot = self.metrics()

        cacheable = QueryResponse(
            request_id=request_id,
            answer=raw_answer,
            faithfulness_score=faithfulness_score,
            verified=verified,
            claims=claims,
            evidence=evidence_spans,
            security=SecurityReport(
                injection_blocked=False,
                injection_risk_score=guard_res.risk_score,
                triggered_rules=guard_res.triggered_rules,
                query_pii_redacted=q_pii_count,
                redacted_query=redacted_query,
            ),
            routing=RoutingTelemetry(
                route_tier=tier,  # type: ignore[arg-type]
                cache_hit=False,
                cache_similarity=cache_sim,
                latency_ms=latency_ms,
                estimated_cost_usd=cost_usd,
                cost_saved_usd=saved_usd,
            ),
            audit_entry_hash=audit_entry.entry_hash,
            audit_entry=audit_entry,
            metrics_snapshot=snapshot,
        )
        self.router.store(redacted_query, cacheable)

        if request.reveal_pii:
            return cacheable.model_copy(update={"answer": self.vault.rehydrate(raw_answer)})
        return cacheable

    def metrics(self) -> MetricsSnapshot:
        """Return aggregate control-plane metrics and ledger integrity state."""
        if self.store.mode != "in_memory":
            self._load_persisted_state()
        r_stats = self.router.stats
        avg_faith = (
            round(sum(self._faithfulness_scores) / len(self._faithfulness_scores), 4)
            if self._faithfulness_scores
            else 0.0
        )
        chain_check = self.ledger.verify_chain()
        return MetricsSnapshot(
            total_queries=int(r_stats["total_queries"]),
            cache_hits=int(r_stats["cache_hits"]),
            cache_hit_rate=float(r_stats["cache_hit_rate"]),
            blocked_injections=self._blocked_injections,
            avg_faithfulness=avg_faith,
            p50_latency_ms=float(r_stats["p50_latency_ms"]),
            p95_latency_ms=float(r_stats["p95_latency_ms"]),
            total_cost_saved_usd=float(r_stats["total_cost_saved_usd"]),
            indexed_chunks=self.retriever.chunk_count,
            audit_chain_valid=chain_check.valid,
            persistence_mode=self.store.mode,
        )

    def verify_audit_chain(self) -> AuditVerifyResponse:
        return self.ledger.verify_chain()

    def audit_entries(self) -> list[AuditEntry]:
        return self.ledger.entries


def default_demo_documents() -> list[DocumentInput]:
    """Curated Enterprise FinTech, Security & SOC 2 compliance documents."""
    return [
        DocumentInput(
            doc_id="fin-kyc-2026",
            title="FinTech KYC & Cross-Border Wire Compliance Policy",
            source="compliance-vault",
            classification="RESTRICTED",
            content=(
                "All cross-border wire transfers exceeding $10,000 require dual-officer sign-off and "
                "automated sanctions screening within 15 minutes. Customer account ACCT-99284710 "
                "belonging to compliance contact john.doe@finbank.example (SSN 123-45-6789) was "
                "flagged for enhanced due diligence under AML Rule 4.2. Audit logs must retain SHA-256 "
                "hashes of all screening payloads for 7 years without storing raw PII in plaintext."
            ),
        ),
        DocumentInput(
            doc_id="sec-rag-arch",
            title="Zero-Trust Enterprise RAG Architecture Standard",
            source="security-engineering",
            classification="CONFIDENTIAL",
            content=(
                "Enterprise RAG pipelines must tokenize SSN, PAN, email, and payment card numbers "
                "using deterministic HMAC-SHA256 pseudonyms before vector indexing. Hybrid retrieval "
                "combines BM25Okapi lexical scoring with dense cosine similarity via Reciprocal Rank "
                "Fusion (RRF) with k=60. Every generated claim must pass span-level faithfulness "
                "verification above 0.55 before delivery."
            ),
        ),
        DocumentInput(
            doc_id="sec-soc2-retention",
            title="SOC 2 Type II Access Control & Key Rotation Standard",
            source="infosec-governance",
            classification="RESTRICTED",
            content=(
                "Boundary PII rehydration is restricted strictly to Compliance Admin principals via "
                "role-based access control (RBAC); Analyst roles receive tokenized pseudonyms only. "
                "Cryptographic HMAC keys rotate every 90 days using versioned keyrings, and all "
                "tamper-evident audit ledger roots are verified before compliance sign-off."
            ),
        ),
    ]
