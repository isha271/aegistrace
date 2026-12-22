"""FastAPI control-plane service for AegisTrace."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse

from aegistrace.engine import AegisEngine, default_demo_documents
from aegistrace.models import (
    AuditEntry,
    AuditVerifyResponse,
    DocumentInput,
    IngestResponse,
    MetricsSnapshot,
    ProxyChatRequest,
    QueryRequest,
    QueryResponse,
)
from aegistrace.storage import MemoryStateStore, build_default_store

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(seed_demo: bool = True, in_memory_only: bool = False) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AegisTrace Control Plane",
        version="1.1.0",
        description="Zero-Trust, Cryptographically Verifiable & Explainable Enterprise RAG Engine",
    )
    store = MemoryStateStore() if in_memory_only else build_default_store()
    engine = AegisEngine(store=store)
    if seed_demo:
        engine.ingest(default_demo_documents(), persist=False)

    app.state.engine = engine

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    @app.get("/api/index", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if index_path.exists():
            return HTMLResponse(index_path.read_text(encoding="utf-8"))
        return HTMLResponse("<h1>AegisTrace API</h1><p>Visit <a href='/docs'>/docs</a>.</p>")

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "indexed_chunks": engine.retriever.chunk_count,
            "audit_chain_valid": engine.verify_audit_chain().valid,
            "persistence_mode": engine.store.mode,
        }

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest_documents(documents: list[DocumentInput]) -> IngestResponse:
        return engine.ingest(documents, persist=True)

    @app.post("/v1/query", response_model=QueryResponse)
    def query_rag(
        request: QueryRequest,
        x_aegis_role: str = Header(default="analyst", alias="X-Aegis-Role"),
    ) -> QueryResponse:
        if request.reveal_pii and x_aegis_role.lower() != "compliance_admin":
            raise HTTPException(
                status_code=403,
                detail="RBAC Denied: Compliance Admin role (X-Aegis-Role: compliance_admin) required to rehydrate PII.",
            )
        return engine.query(request)

    @app.post("/v1/proxy/chat/completions")
    def proxy_chat_completions(
        request: ProxyChatRequest,
        x_aegis_role: str = Header(default="analyst", alias="X-Aegis-Role"),
    ) -> dict[str, object]:
        """Drop-in OpenAI-compatible proxy endpoint protected by AegisTrace."""
        if request.reveal_pii and x_aegis_role.lower() != "compliance_admin":
            raise HTTPException(
                status_code=403,
                detail="RBAC Denied: Compliance Admin role required to rehydrate PII.",
            )
        user_messages = [m.content for m in request.messages if m.role == "user"]
        prompt = user_messages[-1] if user_messages else request.messages[-1].content
        res = engine.query(QueryRequest(query=prompt, top_k=4, reveal_pii=request.reveal_pii))
        return {
            "id": res.request_id,
            "object": "chat.completion",
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.answer},
                    "finish_reason": "content_filter" if res.security.injection_blocked else "stop",
                }
            ],
            "aegistrace": {
                "verified": res.verified,
                "faithfulness_score": res.faithfulness_score,
                "injection_blocked": res.security.injection_blocked,
                "pii_redacted": res.security.query_pii_redacted,
                "audit_entry_hash": res.audit_entry_hash,
            },
        }

    @app.get("/v1/metrics", response_model=MetricsSnapshot)
    def get_metrics() -> MetricsSnapshot:
        return engine.metrics()

    @app.get("/v1/audit/entries", response_model=list[AuditEntry])
    def get_audit_entries() -> list[AuditEntry]:
        return engine.audit_entries()

    @app.get("/v1/audit/verify", response_model=AuditVerifyResponse)
    def verify_audit() -> AuditVerifyResponse:
        return engine.verify_audit_chain()

    return app


app = create_app(seed_demo=True)
