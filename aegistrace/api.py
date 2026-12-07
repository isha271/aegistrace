"""FastAPI control-plane service for AegisTrace."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from aegistrace.engine import AegisEngine, default_demo_documents
from aegistrace.models import (
    AuditEntry,
    AuditVerifyResponse,
    DocumentInput,
    IngestResponse,
    MetricsSnapshot,
    QueryRequest,
    QueryResponse,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(seed_demo: bool = True) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="AegisTrace Control Plane",
        version="1.0.0",
        description="Zero-Trust, Cryptographically Verifiable & Explainable Enterprise RAG Engine",
    )
    engine = AegisEngine()
    if seed_demo:
        engine.ingest(default_demo_documents())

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
        }

    @app.post("/v1/ingest", response_model=IngestResponse)
    def ingest_documents(documents: list[DocumentInput]) -> IngestResponse:
        return engine.ingest(documents)

    @app.post("/v1/query", response_model=QueryResponse)
    def query_rag(request: QueryRequest) -> QueryResponse:
        return engine.query(request)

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
