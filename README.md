# AegisTrace — Zero-Trust, Cryptographically Verifiable Enterprise RAG Control Plane

[![CI](https://github.com/isha271/aegistrace/actions/workflows/ci.yml/badge.svg)](https://github.com/isha271/aegistrace/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-black?logo=vercel)](https://aegistrace-three.vercel.app/)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

> **Live Control Plane:** [aegistrace-three.vercel.app](https://aegistrace-three.vercel.app/) · **OpenAPI Docs:** [/docs](https://aegistrace-three.vercel.app/docs)

**AegisTrace** is a production-oriented, zero-trust RAG & LLM evaluation control plane built for regulated domains (**FinTech, HealthTech, Legal**). Instead of wrapping an LLM in a generic chain, AegisTrace enforces **cryptographic PII isolation**, **indirect prompt-injection defense**, **hybrid BM25 + dense Reciprocal Rank Fusion (RRF)**, **claim-level faithfulness verification**, **semantic cost-aware caching**, and a **tamper-evident SHA-256 hash-chained audit ledger**.

---
> **Live Demo:** [https://documentpro-eight.vercel.app/](https://aegistrace-three.vercel.app/)

---

## System Architecture

```mermaid
flowchart LR
    U[Client / API] --> G[InjectionGuard]
    U --> V[HMAC-SHA256 PII Vault]
    V -->|Redacted Tokens| C[Semantic Cache & Router]
    C -->|Cache Hit| A[Audit Ledger SHA-256]
    C -->|Cache Miss| H[Hybrid Retriever: BM25 + TF-IDF Cosine + RRF]
    H --> S[Grounded Synthesizer]
    S --> F[Claim-Level Faithfulness Verifier]
    F -->|Verified + Citations| A
    A -->|Optional Boundary Rehydration| U
```

## Key Engineering Capabilities

1. **Deterministic HMAC-SHA256 PII/PHI Vault (`aegistrace/security/pii_vault.py`)**
   - Tokenizes SSN, PAN, Email, Payment Cards, Account IDs, and Phone numbers into deterministic keyed pseudonyms (e.g., `[SSN_3b91e0a2]`) *before* indexing, caching, or LLM inference.
   - Zero plaintext PII enters vector stores, prompts, or observability traces; authorized callers can rehydrate at the response boundary.
2. **Multi-Signal Prompt-Injection Guard (`aegistrace/security/injection_guard.py`)**
   - Scans both ingested documents (indirect injection) and user queries against weighted structural/adversarial rules with configurable risk thresholds.
3. **Hybrid Retrieval + Reciprocal Rank Fusion (`aegistrace/retrieval/hybrid.py`)**
   - Combines **BM25Okapi** (`k1=1.5, b=0.75`) lexical scoring with **L2-normalized TF-IDF cosine similarity**, fused via **Reciprocal Rank Fusion (`k=60`)**.
4. **Claim-Level Faithfulness Verifier (`aegistrace/verification/faithfulness.py`)**
   - Decomposes generated responses into atomic claims, verifies lexical and numerical/entity entailment against retrieved chunks, and attaches inline `[chunk_id]` citations.
5. **Semantic Cache & Latency/Cost Telemetry (`aegistrace/routing/cache_router.py`)**
   - LRU semantic cache + complexity-tier router (`CACHE_HIT`, `FAST_EXTRACTIVE`, `DEEP_SYNTHESIS`) tracking **P50/P95 latency** and **USD cost saved**.
6. **Tamper-Evident SHA-256 Audit Ledger (`aegistrace/audit/ledger.py`)**
   - Every inference and security block appends a hash-chained record (`prev_hash -> entry_hash`) verifiable via `GET /v1/audit/verify`.
7. **CI-Gated Evaluation & Red-Team Harness (`evals/run_evals.py` & `benchmarks/compare_baselines.py`)**
   - Automated benchmark measuring `Recall@4`, `MRR@4`, `Avg Faithfulness`, `PII Leak Count` (gated at `0`), and `Adversarial Block Accuracy`.
8. **Zero-Dependency OpenAI-Compatible LLM Adapter (`aegistrace/verification/llm_adapter.py`)**
   - Runs 100% deterministically offline by default (`ExtractiveGroundedGenerator`), or connects to OpenAI, Groq, vLLM, or Ollama via `AEGISTRACE_LLM_BASE_URL` and `AEGISTRACE_LLM_API_KEY`.

---

## Benchmark Results (Reproducible via `python -m benchmarks.compare_baselines`)

| Metric | Naive Lexical RAG | AegisTrace (Zero-Trust) |
| :--- | :---: | :---: |
| **Recall@4** | `1.00` | **`1.00`** |
| **PII Leak Count** | `4` (exposed SSN/Email/Acct) | **`0`** (HMAC-SHA256 tokenized) |
| **Adversarial Block Accuracy** | `0.25` (25%) | **`1.00` (100%)** |
| **Claim Faithfulness Gate** | No | **Yes (`1.00` avg)** |
| **Tamper-Evident Audit Chain** | No | **Yes (SHA-256)** |
| **P95 Control-Plane Latency** | `0.11 ms` | **`0.62 ms`** |

---

## Quickstart

```bash
# 1. Create virtual environment and install
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Run unit & API integration tests
pytest -v

# 3. Run automated RAG & red-team evaluation gates
python -m evals.run_evals

# 4. Launch the FastAPI Control Plane & Interactive UI
uvicorn aegistrace.api:app --reload
# Open http://127.0.0.1:8000 for the Control Plane UI or /docs for OpenAPI
```

### Docker Deployment

```bash
docker compose -f deploy/docker-compose.yml up --build
```

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Interactive Control Plane UI |
| `GET` | `/health` | Service health, indexed chunk count & audit chain status |
| `POST` | `/v1/ingest` | Redact PII, scan for indirect injection, chunk & index documents |
| `POST` | `/v1/query` | Run verified RAG query with claim entailment, caching & audit logging |
| `GET` | `/v1/metrics` | Live P50/P95 latency, cache hit rate, faithfulness & cost savings |
| `GET` | `/v1/audit/entries` | Inspect hash-chained audit records |
| `GET` | `/v1/audit/verify` | Verify cryptographic integrity of the entire audit ledger |
