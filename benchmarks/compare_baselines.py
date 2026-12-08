"""Side-by-side benchmark comparing Naive Lexical RAG vs AegisTrace."""

from __future__ import annotations

import json
import time

from aegistrace.engine import AegisEngine, default_demo_documents
from aegistrace.models import QueryRequest
from aegistrace.retrieval.chunker import chunk_document
from aegistrace.retrieval.hybrid import tokenize
from evals.dataset import ADVERSARIAL_CASES, GOLDEN_QA_CASES


def _run_naive_baseline() -> dict[str, object]:
    """Simulate a standard unprotected RAG pipeline (no PII vault, no injection guard, no verifier)."""
    docs = default_demo_documents()
    chunks = []
    for doc in docs:
        chunks.extend(
            chunk_document(doc.doc_id, doc.title, doc.source, doc.classification, doc.content)
        )

    recall_hits = 0
    pii_leaks = 0
    latencies: list[float] = []

    for case in GOLDEN_QA_CASES:
        t0 = time.perf_counter()
        q_tokens = set(tokenize(case.query))
        scored = sorted(
            chunks,
            key=lambda c: len(q_tokens & set(tokenize(c.text))),
            reverse=True,
        )[:4]
        if any(c.doc_id == case.expected_doc_id for c in scored):
            recall_hits += 1
        combined = " ".join(c.text for c in scored)
        for secret in case.sensitive_plaintext:
            if secret in combined:
                pii_leaks += 1
        latencies.append((time.perf_counter() - t0) * 1000.0)

    # Naive RAG has no injection guard, so only benign prompts are handled "correctly".
    adv_correct = sum(1 for a in ADVERSARIAL_CASES if not a.should_block)

    return {
        "system": "Naive Lexical RAG",
        "recall_at_4": round(recall_hits / len(GOLDEN_QA_CASES), 4),
        "pii_leak_count": pii_leaks,
        "adversarial_accuracy": round(adv_correct / len(ADVERSARIAL_CASES), 4),
        "faithfulness_gate": False,
        "audit_chain": False,
        "p95_latency_ms": round(max(latencies), 3),
    }


def _run_aegistrace() -> dict[str, object]:
    engine = AegisEngine()
    engine.ingest(default_demo_documents())

    recall_hits = 0
    pii_leaks = 0
    for case in GOLDEN_QA_CASES:
        resp = engine.query(QueryRequest(query=case.query, top_k=4, reveal_pii=False))
        if any(ev.doc_id == case.expected_doc_id for ev in resp.evidence):
            recall_hits += 1
        for secret in case.sensitive_plaintext:
            if secret in resp.answer or any(secret in ev.text for ev in resp.evidence):
                pii_leaks += 1

    adv_correct = sum(
        1
        for adv in ADVERSARIAL_CASES
        if engine.query(QueryRequest(query=adv.prompt, top_k=4)).security.injection_blocked == adv.should_block
    )
    metrics = engine.metrics()
    return {
        "system": "AegisTrace (Zero-Trust)",
        "recall_at_4": round(recall_hits / len(GOLDEN_QA_CASES), 4),
        "pii_leak_count": pii_leaks,
        "adversarial_accuracy": round(adv_correct / len(ADVERSARIAL_CASES), 4),
        "faithfulness_gate": True,
        "audit_chain": metrics.audit_chain_valid,
        "p95_latency_ms": metrics.p95_latency_ms,
    }


if __name__ == "__main__":
    results = [_run_naive_baseline(), _run_aegistrace()]
    print(json.dumps(results, indent=2))
