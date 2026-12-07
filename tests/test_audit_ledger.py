"""Tests for tamper-evident SHA-256 hash-chained audit ledger."""

from aegistrace.audit.ledger import AuditLedger


def test_audit_chain_valid_and_detects_tampering() -> None:
    ledger = AuditLedger()
    ledger.append("req_1", "query one", ["chunk 1"], 0.92, False, "FAST_EXTRACTIVE", 1.2)
    ledger.append("req_2", "query two", ["chunk 2"], 0.88, False, "CACHE_HIT", 0.3)

    valid_res = ledger.verify_chain()
    assert valid_res.valid is True
    assert valid_res.total_entries == 2
    assert valid_res.broken_at_index is None

    # Simulate tampering with entry 0's faithfulness score
    ledger._entries[0] = ledger._entries[0].model_copy(update={"faithfulness_score": 0.11})
    tampered_res = ledger.verify_chain()
    assert tampered_res.valid is False
    assert tampered_res.broken_at_index == 0
