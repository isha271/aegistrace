"""Tamper-evident SHA-256 hash-chained audit ledger."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from aegistrace.models import AuditEntry, AuditVerifyResponse

GENESIS_HASH = "0" * 64


class AuditLedger:
    """Append-only, SHA-256 hash-chained ledger of inference and security events."""

    def __init__(self) -> None:
        self._entries: list[AuditEntry] = []

    @staticmethod
    def sha256_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_entry_hash(payload: dict[str, object]) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def append(
        self,
        request_id: str,
        redacted_query: str,
        evidence_texts: list[str],
        faithfulness_score: float,
        injection_blocked: bool,
        route_tier: str,
        latency_ms: float,
    ) -> AuditEntry:
        """Append a new chained record and return it."""
        index = len(self._entries)
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        query_sha256 = self.sha256_text(redacted_query)
        evidence_hashes = [self.sha256_text(t) for t in evidence_texts]

        body: dict[str, object] = {
            "index": index,
            "timestamp_utc": timestamp_utc,
            "request_id": request_id,
            "query_sha256": query_sha256,
            "evidence_hashes": evidence_hashes,
            "faithfulness_score": faithfulness_score,
            "injection_blocked": injection_blocked,
            "route_tier": route_tier,
            "latency_ms": latency_ms,
            "prev_hash": prev_hash,
        }
        entry_hash = self._compute_entry_hash(body)
        entry = AuditEntry(**body, entry_hash=entry_hash)  # type: ignore[arg-type]
        self._entries.append(entry)
        return entry

    def verify_chain(self) -> AuditVerifyResponse:
        """Recompute every hash in the ledger and report any tampering."""
        expected_prev = GENESIS_HASH
        for i, entry in enumerate(self._entries):
            if entry.prev_hash != expected_prev:
                return AuditVerifyResponse(
                    valid=False,
                    total_entries=len(self._entries),
                    broken_at_index=i,
                    head_hash=self._entries[-1].entry_hash,
                )
            body: dict[str, object] = {
                "index": entry.index,
                "timestamp_utc": entry.timestamp_utc,
                "request_id": entry.request_id,
                "query_sha256": entry.query_sha256,
                "evidence_hashes": entry.evidence_hashes,
                "faithfulness_score": entry.faithfulness_score,
                "injection_blocked": entry.injection_blocked,
                "route_tier": entry.route_tier,
                "latency_ms": entry.latency_ms,
                "prev_hash": entry.prev_hash,
            }
            if self._compute_entry_hash(body) != entry.entry_hash:
                return AuditVerifyResponse(
                    valid=False,
                    total_entries=len(self._entries),
                    broken_at_index=i,
                    head_hash=self._entries[-1].entry_hash,
                )
            expected_prev = entry.entry_hash

        head = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        return AuditVerifyResponse(
            valid=True,
            total_entries=len(self._entries),
            broken_at_index=None,
            head_hash=head,
        )

    @property
    def entries(self) -> list[AuditEntry]:
        return list(self._entries)
