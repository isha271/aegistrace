"""Tamper-evident SHA-256 hash-chained audit ledger with shared store persistence."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone

from aegistrace.models import AuditEntry, AuditVerifyResponse
from aegistrace.storage import MemoryStateStore, StateStore

GENESIS_HASH = "0" * 64
AUDIT_STORE_KEY = "audit_entries"


class AuditLedger:
    """Append-only, SHA-256 hash-chained ledger of inference and security events."""

    def __init__(self, store: StateStore | None = None) -> None:
        self._store: StateStore = store or MemoryStateStore()
        self._entries: list[AuditEntry] = self._load_entries()

    def _load_entries(self) -> list[AuditEntry]:
        raw = self._store.get_json(AUDIT_STORE_KEY, [])
        if not isinstance(raw, list):
            return []
        return [AuditEntry(**item) for item in raw]

    def _save_entries(self) -> None:
        self._store.set_json(AUDIT_STORE_KEY, [e.model_dump() for e in self._entries])

    def sync(self) -> None:
        """Refresh entries from the shared store (prevents serverless split-brain)."""
        if self._store.mode != "in_memory":
            self._entries = self._load_entries()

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
        """Append a new chained record and persist it."""
        self.sync()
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
        self._save_entries()
        return entry

    def verify_chain(self) -> AuditVerifyResponse:
        """Recompute every hash in the ledger and report any tampering."""
        self.sync()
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
        self.sync()
        return list(self._entries)
