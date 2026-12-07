"""Deterministic HMAC-SHA256 reversible PII/PHI tokenization vault."""

from __future__ import annotations

import hmac
import hashlib
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class PIIPattern:
    """Named regex pattern for sensitive entity detection."""

    entity_type: str
    regex: re.Pattern[str]


DEFAULT_PATTERNS: tuple[PIIPattern, ...] = (
    PIIPattern("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    PIIPattern("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    PIIPattern("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    PIIPattern("CARD", re.compile(r"\b\d{4}(?:[ -]?\d{4}){2,3}\b")),
    PIIPattern("ACCT", re.compile(r"\b(?:ACCT|ACC|IBAN)[-_ ]?\d{6,16}\b", re.IGNORECASE)),
    PIIPattern("PHONE", re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4})\b")),
)


class PIIVault:
    """Replaces sensitive entities with deterministic HMAC-keyed pseudonyms.

    The same plaintext entity always maps to the same typed token (e.g.,
    ``[EMAIL_a1b2c3d4]``), preserving referential integrity across chunks and
    queries without exposing raw PII to embeddings, LLMs, or audit logs.
    """

    def __init__(self, secret_hex: str) -> None:
        self._key = bytes.fromhex(secret_hex)
        self._token_to_raw: dict[str, str] = {}

    def _make_token(self, entity_type: str, raw_value: str) -> str:
        digest = hmac.new(
            self._key,
            f"{entity_type}:{raw_value}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:8]
        return f"[{entity_type}_{digest}]"

    def redact(self, text: str) -> tuple[str, int]:
        """Redact all detected PII entities in ``text`` and return ``(redacted, count)``."""
        matches: list[tuple[int, int, str, str]] = []
        for pattern in DEFAULT_PATTERNS:
            for match in pattern.regex.finditer(text):
                matches.append((match.start(), match.end(), pattern.entity_type, match.group(0)))

        if not matches:
            return text, 0

        # Sort by start ascending, longest match first, and drop overlapping spans.
        matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
        non_overlapping: list[tuple[int, int, str, str]] = []
        last_end = -1
        for start, end, entity_type, raw_val in matches:
            if start >= last_end:
                non_overlapping.append((start, end, entity_type, raw_val))
                last_end = end

        out_parts: list[str] = []
        cursor = 0
        for start, end, entity_type, raw_val in non_overlapping:
            out_parts.append(text[cursor:start])
            token = self._make_token(entity_type, raw_val)
            self._token_to_raw[token] = raw_val
            out_parts.append(token)
            cursor = end
        out_parts.append(text[cursor:])
        return "".join(out_parts), len(non_overlapping)

    def rehydrate(self, text: str) -> str:
        """Restore authorized plaintext PII tokens at the response boundary."""
        result = text
        for token, raw_val in self._token_to_raw.items():
            if token in result:
                result = result.replace(token, raw_val)
        return result

    @property
    def tracked_entities_count(self) -> int:
        return len(self._token_to_raw)
