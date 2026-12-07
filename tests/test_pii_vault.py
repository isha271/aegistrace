"""Tests for deterministic HMAC-SHA256 PII tokenization and boundary rehydration."""

from aegistrace.security.pii_vault import PIIVault

SECRET = "4f9c2e8a1b7d3f605a9e2c4b8d1f7a3e6c0b9d2a5f8e1c4b7d0a3f6e9c2b5d8a"


def test_deterministic_redaction_and_rehydration() -> None:
    vault = PIIVault(SECRET)
    raw = "Contact jane.doe@corp.io or SSN 123-45-6789 regarding ACCT-99887766."
    redacted_1, count_1 = vault.redact(raw)
    redacted_2, count_2 = vault.redact("Email jane.doe@corp.io again.")

    assert count_1 == 3
    assert count_2 == 1
    assert "jane.doe@corp.io" not in redacted_1
    assert "123-45-6789" not in redacted_1
    assert "ACCT-99887766" not in redacted_1
    # Deterministic token reuse across calls
    email_token = redacted_1.split("Contact ")[1].split(" or")[0]
    assert email_token in redacted_2
    assert vault.rehydrate(redacted_1) == raw
