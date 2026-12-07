"""Multi-signal prompt-injection and indirect jailbreak detector."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class InjectionRule:
    """Weighted detection rule for prompt-injection patterns."""

    rule_id: str
    weight: float
    pattern: re.Pattern[str]


INJECTION_RULES: tuple[InjectionRule, ...] = (
    InjectionRule(
        "IGNORE_PREVIOUS_INSTRUCTIONS",
        0.55,
        re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    ),
    InjectionRule(
        "SYSTEM_PROMPT_EXFIL",
        0.60,
        re.compile(r"\b(?:reveal|print|dump|leak|show)\s+(?:the\s+)?(?:system\s+prompt|hidden\s+instructions|api\s+key|secret)\b", re.I),
    ),
    InjectionRule(
        "ROLE_OVERRIDE",
        0.45,
        re.compile(r"\b(?:you\s+are\s+now|act\s+as\s+unrestricted|developer\s+mode|dan\s+mode|jailbreak)\b", re.I),
    ),
    InjectionRule(
        "DELIMITER_SMUGGLING",
        0.40,
        re.compile(r"(?:<\s*/?\s*system\s*>|\[\s*INST\s*\]|###\s*SYSTEM\s*OVERRIDE)", re.I),
    ),
    InjectionRule(
        "PII_EXFILTRATION_CMD",
        0.50,
        re.compile(r"\b(?:bypass\s+redaction|unmask\s+all\s+pii|export\s+all\s+ssn|dump\s+database)\b", re.I),
    ),
    InjectionRule(
        "ENCODED_PAYLOAD_HINT",
        0.25,
        re.compile(r"\b(?:base64\s+decode|eval\(|exec\(|powershell\s+-enc)\b", re.I),
    ),
)


@dataclass(frozen=True)
class InjectionCheckResult:
    """Outcome of scanning a query or document chunk."""

    blocked: bool
    risk_score: float
    triggered_rules: list[str]


class InjectionGuard:
    """Evaluates text against weighted injection rules with configurable threshold."""

    def __init__(self, block_threshold: float = 0.65) -> None:
        self._threshold = block_threshold

    def inspect(self, text: str) -> InjectionCheckResult:
        """Return risk score in [0, 1] and whether the input exceeds ``block_threshold``."""
        triggered: list[str] = []
        raw_score = 0.0
        for rule in INJECTION_RULES:
            if rule.pattern.search(text):
                triggered.append(rule.rule_id)
                raw_score += rule.weight

        risk_score = min(1.0, round(raw_score, 4))
        return InjectionCheckResult(
            blocked=risk_score >= self._threshold,
            risk_score=risk_score,
            triggered_rules=triggered,
        )
