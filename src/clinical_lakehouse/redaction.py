"""PHI redaction guardrail.

Runs before any note reaches silver. A note whose redaction leaves a known
PHI pattern behind is quarantined instead of written — the eval harness
asserts a zero leakage rate over the gold layer.
"""

from __future__ import annotations

import re

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")),
    ("phone", re.compile(r"\b\d{3}[-.]\d{3}[-.]\d{4}\b")),
    ("mrn", re.compile(r"\bMRN\s*[A-Z]{0,3}-?\d{5,}\b", re.IGNORECASE)),
    ("ssn_like", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("contact_name", re.compile(r"Contact:\s*[A-Z][a-z]+\s+[A-Z][a-z]+")),
]

REPLACEMENT = "[REDACTED]"


def redact(text: str) -> tuple[str, list[str]]:
    """Return (redacted_text, list_of_pattern_names_matched)."""
    matched: list[str] = []
    out = text
    for name, pattern in _PATTERNS:
        if pattern.search(out):
            matched.append(name)
            out = pattern.sub(REPLACEMENT, out)
    return out, matched


def contains_phi(text: str) -> bool:
    return any(pattern.search(text) for _, pattern in _PATTERNS)
