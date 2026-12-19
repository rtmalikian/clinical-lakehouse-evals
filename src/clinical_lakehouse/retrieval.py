"""Lightweight TF-IDF retrieval for citation grounding.

Extraction must cite a verbatim span of the source note for every entity.
This module retrieves the most relevant sentences for a query entity and
verifies that a claimed citation really occurs in the source — the
grounding check the eval harness scores.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


class TfidfIndex:
    """In-memory TF-IDF index over note sentences (one document per note)."""

    def __init__(self, documents: dict[str, str]) -> None:
        self._docs = documents
        self._sentences: dict[str, list[str]] = {
            doc_id: split_sentences(text) for doc_id, text in documents.items()
        }
        df: Counter[str] = Counter()
        for text in documents.values():
            for tok in set(_tokens(text)):
                df[tok] += 1
        n = max(len(documents), 1)
        self._idf = {tok: math.log((n + 1) / (count + 1)) + 1.0 for tok, count in df.items()}

    def _vector(self, text: str) -> dict[str, float]:
        counts = Counter(_tokens(text))
        return {tok: c * self._idf.get(tok, 1.0) for tok, c in counts.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(a[t] * b[t] for t in a.keys() & b.keys())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

    def best_sentence(self, doc_id: str, query: str) -> tuple[str, float]:
        """Most relevant sentence of a note for a query entity."""
        sentences = self._sentences.get(doc_id, [])
        if not sentences:
            return "", 0.0
        qv = self._vector(query)
        scored = [(s, self._cosine(qv, self._vector(s))) for s in sentences]
        return max(scored, key=lambda pair: pair[1])


def citation_supported(citation: str, source_text: str) -> bool:
    """A citation is grounded only if it occurs verbatim in the source."""
    return bool(citation) and citation.strip().lower() in source_text.lower()
