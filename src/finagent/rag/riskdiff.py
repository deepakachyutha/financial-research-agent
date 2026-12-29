"""Compare a company's risk factors with last year's to surface what management newly discloses.

Filers copy most risk text forward, so the wording that changes carries information: Cohen, Malloy and
Nguyen, "Lazy Prices", Journal of Finance (2020).
"""

import re
from datetime import date

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..schemas import RiskFactorChange, RiskFactorDiff

MIN_WORDS = 25
CHANGED_BELOW = 0.35


def _paragraphs(lines: list[str]) -> list[str]:
    return [ln for ln in lines if len(ln.split()) >= MIN_WORDS]


def _shorten(text: str, words: int = 70) -> str:
    text = text.lstrip("•·▪◦ ")
    parts = text.split()
    return text if len(parts) <= words else " ".join(parts[:words]) + " …"


def compare_risk_factors(
    current: list[str], previous: list[str], current_period: date, previous_period: date, limit: int = 5
) -> RiskFactorDiff | None:
    new, old = _paragraphs(current), _paragraphs(previous)
    if not new or not old:
        return None
    # Numbers and years change every year without changing the risk, so they are ignored.
    clean = [re.sub(r"\d+", " ", p) for p in new + old]
    matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True).fit_transform(clean)
    similarity = cosine_similarity(matrix[: len(new)], matrix[len(new) :])

    def changes(kind: str, texts: list[str], best: np.ndarray) -> list[RiskFactorChange]:
        order = [i for i in np.argsort(best) if best[i] < CHANGED_BELOW][:limit]
        return [
            RiskFactorChange(kind=kind, text=_shorten(texts[i]), similarity=round(float(best[i]), 3)) for i in order
        ]

    lengths = np.array([len(p.split()) for p in new], dtype=float)
    return RiskFactorDiff(
        current_period=current_period,
        previous_period=previous_period,
        overall_similarity=round(float(np.average(similarity.max(axis=1), weights=lengths)), 3),
        added=changes("added", new, similarity.max(axis=1)),
        removed=changes("removed", old, similarity.max(axis=0)),
    )
