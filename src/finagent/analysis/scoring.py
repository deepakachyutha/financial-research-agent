"""A transparent composite score. Each factor is a documented formula, never an LLM opinion."""

import math

import numpy as np

from ..schemas import Factor, Score

WEIGHTS = {"Quality": 0.25, "Growth": 0.2, "Valuation": 0.25, "Balance sheet": 0.15, "Market risk": 0.15}
MIN_COVERAGE = 0.6


def _scale(value: float, bad: float, good: float) -> float:
    """Map `bad` to -1 and `good` to +1 on a straight line, clipped at both ends."""
    return float(np.clip(2 * (value - bad) / (good - bad) - 1, -1, 1))


def _known(value) -> bool:
    return value is not None and not math.isnan(value)


def composite(
    ratios: dict,
    growth_3y: float | None,
    piotroski: dict | None,
    altman: dict | None,
    valuation: dict | None,
    risk: dict | None,
) -> Score:
    parts: dict[str, list[tuple[float, str]]] = {name: [] for name in WEIGHTS}

    # Banks lack several inputs and their operating cash flow means something else, so they fail this gate.
    if piotroski and piotroski["out_of"] >= 7:
        share = piotroski["score"] / piotroski["out_of"]
        parts["Quality"].append((_scale(share, 0.2, 0.9), f"Piotroski {piotroski['score']} of {piotroski['out_of']}"))
    if _known(ratios.get("return_on_equity")):
        roe = ratios["return_on_equity"]
        parts["Quality"].append((_scale(roe, 0.0, 0.25), f"return on equity {roe:.1%}"))
    if _known(growth_3y):
        parts["Growth"].append((_scale(growth_3y, -0.03, 0.17), f"3-year revenue growth {growth_3y:.1%} a year"))
    if _known(ratios.get("revenue_growth")):
        g = ratios["revenue_growth"]
        parts["Growth"].append((_scale(g, -0.05, 0.2), f"latest revenue growth {g:.1%}"))
    if valuation:
        up = valuation["upside"]
        parts["Valuation"].append((_scale(up, -0.8, 0.8), f"DCF value {up:+.0%} versus market"))
    if altman:
        parts["Balance sheet"].append(
            (_scale(altman["score"], 1.1, 5.0), f"Altman Z'' {altman['score']:.1f} ({altman['zone']} zone)")
        )
    if _known(ratios.get("interest_cover")):
        cover = ratios["interest_cover"]
        parts["Balance sheet"].append((_scale(cover, 1.0, 12.0), f"interest covered {cover:.1f} times"))
    if risk:
        parts["Market risk"].append(
            (_scale(-risk["volatility"], -0.5, -0.15), f"volatility {risk['volatility']:.0%} a year")
        )
        parts["Market risk"].append(
            (_scale(risk["max_drawdown"], -0.6, -0.1), f"worst fall {risk['max_drawdown']:.0%}")
        )

    factors = [
        Factor(
            name=name,
            score=round(float(np.mean([s for s, _ in found])), 3),
            weight=WEIGHTS[name],
            rationale=", ".join(text for _, text in found),
        )
        for name, found in parts.items()
        if found
    ]
    coverage = sum(f.weight for f in factors)
    total = sum(f.score * f.weight for f in factors) / coverage if coverage else 0.0
    if coverage < MIN_COVERAGE:
        view = "Insufficient data"
    else:
        view = "Positive" if total > 0.2 else "Negative" if total < -0.2 else "Neutral"
    return Score(composite=round(total, 3), view=view, coverage=round(coverage, 2), factors=factors)
