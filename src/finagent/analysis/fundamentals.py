"""Ratios and accounting-quality scores computed from annual statements. No LLM touches a number."""

import math

import pandas as pd


def _div(a: float, b: float) -> float:
    return a / b if b and not math.isnan(b) and not math.isnan(a) else math.nan


def ratio_table(table: pd.DataFrame) -> pd.DataFrame:
    """Ratios by fiscal year, as fractions (0.25 means 25%) or multiples."""
    out = {}
    columns = list(table.columns)
    for i, end in enumerate(columns):
        c = table[end]
        prev = table[columns[i - 1]] if i else pd.Series(math.nan, index=table.index)
        debt = c["long_term_debt"] + (0 if math.isnan(c["current_debt"]) else c["current_debt"])
        fcf = c["operating_cash_flow"] - c["capex"]
        average = lambda m, c=c, prev=prev: (  # noqa: E731
            c[m] if math.isnan(prev[m]) else (c[m] + prev[m]) / 2
        )
        out[end] = {
            "revenue_growth": _div(c["revenue"], prev["revenue"]) - 1,
            "gross_margin": _div(c["gross_profit"], c["revenue"]),
            "operating_margin": _div(c["operating_income"], c["revenue"]),
            "net_margin": _div(c["net_income"], c["revenue"]),
            "return_on_equity": _div(c["net_income"], average("equity")) if c["equity"] > 0 else math.nan,
            "return_on_assets": _div(c["net_income"], average("assets")),
            "current_ratio": _div(c["current_assets"], c["current_liabilities"]),
            "debt_to_equity": _div(debt, c["equity"]) if c["equity"] > 0 else math.nan,
            "interest_cover": _div(c["operating_income"], c["interest_expense"]),
            "free_cash_flow": fcf,
            "fcf_margin": _div(fcf, c["revenue"]),
            "cash_conversion": _div(c["operating_cash_flow"], c["net_income"]) if c["net_income"] > 0 else math.nan,
        }
    return pd.DataFrame(out)


def cagr(row: pd.Series, years: int) -> float:
    values = row.dropna()
    if len(values) < years + 1 or values.iloc[-years - 1] <= 0 or values.iloc[-1] <= 0:
        return math.nan
    return (values.iloc[-1] / values.iloc[-years - 1]) ** (1 / years) - 1


def piotroski(table: pd.DataFrame) -> dict | None:
    """Piotroski F-score: nine yes/no tests of profitability, funding and efficiency.

    Tests that lack data are left out and reported, instead of being counted as failures.
    """
    if table.shape[1] < 2:
        return None
    now, prev = table.iloc[:, -1], table.iloc[:, -2]
    roa, roa_prev = _div(now["net_income"], now["assets"]), _div(prev["net_income"], prev["assets"])
    pairs = {
        "Positive net income": (now["net_income"], 0),
        "Positive operating cash flow": (now["operating_cash_flow"], 0),
        "Return on assets rose": (roa, roa_prev),
        "Cash flow exceeds net income": (now["operating_cash_flow"], now["net_income"]),
        "Long-term leverage fell": (
            _div(prev["long_term_debt"], prev["assets"]),
            _div(now["long_term_debt"], now["assets"]),
        ),
        "Current ratio rose": (
            _div(now["current_assets"], now["current_liabilities"]),
            _div(prev["current_assets"], prev["current_liabilities"]),
        ),
        # Buybacks and flat share counts pass; new issuance fails.
        "No share dilution": (prev["diluted_shares"] * 1.0001, now["diluted_shares"]),
        "Gross margin rose": (
            _div(now["gross_profit"], now["revenue"]),
            _div(prev["gross_profit"], prev["revenue"]),
        ),
        "Asset turnover rose": (
            _div(now["revenue"], now["assets"]),
            _div(prev["revenue"], prev["assets"]),
        ),
    }
    tests = {k: bool(a > b) for k, (a, b) in pairs.items() if not (math.isnan(a) or math.isnan(b))}
    return {"score": sum(tests.values()), "out_of": len(tests), "tests": tests}


def altman_z2(table: pd.DataFrame) -> dict | None:
    """Altman Z''-score, the version that also suits non-manufacturers. Not meaningful for banks."""
    c = table.iloc[:, -1]
    needed = [
        "current_assets",
        "current_liabilities",
        "retained_earnings",
        "operating_income",
        "equity",
        "liabilities",
        "assets",
    ]
    if c[needed].isna().any() or c["assets"] <= 0 or c["liabilities"] <= 0:
        return None
    z = (
        6.56 * (c["current_assets"] - c["current_liabilities"]) / c["assets"]
        + 3.26 * c["retained_earnings"] / c["assets"]
        + 6.72 * c["operating_income"] / c["assets"]
        + 1.05 * c["equity"] / c["liabilities"]
    )
    zone = "safe" if z > 2.6 else "distress" if z < 1.1 else "grey"
    return {"score": round(float(z), 2), "zone": zone}
