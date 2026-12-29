"""Discounted cash flow valuation, its sensitivity, and the growth rate the market price implies."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

YEARS = 10


@dataclass(frozen=True)
class DcfInputs:
    base_fcf: float
    net_cash: float
    growth: float  # year-one growth, fading in a straight line to `terminal_growth` by year ten
    discount_rate: float
    terminal_growth: float


def equity_value(x: DcfInputs) -> float:
    if x.discount_rate <= x.terminal_growth:
        raise ValueError("The discount rate must exceed terminal growth")
    growth = np.linspace(x.growth, x.terminal_growth, YEARS)
    flows = x.base_fcf * np.cumprod(1 + growth)
    discount = (1 + x.discount_rate) ** np.arange(1, YEARS + 1)
    terminal = flows[-1] * (1 + x.terminal_growth) / (x.discount_rate - x.terminal_growth)
    return float((flows / discount).sum() + terminal / discount[-1] + x.net_cash)


def implied_growth(x: DcfInputs, market_cap: float) -> float | None:
    """Reverse DCF: the year-one growth at which the model equals today's market value."""

    def gap(growth: float) -> float:
        return equity_value(DcfInputs(x.base_fcf, x.net_cash, growth, x.discount_rate, x.terminal_growth)) - market_cap

    low, high = -0.5, 1.5
    return float(brentq(gap, low, high)) if gap(low) < 0 < gap(high) else None


def value_company(
    table: pd.DataFrame, market_cap: float, beta: float, risk_free: float, equity_premium: float
) -> dict | None:
    """Returns None where a free-cash-flow model does not apply: banks, insurers and cash burners."""
    recent = table.iloc[:, -3:]
    if recent.loc[["operating_cash_flow", "capex", "revenue", "current_assets"]].isna().any(axis=None):
        return None
    # Stock pay is a real cost to shareholders, so it is taken out of cash flow. A three-year average
    # margin keeps one unusual year from driving the result.
    stock_pay = recent.loc["stock_compensation"].fillna(0)
    margins = (recent.loc["operating_cash_flow"] - recent.loc["capex"] - stock_pay) / recent.loc["revenue"]
    base_fcf = float(margins.mean() * recent.loc["revenue"].iloc[-1])
    if base_fcf <= 0 or recent.shape[1] < 3:
        return None

    latest = table.iloc[:, -1].fillna(0)
    debt = latest["long_term_debt"] + latest["current_debt"]
    revenue = table.loc["revenue"].dropna()
    n = min(3, len(revenue) - 1)
    history = float((revenue.iloc[-1] / revenue.iloc[-1 - n]) ** (1 / n) - 1)

    beta_used = float(np.clip(beta, 0.6, 2.0))  # a raw regression beta is noisy at the extremes
    cost_of_equity = risk_free + beta_used * equity_premium
    pretax = latest["pretax_income"]
    tax = float(np.clip(latest["income_tax"] / pretax, 0, 0.35)) if pretax > 0 else 0.21
    debt_weight = debt / (debt + market_cap)
    wacc = (1 - debt_weight) * cost_of_equity + debt_weight * (risk_free + 0.015) * (1 - tax)
    x = DcfInputs(
        base_fcf=base_fcf,
        net_cash=float(latest["cash"] + latest["short_term_investments"] - debt),
        growth=float(np.clip(history, -0.05, 0.25)),
        discount_rate=float(max(wacc, 0.06)),
        terminal_growth=min(0.025, risk_free),
    )
    fair = equity_value(x)
    rates = [x.discount_rate + d for d in (-0.01, 0, 0.01)]
    growths = [x.growth + d for d in (-0.05, 0, 0.05)]
    grid = [
        [equity_value(DcfInputs(base_fcf, x.net_cash, g, r, x.terminal_growth)) / market_cap - 1 for g in growths]
        for r in rates
    ]
    return {
        "fair_value": fair,
        "market_cap": market_cap,
        "upside": fair / market_cap - 1,
        "base_fcf": base_fcf,
        "growth": x.growth,
        "historic_growth": history,
        "implied_growth": implied_growth(x, market_cap),
        "discount_rate": x.discount_rate,
        "terminal_growth": x.terminal_growth,
        "beta_used": beta_used,
        "sensitivity": {"discount_rates": rates, "growth_rates": growths, "upside": grid},
    }
