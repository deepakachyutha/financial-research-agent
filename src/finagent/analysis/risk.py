"""Market risk statistics from daily adjusted prices."""

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def max_drawdown(prices: pd.Series) -> float:
    return float((prices / prices.cummax() - 1).min())


def risk_metrics(prices: pd.Series, benchmark: pd.Series, risk_free: float) -> dict:
    """Uses up to three years of history for risk, and the last year for momentum."""
    frame = pd.concat([prices, benchmark], axis=1, keys=["p", "b"]).dropna().iloc[-3 * TRADING_DAYS :]
    if len(frame) < 60:
        raise ValueError("Fewer than 60 days of price history")
    returns = frame.pct_change().dropna()
    r, b = returns["p"], returns["b"]
    var95 = float(np.quantile(r, 0.05))
    vol = float(r.std() * math.sqrt(TRADING_DAYS))
    annual = float((frame["p"].iloc[-1] / frame["p"].iloc[0]) ** (TRADING_DAYS / len(r)) - 1)
    has_year = len(frame) > TRADING_DAYS
    return {
        "price": float(frame["p"].iloc[-1]),
        "as_of": frame.index[-1].date().isoformat(),
        "days": len(r),
        "annual_return": annual,
        "volatility": vol,
        "sharpe": float((r.mean() * TRADING_DAYS - risk_free) / vol),
        "beta": float(r.cov(b) / b.var()),
        "correlation": float(r.corr(b)),
        "max_drawdown": max_drawdown(frame["p"]),
        "var_95": -var95,
        "cvar_95": -float(r[r <= var95].mean()),
        "return_1y": float(frame["p"].iloc[-1] / frame["p"].iloc[-TRADING_DAYS - 1] - 1) if has_year else None,
        # The latest month is skipped because very short-term returns tend to reverse.
        "momentum_12_1": float(frame["p"].iloc[-22] / frame["p"].iloc[-TRADING_DAYS - 1] - 1) if has_year else None,
    }
