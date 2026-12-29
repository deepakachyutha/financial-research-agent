"""Long-only portfolio construction, and a walk-forward backtest that never looks ahead."""

import math
from typing import Literal

import numpy as np
import pandas as pd
import quantstats as qs
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from .risk import TRADING_DAYS

Method = Literal["equal_weight", "min_variance", "risk_parity", "max_sharpe"]
RISK_AVERSION = {"conservative": 8.0, "balanced": 4.0, "growth": 2.0}
MARKET_RISK_AVERSION = 2.5  # usual assumption when backing out equilibrium returns
TAU = 0.05


def covariance(returns: pd.DataFrame) -> np.ndarray:
    """Annualised covariance with Ledoit-Wolf shrinkage, which tames noise from short samples."""
    return LedoitWolf().fit(returns.to_numpy()).covariance_ * TRADING_DAYS


def _solve(objective, n: int, max_weight: float) -> np.ndarray:
    if max_weight * n < 1 - 1e-9:
        raise ValueError(f"A {max_weight:.0%} cap on {n} assets cannot add up to 100%")
    result = minimize(
        objective,
        np.full(n, 1 / n),
        method="SLSQP",
        bounds=[(0, max_weight)] * n,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"maxiter": 500, "ftol": 1e-12},
    )
    if not result.success:
        raise RuntimeError(f"The optimiser failed: {result.message}")
    weights = np.clip(result.x, 0, None)
    return weights / weights.sum()


def optimise(method: Method, cov: np.ndarray, mean: np.ndarray, max_weight: float, risk_free: float) -> np.ndarray:
    n = len(cov)
    if method == "equal_weight":
        return np.full(n, 1 / n)
    if method == "min_variance":
        scale = np.trace(cov) / n
        return _solve(lambda w: w @ cov @ w / scale, n, max_weight)
    if method == "risk_parity":

        def spread(w: np.ndarray) -> float:
            variance = w @ cov @ w
            return float((((w * (cov @ w)) / variance - 1 / n) ** 2).sum())

        return _solve(spread, n, max_weight)
    if method == "max_sharpe":
        return _solve(lambda w: -(w @ mean - risk_free) / math.sqrt(w @ cov @ w), n, max_weight)
    raise ValueError(f"Unknown method {method}")


def black_litterman(
    cov: np.ndarray, market_weights: np.ndarray, scores: np.ndarray, confidence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Blend market-implied excess returns with the research scores.

    A score of +1 is read as "a quarter of one year's volatility above equilibrium". Confidence (0 to 1)
    is the data coverage behind the score: less coverage pulls the result back to the market view.
    """
    prior = MARKET_RISK_AVERSION * cov @ market_weights
    views = prior + 0.25 * scores * np.sqrt(np.diag(cov))
    uncertainty = np.diag(TAU * np.diag(cov) * (1 / np.clip(confidence, 0.05, 1.0)))
    prior_precision = np.linalg.inv(TAU * cov)
    view_precision = np.linalg.inv(uncertainty)
    posterior = np.linalg.solve(prior_precision + view_precision, prior_precision @ prior + view_precision @ views)
    return prior, posterior


def allocate(
    returns: pd.DataFrame,
    market_caps: np.ndarray,
    scores: np.ndarray,
    confidence: np.ndarray,
    profile: str,
    max_weight: float,
) -> dict:
    """Model portfolio from research scores through Black-Litterman and mean-variance utility."""
    cov = covariance(returns)
    prior, posterior = black_litterman(cov, market_caps / market_caps.sum(), scores, confidence)
    aversion = RISK_AVERSION[profile]
    weights = _solve(lambda w: -(w @ posterior - aversion / 2 * w @ cov @ w), len(cov), max_weight)
    variance = weights @ cov @ weights
    names = list(returns.columns)
    return {
        "weights": dict(zip(names, weights.round(4).tolist(), strict=True)),
        "risk_contribution": dict(zip(names, (weights * (cov @ weights) / variance).round(4).tolist(), strict=True)),
        "equilibrium_return": dict(zip(names, prior.round(4).tolist(), strict=True)),
        "blended_return": dict(zip(names, posterior.round(4).tolist(), strict=True)),
        "expected_excess_return": float(weights @ posterior),
        "volatility": float(math.sqrt(variance)),
    }


def performance(returns: pd.Series, risk_free: float) -> dict:
    return {
        "annual_return": float((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1),
        "volatility": float(qs.stats.volatility(returns)),
        "sharpe": float(qs.stats.sharpe(returns, rf=risk_free)),
        "sortino": float(qs.stats.sortino(returns, rf=risk_free)),
        "max_drawdown": float(qs.stats.max_drawdown(returns)),
    }


def walk_forward(
    prices: pd.DataFrame,
    method: Method,
    max_weight: float = 0.4,
    lookback: int = TRADING_DAYS,
    cost_bps: float = 10,
    risk_free: float = 0.0,
) -> tuple[pd.Series, float]:
    """Net daily returns and average yearly turnover, rebalancing at each month end.

    Weights set at a month's last close use only prices up to that close and earn returns from the next day.
    """
    returns = prices.dropna().pct_change().dropna()
    month = returns.index.to_period("M")
    last_days = [i for i in range(len(returns) - 1) if month[i] != month[i + 1] and i + 1 >= lookback]
    if not last_days:
        raise ValueError("Not enough price history for a walk-forward test")
    out: list[pd.Series] = []
    held = np.zeros(returns.shape[1])
    traded = 0.0
    for n, day in enumerate(last_days):
        window = returns.iloc[day + 1 - lookback : day + 1]
        # Sample means are mostly noise, so they are shrunk halfway to their average.
        mean = window.mean().to_numpy() * TRADING_DAYS
        target = optimise(method, covariance(window), 0.5 * mean + 0.5 * mean.mean(), max_weight, risk_free)
        turnover = float(np.abs(target - held).sum())
        traded += turnover if n else 0.0  # the first purchase is not turnover, though it still costs
        stop = last_days[n + 1] + 1 if n + 1 < len(last_days) else len(returns)
        block = returns.iloc[day + 1 : stop]
        growth = (1 + block).cumprod().to_numpy() * target  # weights drift between rebalances
        value = growth.sum(axis=1)
        daily = pd.Series(value / np.concatenate([[1.0], value[:-1]]) - 1, index=block.index)
        daily.iloc[0] = (1 + daily.iloc[0]) * (1 - turnover * cost_bps / 10_000) - 1
        out.append(daily)
        held = growth[-1] / value[-1]
    result = pd.concat(out)
    return result, traded / (len(result) / TRADING_DAYS)


def compare(prices: pd.DataFrame, benchmark: pd.Series, max_weight: float, risk_free: float) -> dict:
    """Backtest every method over the same dates, next to buying the benchmark."""
    curves: dict[str, pd.Series] = {}
    stats: dict[str, dict] = {}
    for method in ("equal_weight", "min_variance", "risk_parity", "max_sharpe"):
        series, turnover = walk_forward(prices, method, max_weight, risk_free=risk_free)
        curves[method] = series
        stats[method] = performance(series, risk_free) | {"turnover": turnover}
    index = curves["equal_weight"].index
    market = benchmark.pct_change().reindex(index).fillna(0.0)
    curves["benchmark"] = market
    stats["benchmark"] = performance(market, risk_free) | {"turnover": 0.0}
    growth = (1 + pd.DataFrame(curves)).cumprod()
    return {
        "start": index[0].date().isoformat(),
        "end": index[-1].date().isoformat(),
        "stats": stats,
        "dates": [d.date().isoformat() for d in growth.index],
        "growth": {name: growth[name].round(5).tolist() for name in growth},
    }
