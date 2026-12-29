import math

import numpy as np
import pandas as pd
import pytest
import quantstats as qs

from finagent.analysis import fundamentals, portfolio, risk, scoring, valuation
from finagent.analysis.valuation import DcfInputs


def test_ratios_match_hand_calculation(statements):
    r = fundamentals.ratio_table(statements).iloc[:, -1]
    assert r["revenue_growth"] == pytest.approx(0.10)
    assert r["gross_margin"] == pytest.approx(0.50)
    assert r["free_cash_flow"] == 180
    assert r["return_on_equity"] == pytest.approx(180 / 705)
    assert r["interest_cover"] == pytest.approx(24.2)
    assert fundamentals.cagr(statements.loc["revenue"], 3) == pytest.approx((1100 / 800) ** (1 / 3) - 1)


def test_piotroski_and_altman(statements):
    assert fundamentals.piotroski(statements)["score"] == 9
    z = 6.56 * 310 / 1300 + 3.26 * 550 / 1300 + 6.72 * 242 / 1300 + 1.05 * 750 / 550
    assert fundamentals.altman_z2(statements)["score"] == pytest.approx(z, abs=0.005)


def test_missing_data_is_reported_not_failed(statements):
    statements.loc[["current_assets", "current_liabilities", "gross_profit"]] = math.nan
    assert fundamentals.piotroski(statements)["out_of"] == 7
    assert fundamentals.altman_z2(statements) is None


def test_negative_equity_gives_no_return_on_equity(statements):
    statements.loc["equity"] = -5.0
    assert math.isnan(fundamentals.ratio_table(statements).iloc[:, -1]["return_on_equity"])


def test_dcf_equals_gordon_growth_when_growth_is_constant():
    x = DcfInputs(base_fcf=100, net_cash=50, growth=0.02, discount_rate=0.09, terminal_growth=0.02)
    assert valuation.equity_value(x) == pytest.approx(100 * 1.02 / 0.07 + 50)


def test_reverse_dcf_recovers_growth():
    x = DcfInputs(100, 0, 0.12, 0.09, 0.02)
    assert valuation.implied_growth(x, valuation.equity_value(x)) == pytest.approx(0.12, abs=1e-6)
    assert valuation.implied_growth(x, 1e12) is None
    with pytest.raises(ValueError):
        valuation.equity_value(DcfInputs(100, 0, 0.1, 0.02, 0.02))


def test_valuation_skips_banks_and_cash_burners(statements):
    assert valuation.value_company(statements, 2000, 1.0, 0.04, 0.045)["base_fcf"] > 0
    burner = statements.copy()
    burner.loc["operating_cash_flow"] = -10
    assert valuation.value_company(burner, 2000, 1.0, 0.04, 0.045) is None
    statements.loc["current_assets"] = math.nan
    assert valuation.value_company(statements, 2000, 1.0, 0.04, 0.045) is None


def test_risk_metrics_agree_with_quantstats(prices):
    m = risk.risk_metrics(prices["T2"], prices["SPY"], 0.0)
    window = prices["T2"].iloc[-3 * risk.TRADING_DAYS :]
    returns = window.pct_change().dropna()
    assert m["volatility"] == pytest.approx(qs.stats.volatility(returns), rel=1e-6)
    assert m["sharpe"] == pytest.approx(qs.stats.sharpe(returns), rel=1e-6)
    assert m["max_drawdown"] == pytest.approx(qs.stats.max_drawdown(returns), rel=1e-2)
    assert m["beta"] == pytest.approx(1.4, abs=0.2)
    assert m["cvar_95"] >= m["var_95"] > 0


def test_score_reports_coverage():
    empty = scoring.composite({}, None, None, None, None, None)
    assert empty.view == "Insufficient data" and empty.coverage == 0
    good = scoring.composite(
        {"return_on_equity": 0.3, "revenue_growth": 0.2, "interest_cover": 20}, 0.2, {"score": 9, "out_of": 9},
        {"score": 6, "zone": "safe"}, {"upside": 0.5}, {"volatility": 0.15, "max_drawdown": -0.1},
    )  # fmt: skip
    assert good.view == "Positive" and good.coverage == 1


@pytest.mark.parametrize("method", ["equal_weight", "min_variance", "risk_parity", "max_sharpe"])
def test_weights_are_valid(prices, method):
    returns = prices.drop(columns="SPY").pct_change().dropna()
    cov = portfolio.covariance(returns)
    w = portfolio.optimise(method, cov, returns.mean().to_numpy() * 252, 0.4, 0.02)
    assert w.sum() == pytest.approx(1)
    assert (w >= 0).all() and (w <= 0.4 + 1e-6).all()


def test_risk_parity_equalises_risk(prices):
    cov = portfolio.covariance(prices.drop(columns="SPY").pct_change().dropna())
    w = portfolio.optimise("risk_parity", cov, np.zeros(4), 1.0, 0)
    assert w * (cov @ w) / (w @ cov @ w) == pytest.approx(np.full(4, 0.25), abs=1e-3)


def test_black_litterman_follows_views(prices):
    cov = portfolio.covariance(prices.drop(columns="SPY").pct_change().dropna())
    caps, ones = np.full(4, 0.25), np.ones(4)
    prior, neutral = portfolio.black_litterman(cov, caps, np.zeros(4), ones)
    assert neutral == pytest.approx(prior)
    _, strong = portfolio.black_litterman(cov, caps, np.array([1.0, 0, 0, 0]), ones)
    _, weak = portfolio.black_litterman(cov, caps, np.array([1.0, 0, 0, 0]), ones * 0.1)
    assert strong[0] > weak[0] > prior[0]


def test_infeasible_cap_is_rejected():
    with pytest.raises(ValueError, match="cannot add up"):
        portfolio.optimise("min_variance", np.eye(2), np.zeros(2), 0.3, 0)


def test_walk_forward_never_looks_ahead(prices):
    assets = prices.drop(columns="SPY")
    cut = 600
    changed = assets.copy()
    changed.iloc[cut:] *= np.linspace(1, 3, len(assets) - cut)[:, None] * np.array([1, 0.5, 2, 1])
    before, _ = portfolio.walk_forward(assets, "max_sharpe")
    after, _ = portfolio.walk_forward(changed, "max_sharpe")
    day = assets.index[cut - 1]
    pd.testing.assert_series_equal(before[:day], after[:day])


def test_walk_forward_equal_weight_and_costs(prices):
    same = pd.concat([prices["T0"]] * 3, axis=1, keys=["a", "b", "c"])
    free, turnover = portfolio.walk_forward(same, "equal_weight", cost_bps=0)
    assert turnover == pytest.approx(0, abs=1e-9)
    assert free.to_numpy() == pytest.approx(prices["T0"].pct_change().reindex(free.index).to_numpy())
    paid, _ = portfolio.walk_forward(prices.drop(columns="SPY"), "max_sharpe", cost_bps=50)
    gratis, _ = portfolio.walk_forward(prices.drop(columns="SPY"), "max_sharpe", cost_bps=0)
    assert (1 + paid).prod() < (1 + gratis).prod()
