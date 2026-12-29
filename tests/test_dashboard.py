"""Runs every dashboard page headlessly against a stubbed API."""

from pathlib import Path

import httpx
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest
from test_workflow import run, sources  # noqa: F401

from finagent.analysis import portfolio

APP = Path(__file__).parents[1] / "app"


@pytest.fixture
def dashboard(monkeypatch, sources, prices):  # noqa: F811
    monkeypatch.syspath_prepend(str(APP))
    report = run().model_dump(mode="json")
    finished = {"id": "1", "ticker": "ACME", "status": "done", "steps": ["resolve", "publish"], "error": None,
                "report": report}  # fmt: skip
    assets = prices.drop(columns="SPY")
    allocation = portfolio.allocate(assets.pct_change().dropna(), np.ones(4), np.zeros(4), np.ones(4), "balanced", 0.5)
    built = {"allocation": allocation, "backtest": portfolio.compare(assets, prices["SPY"], 0.5, 0.02),
             "scores": {"T0": 0.4, "T1": None, "T2": None, "T3": None}, "notes": ["A note."]}  # fmt: skip
    claim = {"text": "Costs were $5 and $6.", "evidence_ids": ["R1"]}
    passage = {"id": "R1", "source": "10-K, Item 1A", "url": "https://example.test/a", "statement": "Text $1 *x*"}
    answers = {
        ("POST", "/research"): {"id": "1", "status": "queued"},
        ("GET", "/research"): [{"id": "1", "ticker": "ACME", "status": "done", "view": "Neutral", "composite": 0.1,
                                "created_at": "2026-01-01T10:00:00+05:30"}],
        ("GET", "/research/1"): finished,
        ("GET", "/research/1/markdown"): "# Acme",
        ("POST", "/portfolio"): built,
        ("POST", "/ask"): {"mode": "rule-based", "note": "No language model is configured", "claims": [claim],
                           "passages": [passage]},
    }  # fmt: skip

    def request(method, url, **_):
        return httpx.Response(200, json=answers[method, httpx.URL(url).path])

    monkeypatch.setattr(httpx, "request", request)
    return AppTest.from_file(str(APP / "dashboard.py"), default_timeout=30)


def _open(dashboard, page: str, **fields):
    source = (APP / "dashboard.py").read_text().replace(", default=True)", ")")
    source = source.replace(f"st.Page({page},", f"st.Page({page}, default=True,")
    app = AppTest.from_string(source, default_timeout=30).run()
    assert not app.exception
    for label, value in fields.items():
        next(i for i in app.text_input if i.label.startswith(label)).input(value)
    if fields:
        app.button[0].click().run()
    assert not app.exception, app.exception
    assert not app.error, app.error
    return app


def test_research_page(dashboard):
    app = _open(dashboard, "research_page", US="ACME")
    assert "Acme Corp (ACME)" in [h.value for h in app.header]
    assert {"Bull case", "Bear case"} <= {s.value for s in app.subheader}


def test_portfolio_page(dashboard):
    app = _open(dashboard, "portfolio_page", Tickers="T0, T1, T2, T3")
    assert "Walk-forward backtest" in [s.value for s in app.subheader]


def test_ask_page_shows_text_literally(dashboard):
    app = _open(dashboard, "ask_page", US="ACME", Question="What were the costs?")
    assert any(r"Costs were \$5 and \$6" in m.value for m in app.markdown)


def test_history_page(dashboard):
    assert _open(dashboard, "history_page").dataframe


def test_unreachable_api_is_explained(dashboard, monkeypatch):
    def refuse(*_, **__):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "request", refuse)
    source = (APP / "dashboard.py").read_text().replace("st.Page(research_page", "st.Page(history_page", 1)
    app = AppTest.from_string(source.replace(
        '    st.Page(history_page, title="Past research", icon=":material/history:"),\n', "")).run()  # fmt: skip
    assert "not reachable" in app.error[0].value
