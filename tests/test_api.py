import time

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import select
from test_workflow import sources  # noqa: F401

from finagent import service
from finagent.api import app
from finagent.db import FinancialFact, session_scope
from finagent.sources import market, sec

pytestmark = pytest.mark.db


@pytest.fixture
def client(database, sources):  # noqa: F811
    with TestClient(app) as c:
        yield c


def _finish(client, run_id):
    for _ in range(200):
        run = client.get(f"/research/{run_id}").json()
        if run["status"] in ("done", "failed"):
            return run
        time.sleep(0.05)
    raise AssertionError("The run did not finish")


def test_research_lifecycle(client):
    started = client.post("/research", json={"ticker": "acme"})
    assert started.status_code == 202
    run = _finish(client, started.json()["id"])
    assert run["status"] == "done", run["error"]
    assert run["steps"][0] == "resolve" and run["steps"][-1] == "publish"
    assert run["report"]["ticker"] == "ACME"
    listed = client.get("/research").json()
    assert listed[0]["view"] == run["report"]["score"]["view"]
    assert client.get(f"/research/{run['id']}/markdown").text.startswith("# Acme Corp (ACME)")
    with session_scope() as session:
        values = session.scalars(select(FinancialFact.value).where(FinancialFact.metric == "revenue")).all()
    assert sorted(values) == [8e8, 9e8, 1e9, 1.1e9]


def test_a_failed_run_reports_why(client, monkeypatch):
    def explode(*_):
        raise RuntimeError("boom")

    monkeypatch.setattr(service, "research", explode)
    run = _finish(client, client.post("/research", json={"ticker": "ACME"}).json()["id"])
    assert (run["status"], run["error"]) == ("failed", "boom")


def test_unknown_ticker_and_bad_input(client, monkeypatch):
    def unknown(_):
        raise sec.UnknownTicker("ZZZZ is unknown")

    monkeypatch.setattr(sec, "resolve", unknown)
    assert client.post("/research", json={"ticker": "ZZZZ"}).status_code == 404
    assert client.post("/research", json={"ticker": "../etc"}).status_code == 422
    assert client.get("/research/nothing").status_code == 404
    assert client.post("/portfolio", json={"tickers": ["A"]}).status_code == 422


def test_api_key(client, settings, monkeypatch):
    monkeypatch.setattr(settings, "api_key", SecretStr("s3cret"))
    assert client.get("/research").status_code == 401
    assert client.get("/research", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/research", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_portfolio_uses_stored_scores(client, monkeypatch, prices):
    monkeypatch.setattr(market, "prices", lambda tickers, period="5y": prices[list(tickers)])
    monkeypatch.setattr(service, "latest_score", lambda t: (0.9, 1.0) if t == "T0" else None)
    body = {"tickers": ["T0", "T1", "t1", "T2"], "max_weight": 0.5}
    result = client.post("/portfolio", json=body).json()
    allocation = result["allocation"]
    assert sum(allocation["weights"].values()) == pytest.approx(1, abs=1e-3)
    assert allocation["blended_return"]["T0"] > allocation["equilibrium_return"]["T0"]
    assert any("T1, T2" in n for n in result["notes"])
    assert set(result["backtest"]["stats"]) > {"benchmark", "risk_parity"}
    assert client.post("/portfolio", json={"tickers": ["T0", "T1"], "max_weight": 0.3}).status_code == 422


def test_interrupted_runs_are_closed(database):
    run_id = service.create_run("ACME")
    service.fail_interrupted_runs()
    assert service.get_run(run_id).status == "failed"
