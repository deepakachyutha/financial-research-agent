import os
from datetime import date

import numpy as np
import pandas as pd
import pytest

# Set before finagent is imported: tests never use real keys, a real database or the network.
_TEST_DB = os.environ.get("TEST_DATABASE_URL")
os.environ |= {
    "EMBEDDING_PROVIDER": "hash", "OPENAI_API_KEY": "", "TAVILY_API_KEY": "", "FRED_API_KEY": "", "API_KEY": "",
    "DATABASE_URL": _TEST_DB or "postgresql+psycopg://nobody@localhost:1/none",
}  # fmt: skip

from finagent import http  # noqa: E402
from finagent.config import get_settings  # noqa: E402
from finagent.sources import sec  # noqa: E402


def pytest_collection_modifyitems(items):
    if not _TEST_DB:
        for item in items:
            if "db" in item.keywords:
                item.add_marker(pytest.mark.skip(reason="TEST_DATABASE_URL is not set"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(url, *_):
        raise AssertionError(f"A test tried to open {url}")

    monkeypatch.setattr(http, "_fetch", refuse)


@pytest.fixture
def settings():
    return get_settings()


@pytest.fixture
def database():
    from finagent.db import Base, get_engine, init_db

    init_db()
    with get_engine().begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            conn.execute(table.delete())


@pytest.fixture
def company():
    return sec.Company("ACME", 1, "Acme Corp", "Widgets")


@pytest.fixture
def statements() -> pd.DataFrame:
    """A healthy, growing company. Figures are simple so that results can be checked by hand."""
    rows = {
        "revenue": [800, 900, 1000, 1100], "cost_of_revenue": [440, 486, 520, 550],
        "gross_profit": [360, 414, 480, 550],
        "operating_income": [160, 180, 210, 242], "net_income": [120, 135, 158, 180], "rnd": [40, 45, 50, 55],
        "interest_expense": [10, 10, 10, 10], "pretax_income": [150, 170, 200, 232], "income_tax": [30, 35, 42, 52],
        "operating_cash_flow": [150, 170, 200, 230], "capex": [50, 50, 50, 50], "stock_compensation": [10, 10, 10, 10],
        "assets": [1000, 1100, 1200, 1300], "current_assets": [400, 450, 500, 560],
        "current_liabilities": [200, 220, 240, 250], "liabilities": [500, 520, 540, 550],
        "equity": [500, 580, 660, 750], "cash": [100, 120, 150, 200], "short_term_investments": [0, 0, 0, 0],
        "long_term_debt": [200, 190, 180, 170], "current_debt": [10, 10, 10, 10],
        "retained_earnings": [300, 380, 460, 550], "diluted_shares": [100, 100, 99, 98],
        "eps_diluted": [1.2, 1.35, 1.6, 1.84],
    }  # fmt: skip
    return pd.DataFrame(rows, index=[date(y, 12, 31) for y in range(2022, 2026)], dtype=float).T


@pytest.fixture
def prices() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    index = pd.bdate_range("2022-01-03", periods=900)
    market = rng.normal(0.0004, 0.01, 900)
    columns = {"SPY": market}
    for i, (beta, noise) in enumerate([(0.6, 0.006), (1.0, 0.010), (1.4, 0.016), (0.9, 0.012)]):
        columns[f"T{i}"] = beta * market + rng.normal(0.0002, noise, 900)
    return 100 * (1 + pd.DataFrame(columns, index=index)).cumprod()
