"""MCP server: lets any MCP client, such as Claude Desktop or an IDE, use the research tools."""

from typing import Any, Literal

from mcp.server import MCPServer

from . import report, service
from .agents import collectors
from .db import init_db
from .rag import store
from .sources import macro, sec

server = MCPServer(
    "financial-research-agent",
    instructions="Sourced US equity research. Quote figures as returned and cite the source beside them.",
)


@server.tool()
def research_company(ticker: str) -> str:
    """Run the full multi-agent workflow and return a fact-checked Markdown report. Takes up to a few minutes."""
    return report.to_markdown(service.research(ticker))


@server.tool()
def get_fundamentals(ticker: str) -> list[dict[str, Any]]:
    """Key annual figures and accounting-quality scores from SEC XBRL data, each with its source."""
    return _evidence(collectors.fundamentals_agent(sec.resolve(ticker)))


@server.tool()
def get_market_risk(ticker: str) -> list[dict[str, Any]]:
    """Volatility, drawdown, beta and tail loss from daily prices."""
    return _evidence(collectors.market_agent(sec.resolve(ticker)))


@server.tool()
def search_filings(ticker: str, query: str, limit: int = 5) -> list[dict[str, Any]]:
    """Search a company's newest 10-K and 10-Q by meaning."""
    company = sec.resolve(ticker)
    store.ensure_indexed(company)
    return [p.model_dump(mode="json") for p in store.search(company.ticker, query, k=max(1, min(limit, 15)))]


@server.tool()
def get_macro_snapshot() -> dict[str, Any]:
    """Current US rates, inflation, unemployment, credit spread and VIX from FRED."""
    return {k: v | {"as_of": str(v["as_of"])} for k, v in macro.snapshot().items()}


@server.tool()
def build_portfolio(
    tickers: list[str], profile: Literal["conservative", "balanced", "growth"] = "balanced", max_weight: float = 0.35
) -> dict[str, Any]:
    """Model portfolio from research scores, with a walk-forward backtest summary. Educational only."""
    result = service.build_portfolio(tickers, profile, max_weight)
    if result["backtest"]:  # daily curves are for charts and would flood the model's context
        result["backtest"] = {k: result["backtest"][k] for k in ("start", "end", "stats")}
    return result


def _evidence(result: dict) -> list[dict[str, Any]]:
    return [e.model_dump(mode="json", include={"statement", "source", "url", "as_of"}) for e in result["evidence"]]


def main() -> None:
    init_db()
    server.run()


if __name__ == "__main__":
    main()
