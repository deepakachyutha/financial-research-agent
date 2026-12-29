"""Data agents. Each one reads a single kind of source and returns evidence plus structured results."""

import math
from datetime import date

import pandas as pd

from ..analysis import fundamentals, risk
from ..config import get_settings
from ..rag import riskdiff, store
from ..schemas import Evidence, QueryPlan
from ..sources import macro, market, news, sec
from . import llm

DEFAULT_QUERIES = [
    "main products, services and sources of revenue",
    "why revenue and operating income changed compared with the prior year",
    "competition and threats to market position",
    "dependence on key customers, suppliers or regions",
    "legal proceedings, regulation and government investigations",
    "liquidity, debt, capital spending and share repurchases",
]


def money(value: float) -> str:
    size = abs(value)
    for limit, name in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if size >= limit:
            return f"{'-' if value < 0 else ''}${size / limit:.2f} {name}"
    return f"{'-' if value < 0 else ''}${size:,.0f}"


def clip(value: float) -> float:
    return max(-1.0, min(1.0, value))


def ok(*values: float) -> bool:
    return all(v is not None and not math.isnan(v) for v in values)


def clean(value):
    """JSON has no NaN, so missing figures become null."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def fundamentals_agent(company: sec.Company) -> dict:
    statements = sec.financials(company.cik)
    table = statements.table
    if table.empty:
        raise RuntimeError("no annual XBRL figures are available")
    ratios = fundamentals.ratio_table(table)
    end = table.columns[-1]
    now, r = table[end], ratios[end]
    before = ratios.iloc[:, -2] if ratios.shape[1] > 1 else pd.Series(math.nan, index=ratios.index)
    accession = statements.accessions.get(end)
    url = sec.filing_index_url(company.cik, accession) if accession else None
    found: list[Evidence] = []

    def add(statement: str, signal: float | None = None) -> None:
        found.append(
            Evidence(
                id=f"F{len(found) + 1}",
                agent="fundamentals",
                statement=statement,
                url=url,
                as_of=end,
                source=f"10-K XBRL, year ended {end}",
                signal=None if signal is None else clip(signal),
            )
        )

    year = f"in the fiscal year ended {end}"
    if ok(now["revenue"]):
        g = r["revenue_growth"]
        change = f", a change of {g:+.1%} from the year before" if ok(g) else ""
        add(f"Revenue was {money(now['revenue'])} {year}{change}.", (g - 0.05) * 6 if ok(g) else None)
    growth = fundamentals.cagr(table.loc["revenue"], 3)
    if ok(growth):
        add(
            f"Revenue grew at a compound rate of {growth:+.1%} a year over the last three fiscal years."
            if growth >= 0
            else f"Revenue shrank at a compound rate of {growth:+.1%} a year over three years.",
            (growth - 0.05) * 6,
        )
    if ok(r["operating_margin"], before["operating_margin"]):
        delta = (r["operating_margin"] - before["operating_margin"]) * 100
        add(
            f"Operating margin was {r['operating_margin']:.1%} {year}, a change of {delta:+.1f} percentage points "
            f"from {before['operating_margin']:.1%}.",
            delta / 4,
        )
    if ok(now["net_income"]):
        eps = f", or ${now['eps_diluted']:.2f} per diluted share" if ok(now["eps_diluted"]) else ""
        add(f"Net income was {money(now['net_income'])} {year}{eps}.", -0.8 if now["net_income"] < 0 else None)
    if ok(r["free_cash_flow"], r["fcf_margin"]) and ok(now["current_assets"]):
        add(
            f"Free cash flow was {money(r['free_cash_flow'])} {year}, equal to {r['fcf_margin']:.1%} of revenue.",
            (r["fcf_margin"] - 0.08) * 5,
        )
    if ok(r["return_on_equity"]):
        add(f"Return on average equity was {r['return_on_equity']:.1%} {year}.", (r["return_on_equity"] - 0.12) * 4)
    if ok(now["cash"], now["long_term_debt"]):
        liquid = now[["cash", "short_term_investments"]].sum()
        debt = now[["long_term_debt", "current_debt"]].sum()
        signal = (
            None
            if not ok(now["operating_income"]) or now["operating_income"] <= 0
            else clip((liquid - debt) / now["operating_income"] / 2)
        )
        add(
            f"The company held {money(liquid)} of cash and short-term investments against {money(debt)} of debt "
            f"at {end}.",
            signal,
        )
    f_score, z = fundamentals.piotroski(table), fundamentals.altman_z2(table)
    if f_score and f_score["out_of"] >= 7:
        failed = [k.lower() for k, passed in f_score["tests"].items() if not passed]
        detail = f" Tests not met: {'; '.join(failed)}." if failed else ""
        add(
            f"The Piotroski F-score for accounting quality is {f_score['score']} out of {f_score['out_of']}.{detail}",
            f_score["score"] / f_score["out_of"] * 2.5 - 1.4,
        )
    if z:
        add(
            f"The Altman Z''-score is {z['score']:.2f}, which is in the {z['zone']} zone for financial distress.",
            {"safe": 0.4, "grey": -0.2, "distress": -0.9}[z["zone"]],
        )

    result = {
        "statements": {str(e): table[e].to_dict() for e in table.columns},
        "ratios": {str(e): ratios[e].to_dict() for e in ratios.columns},
        "revenue_cagr_3y": growth,
        "piotroski": f_score,
        "altman": z,
        "period_end": str(end),
        "accessions": {str(k): v for k, v in statements.accessions.items()},
    }
    return {"evidence": found, "fundamentals": clean(result)}


def filings_agent(company: sec.Company) -> dict:
    refs = store.ensure_indexed(company)
    if not refs:
        raise RuntimeError("no 10-K or 10-Q filings were found")
    queries, gaps = DEFAULT_QUERIES, []
    if llm.available():
        try:
            plan = llm.structured(
                QueryPlan,
                "Plan six short search queries over this company's 10-K and 10-Q that would uncover what "
                "matters most to an investor in this particular industry. Cover both strengths and risks.",
                f"Company: {company.name} ({company.ticker}). Industry: {company.industry or 'unknown'}.",
            )
            queries = [q for q in plan.queries if q.strip()][:8] or DEFAULT_QUERIES
        except Exception as exc:
            gaps.append(f"filings: query planning failed ({type(exc).__name__}), so standard queries were used")
    passages = {}
    for query in queries:
        for p in store.search(company.ticker, query, k=2):
            passages.setdefault(p.chunk_id, p)
    found = [
        Evidence(
            id=f"R{i}",
            agent="filings",
            statement=p.text,
            url=p.url,
            as_of=p.period,
            source=f"{p.form} for {p.period}, {p.section}",
        )
        for i, p in enumerate(passages.values(), start=1)
    ]

    changes = None
    # Last year's report is only compared as text, so it does not need embedding.
    annual = sec.list_filings(company.cik, "10-K", 2)
    if len(annual) == 2:
        now, before = (sec.filing_sections(r).get("Item 1A Risk Factors", []) for r in annual)
        changes = riskdiff.compare_risk_factors(now, before, annual[0].period, annual[1].period)
    if changes:
        for i, item in enumerate(changes.added, start=1):
            found.append(
                Evidence(
                    id=f"D{i}",
                    agent="filings",
                    url=annual[0].url,
                    as_of=annual[0].period,
                    signal=-0.35,
                    source=f"10-K for {annual[0].period}, new wording in Item 1A",
                    statement=f"New or rewritten risk disclosure compared with last year: {item.text}",
                )
            )
    else:
        gaps.append("filings: risk factors could not be compared year over year")
    return {"evidence": found, "risk_changes": changes, "gaps": gaps}


def market_agent(company: sec.Company) -> dict:
    benchmark = get_settings().benchmark
    prices = market.prices([company.ticker, benchmark])
    series = prices[company.ticker].dropna()
    # The Sharpe ratio is recomputed with the live Treasury yield once the macro agent has reported.
    m = risk.risk_metrics(series, prices[benchmark], risk_free=0.0)
    profile = market.profile(company.ticker)
    day, found = date.fromisoformat(m["as_of"]), []

    def add(statement: str, signal: float | None = None) -> None:
        found.append(
            Evidence(
                id=f"M{len(found) + 1}",
                agent="market",
                statement=statement,
                as_of=day,
                source="Yahoo Finance adjusted prices",
                url=f"https://finance.yahoo.com/quote/{company.ticker}",
                signal=None if signal is None else clip(signal),
            )
        )

    if m["return_1y"] is not None:
        add(
            f"The shares closed at ${m['price']:.2f} on {day}, a total return of {m['return_1y']:+.1%} over one year.",
            m["return_1y"] * 1.5,
        )
    add(
        f"Annualised volatility is {m['volatility']:.1%}, measured over {m['days']} trading days.",
        (0.3 - m["volatility"]) * 4,
    )
    add(f"The largest peak-to-trough fall in that period was {m['max_drawdown']:.1%}.", (m["max_drawdown"] + 0.3) * 3)
    add(f"Beta against {benchmark} is {m['beta']:.2f}.", (1.1 - m["beta"]) * 0.8)
    add(f"On the worst 5% of days the average one-day loss was {m['cvar_95']:.1%}.")
    if profile.get("marketCap"):
        add(f"Market capitalisation is {money(profile['marketCap'])}.")
    history = series.iloc[-3 * risk.TRADING_DAYS :]
    m["history"] = {
        "dates": [d.date().isoformat() for d in history.index],
        "close": history.round(3).tolist(),
        "benchmark": prices[benchmark].reindex(history.index).ffill().round(3).tolist(),
    }
    return {"evidence": found, "market": clean(m | {"profile": profile})}


def macro_agent(_: sec.Company) -> dict:
    data = macro.snapshot()
    found = []
    for i, (series_id, item) in enumerate(data.items(), start=1):
        unit = "" if series_id == "VIXCLS" else "%"
        found.append(
            Evidence(
                id=f"E{i}",
                agent="macro",
                statement=f"{item['label']}: {item['value']}{unit}.",
                as_of=item["as_of"],
                source=f"FRED {series_id}",
                url=f"https://fred.stlouisfed.org/series/{series_id}",
            )
        )
    return {"evidence": found, "macro": {k: v | {"as_of": str(v["as_of"])} for k, v in data.items()}}


def news_agent(company: sec.Company) -> dict:
    items = news.recent(company.ticker, company.name)
    if not items:
        raise RuntimeError("no recent news was found")
    return {
        "evidence": [
            Evidence(
                id=f"N{i}",
                agent="news",
                statement=f"{n['title']}. {n['summary'][:400]}".strip(),
                source=n["publisher"],
                url=n["url"],
                untrusted=True,
                as_of=date.fromisoformat(n["published"]) if n["published"] else None,
            )
            for i, n in enumerate(items, start=1)
        ]
    }
