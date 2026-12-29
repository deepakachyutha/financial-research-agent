"""Streamlit dashboard. It holds no logic of its own: everything comes from the REST API."""

import re
import time

import charts
import httpx
import pandas as pd
import streamlit as st

from finagent.config import get_settings

st.set_page_config(page_title="Financial Research Agent", page_icon=":material/query_stats:", layout="wide")
settings = get_settings()

STEPS = {
    "resolve": "Found the company",
    "collect_fundamentals": "Read XBRL financial statements",
    "collect_filings": "Searched 10-K and 10-Q filings",
    "collect_market": "Measured market risk",
    "collect_macro": "Loaded macro indicators",
    "collect_news": "Collected news",
    "value": "Valued and scored",
    "write_bull": "Wrote the bull case",
    "write_bear": "Wrote the bear case",
    "write_summary": "Weighed both cases",
    "verify": "Checked every claim against its evidence",
    "revise": "Repaired rejected claims",
    "publish": "Published",
}
VIEW_ICONS = {
    "Positive": ":material/trending_up:",
    "Neutral": ":material/trending_flat:",
    "Negative": ":material/trending_down:",
    "Insufficient data": ":material/help:",
}


class ApiError(Exception):
    pass


def api(method: str, path: str, **kwargs):
    headers = {"X-API-Key": settings.api_key.get_secret_value()} if settings.api_key else {}
    try:
        response = httpx.request(method, settings.api_url + path, headers=headers, timeout=300, **kwargs)
    except httpx.TransportError as exc:
        raise ApiError(f"The API at {settings.api_url} is not reachable. Start it with `make api`.") from exc
    if response.is_error:
        try:
            detail = response.json()["detail"]
        except (ValueError, KeyError):
            detail = response.text or response.reason_phrase
        # FastAPI reports validation problems as a list
        raise ApiError(detail if isinstance(detail, str) else "; ".join(d["msg"] for d in detail))
    return response.json() if "json" in response.headers.get("content-type", "") else response.text


def esc(text: str) -> str:
    """Show text literally: filings and news must not inject Markdown, and $ must not start a formula."""
    return re.sub(r"([\\`*_{}\[\]()#+!|<>$~:])", r"\\\1", text)


def source_link(e: dict) -> str:
    url = e.get("url") or ""
    label = esc(e["source"])
    return f"[{label}]({url.replace(')', '%29')})" if url.startswith("https://") else label


def show_claims(claims: list[dict], evidence: dict[str, dict]) -> None:
    if not claims:
        st.caption("No claim met the evidence threshold.")
    for claim in claims:
        sources = " · ".join(source_link(evidence[i]) for i in claim["evidence_ids"])
        st.markdown(f"- {esc(claim['text'])}  \n  :small[{sources}]")


def fiscal(report: dict, group: str, metric: str) -> list:
    return [year.get(metric) for year in report["fundamentals"][group].values()]


def statement_table(statements: dict) -> pd.DataFrame:
    # JSONB does not keep key order, so the statement order is set here.
    order = [
        "revenue", "cost_of_revenue", "gross_profit", "rnd", "operating_income", "interest_expense", "pretax_income",
        "income_tax", "net_income", "eps_diluted", "diluted_shares", "operating_cash_flow", "capex",
        "stock_compensation", "cash", "short_term_investments", "current_assets", "assets", "current_liabilities",
        "current_debt", "long_term_debt", "liabilities", "retained_earnings", "equity",
    ]  # fmt: skip
    labels = {
        "rnd": "Research and development",
        "eps_diluted": "Diluted EPS (USD)",
        "capex": "Capital spending",
        "diluted_shares": "Diluted shares (million)",
    }
    table = pd.DataFrame(statements).reindex(order).astype(float)
    table.loc[table.index != "eps_diluted"] /= 1e6
    shown = table.map(lambda v: "–" if pd.isna(v) else f"{v:,.0f}")
    shown.loc["eps_diluted"] = [("–" if pd.isna(v) else f"{v:.2f}") for v in table.loc["eps_diluted"]]
    return shown.rename(index=lambda m: labels.get(m, m.replace("_", " ").capitalize()))


def show_report(run: dict) -> None:
    r = run["report"]
    evidence, market = {e["id"]: e for e in r["evidence"]}, r["market"]
    left, right = st.columns([4, 1], vertical_alignment="bottom")
    left.header(f"{r['company']} ({r['ticker']})")
    left.caption(
        f"{r['sector'] or 'Sector unknown'} · {r['generated_at'][:16].replace('T', ' ')} UTC · written by {r['mode']}"
    )
    right.download_button(
        "Download report",
        api("GET", f"/research/{run['id']}/markdown"),
        file_name=f"{r['ticker']}-research.md",
        icon=":material/download:",
        width="stretch",
    )

    score, check = r["score"], r["verification"]
    cells = st.columns(5)
    cells[0].metric(
        "Research view", score["view"], f"{score['composite']:+.2f} on −1 to +1", delta_color="off", delta_arrow="off"
    )
    if market:
        change = market.get("return_1y")
        cells[1].metric("Share price", f"${market['price']:,.2f}", f"{change:+.1%} in a year" if change else None)
        cells[2].metric("Volatility", f"{market['volatility']:.0%}", help="Annualised, over up to three years")
        cells[3].metric("Largest fall", f"{market['max_drawdown']:.0%}", help="Peak to trough, up to three years")
    cells[4].metric(
        "Claims supported",
        f"{check['checked'] - len(check['removed'])} of {check['checked']}",
        help="Claims the verifier could not support are removed or rewritten",
    )
    for gap in r["data_gaps"]:
        st.warning(esc(gap), icon=":material/warning:")

    st.subheader(f"{VIEW_ICONS[score['view']]} Summary")
    show_claims(r["summary"], evidence)
    bull, bear = st.columns(2, gap="large")
    with bull:
        st.subheader("Bull case")
        show_claims(r["bull_case"], evidence)
    with bear:
        st.subheader("Bear case")
        show_claims(r["bear_case"], evidence)

    names = ["Score", "Financials", "Valuation", "Market", "Risk factor changes", "Macro", "Evidence"]
    tabs = dict(zip(names, st.tabs(names), strict=True))
    with tabs["Score"]:
        st.plotly_chart(charts.factor_bars(score["factors"]), key="factors")
        st.dataframe(
            pd.DataFrame(score["factors"])[["name", "score", "weight", "rationale"]],
            hide_index=True,
            column_config={"weight": st.column_config.NumberColumn(format="percent")},
        )
    with tabs["Financials"]:
        if r["fundamentals"]:
            years = [f"{pd.Timestamp(end):%b %Y}" for end in r["fundamentals"]["statements"]]
            a, b = st.columns(2, gap="large")
            a.markdown("**Revenue and free cash flow** (billion USD)")
            billions = {
                "Revenue": fiscal(r, "statements", "revenue"),
                "Free cash flow": fiscal(r, "ratios", "free_cash_flow"),
            }
            billions = {k: [v and v / 1e9 for v in values] for k, values in billions.items()}
            a.plotly_chart(charts.bars(years, billions, ",.1f", "$"), key="revenue")
            b.markdown("**Margins** (share of revenue)")
            margins = {f"{m.title()} margin": fiscal(r, "ratios", f"{m}_margin") for m in ("gross", "operating", "net")}
            b.plotly_chart(charts.lines(years, margins, ".0%", ".1%"), key="margins")
            st.markdown("**Reported figures by fiscal year end** (million USD, except per share)")
            st.dataframe(statement_table(r["fundamentals"]["statements"]), height="content")
        else:
            st.info("Financial statements were not available.")
    with tabs["Valuation"]:
        v = r["valuation"]
        if v:
            c = st.columns(4)
            c[0].metric("Modelled equity value", f"${v['fair_value'] / 1e9:,.0f}B")
            c[1].metric("Versus market value", f"{v['upside']:+.0%}")
            c[2].metric("Growth assumed", f"{v['growth']:.1%}")
            implied = v["implied_growth"]
            c[3].metric("Growth the price implies", f"{implied:.1%}" if implied is not None else "Out of range")
            st.markdown("**Value versus market price under other assumptions**")
            st.plotly_chart(charts.sensitivity(v["sensitivity"]), key="sensitivity")
            st.caption(
                "Ten-year free cash flow model. Stock pay is deducted as a cost. Small changes to the inputs "
                "move the result a lot, so read the range and not one number."
            )
        else:
            st.info("A free cash flow model does not suit this company, or data was missing.")
    with tabs["Market"]:
        if market.get("history"):
            h = market["history"]
            st.markdown("**Growth of $100, dividends included**")
            curves = {r["ticker"]: h["close"], settings.benchmark: h["benchmark"]}
            curves = {k: [x and 100 * x / v[0] for x in v] for k, v in curves.items()}
            st.plotly_chart(charts.lines(h["dates"], curves, "$,.0f", "$,.1f"), key="price")
            stats = {
                "Beta": f"{market['beta']:.2f}",
                "Sharpe ratio": f"{market['sharpe']:.2f}",
                "Annual return": f"{market['annual_return']:.1%}",
                "Daily VaR (95%)": f"{market['var_95']:.1%}",
                "Daily CVaR (95%)": f"{market['cvar_95']:.1%}",
            }
            for cell, (label, value) in zip(st.columns(len(stats)), stats.items(), strict=True):
                cell.metric(label, value)
        else:
            st.info("Price data was not available.")
    with tabs["Risk factor changes"]:
        d = r["risk_changes"]
        if d:
            st.markdown(
                f"Item 1A for **{d['current_period']}** is **{d['overall_similarity']:.0%}** similar to "
                f"**{d['previous_period']}**. These paragraphs changed the most."
            )
            for title, items in (("New this year", d["added"]), ("Dropped since last year", d["removed"])):
                st.markdown(f"**{title}**")
                for item in items:
                    st.markdown(f"> {esc(item['text'])}")
                if not items:
                    st.caption("No substantial change.")
        else:
            st.info("Two annual reports with a risk factor section are needed for this comparison.")
    with tabs["Macro"]:
        rows = [{"Indicator": m["label"], "Value": m["value"], "As of": m["as_of"]} for m in r["macro"].values()]
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    with tabs["Evidence"]:
        frame = pd.DataFrame(r["evidence"])[["id", "agent", "statement", "source", "url", "as_of"]]
        st.dataframe(frame, hide_index=True, column_config={"url": st.column_config.LinkColumn(display_text="Open")})
        for item in check["removed"]:
            st.markdown(f"- Removed: {esc(item['claim']['text'])}  \n  :small[{esc('; '.join(item['reasons']))}]")
    st.caption(r["disclaimer"])


def research_page() -> None:
    st.title("Company research")
    with st.form("research", border=False):
        a, b = st.columns([4, 1], vertical_alignment="bottom")
        ticker = a.text_input("US ticker", placeholder="AAPL")
        go = b.form_submit_button("Research", type="primary", width="stretch")
    if go and ticker.strip():
        run_id = api("POST", "/research", json={"ticker": ticker.strip()})["id"]
        with st.status(
            "Researching. The first run for a company downloads and indexes its filings.", expanded=True
        ) as status:
            shown = 0
            while True:
                run = api("GET", f"/research/{run_id}")
                for step in run["steps"][shown:]:
                    st.write(STEPS.get(step, step))
                shown = len(run["steps"])
                if run["status"] in ("done", "failed"):
                    break
                time.sleep(1)
            status.update(
                label="Finished" if run["status"] == "done" else "Failed",
                expanded=False,
                state="complete" if run["status"] == "done" else "error",
            )
        st.session_state["run_id"] = run_id
    if run_id := st.session_state.get("run_id"):
        run = api("GET", f"/research/{run_id}")
        if run["status"] == "done":
            show_report(run)
        elif run["status"] == "failed":
            st.error(run["error"])
        else:
            st.info("This run is still in progress. Reload the page in a moment.")


def ask_page() -> None:
    st.title("Ask the filings")
    with st.form("ask", border=False):
        a, b = st.columns([1, 4])
        ticker = a.text_input("US ticker", placeholder="AAPL")
        question = b.text_input("Question", placeholder="How dependent is the company on single-source suppliers?")
        go = st.form_submit_button("Ask", type="primary")
    if go and ticker.strip() and question.strip():
        with st.spinner("Searching the newest 10-K and 10-Q"):
            answer = api("POST", "/ask", json={"ticker": ticker.strip(), "question": question.strip()})
        evidence = {p["id"]: p for p in answer["passages"]}
        if answer["mode"] == "rule-based":
            st.caption("No language model is configured, so these are the closest sentences, quoted word for word.")
        if answer["claims"]:
            show_claims(answer["claims"], evidence)
        else:
            st.info("The filings did not contain a supported answer.")
        with st.expander("Passages searched"):
            for p in answer["passages"]:
                st.markdown(f"**{p['id']}** {source_link(p)}")
                st.markdown(esc(p["statement"]))


def portfolio_page() -> None:
    st.title("Model portfolio")
    with st.form("portfolio", border=False):
        tickers = st.text_input("Tickers, separated by commas", placeholder="AAPL, MSFT, JPM, KO, WMT")
        a, b = st.columns(2)
        profile = a.segmented_control("Risk profile", ["conservative", "balanced", "growth"], default="balanced")
        cap = b.slider("Largest position", 5, 100, 35, format="%d%%")
        go = st.form_submit_button("Build portfolio", type="primary")
    if go and tickers.strip():
        body = {
            "tickers": [t.strip() for t in re.split(r"[,\s]+", tickers) if t.strip()],
            "profile": profile or "balanced",
            "max_weight": cap / 100,
        }
        with st.spinner("Optimising and backtesting"):
            st.session_state["portfolio_result"] = api("POST", "/portfolio", json=body)
    result = st.session_state.get("portfolio_result")
    if not result:
        return
    allocation, test = result["allocation"], result["backtest"]
    a, b = st.columns(2)
    a.metric("Expected volatility", f"{allocation['volatility']:.1%}")
    b.metric(
        "Model excess return",
        f"{allocation['expected_excess_return']:.1%}",
        help="A model input built from equilibrium returns and research scores. It is not a forecast.",
    )
    st.markdown("**Weight and share of total risk**")
    names = list(allocation["weights"])
    st.plotly_chart(
        charts.bars(
            names,
            {
                "Weight": list(allocation["weights"].values()),
                "Risk contribution": list(allocation["risk_contribution"].values()),
            },
            ".0%",
        ),
        key="weights",
    )
    table = pd.DataFrame(
        {
            "Weight": allocation["weights"],
            "Risk contribution": allocation["risk_contribution"],
            "Research score": result["scores"],
            "Market-implied return": allocation["equilibrium_return"],
            "Return after research view": allocation["blended_return"],
        }
    )
    percent = {c: "{:.1%}" for c in table.columns if c != "Research score"}
    st.dataframe(table.style.format(percent | {"Research score": "{:+.2f}"}, na_rep="none"))
    if test:
        st.subheader("Walk-forward backtest")
        st.caption(f"{test['start']} to {test['end']}. Monthly rebalancing, 0.10% cost per trade, one-year lookback.")
        labels = {
            "equal_weight": "Equal weight",
            "min_variance": "Minimum variance",
            "risk_parity": "Risk parity",
            "max_sharpe": "Maximum Sharpe",
            "benchmark": settings.benchmark,
        }
        st.markdown("**Growth of $1**")
        curves = {labels[k]: v for k, v in test["growth"].items()}
        st.plotly_chart(charts.lines(test["dates"], curves, "$.2f", "$.2f"), key="backtest")
        stats = pd.DataFrame(test["stats"]).T.rename(index=labels)
        stats.columns = ["Annual return", "Volatility", "Sharpe", "Sortino", "Largest fall", "Turnover a year"]
        ratio = ("Sharpe", "Sortino", "Turnover a year")
        st.dataframe(stats.style.format({c: "{:.2f}" if c in ratio else "{:.1%}" for c in stats}))
    for note in result["notes"]:
        st.info(esc(note), icon=":material/info:")
    st.caption("An educational model portfolio. It is not investment advice.")


def history_page() -> None:
    st.title("Past research")
    runs = api("GET", "/research")
    if not runs:
        st.info("No research yet. Start with a company on the research page.")
        return
    frame = pd.DataFrame(runs)[["ticker", "status", "view", "composite", "created_at"]]
    frame["created_at"] = pd.to_datetime(frame["created_at"], utc=True)
    picked = st.dataframe(
        frame,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        column_config={"created_at": st.column_config.DatetimeColumn("created (UTC)")},
    )
    if picked.selection.rows:
        run = api("GET", f"/research/{runs[picked.selection.rows[0]]['id']}")
        if run["status"] == "done":
            show_report(run)
        else:
            st.error(run["error"] or f"This run is {run['status']}.")


page = st.navigation(
    [
        st.Page(research_page, title="Research", icon=":material/query_stats:", default=True),
        st.Page(ask_page, title="Ask the filings", icon=":material/search:"),
        st.Page(portfolio_page, title="Portfolio", icon=":material/pie_chart:"),
        st.Page(history_page, title="Past research", icon=":material/history:"),
    ]
)
try:
    page.run()
except ApiError as error:
    st.error(str(error))
