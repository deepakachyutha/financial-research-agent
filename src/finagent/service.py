"""Application layer shared by the REST API, the MCP server and the command line."""

import re
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime

import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from .agents import llm, verifier
from .agents.graph import build_graph
from .analysis import portfolio
from .config import get_settings
from .db import FinancialFact, ResearchRun, session_scope
from .rag import store
from .rag.embeddings import get_embedder
from .schemas import Answer, Claim, ClaimList, Evidence, RejectedClaim, ResearchReport, Verification
from .sources import macro, market, sec


def research(ticker: str, on_step: Callable[[str], None] = lambda _: None) -> ResearchReport:
    report = None
    for update in build_graph().stream({"ticker": ticker}, stream_mode="updates"):
        for node, change in update.items():
            on_step(node)
            report = (change or {}).get("report", report)
    if report is None:
        raise RuntimeError("The workflow ended without a report")
    _save_facts(report)
    return report


def _save_facts(report: ResearchReport) -> None:
    accessions = report.fundamentals.get("accessions", {})
    rows = [
        {
            "ticker": report.ticker,
            "metric": metric,
            "period_end": date.fromisoformat(end),
            "value": value,
            "accession": accessions.get(end),
        }
        for end, figures in report.fundamentals.get("statements", {}).items()
        for metric, value in figures.items()
        if value is not None
    ]
    if rows:
        statement = insert(FinancialFact).values(rows)
        update = {"value": statement.excluded.value, "accession": statement.excluded.accession}
        with session_scope() as session:
            session.execute(
                statement.on_conflict_do_update(index_elements=["ticker", "metric", "period_end"], set_=update)
            )


# --- Stored runs -----------------------------------------------------------------------------------


def create_run(ticker: str) -> str:
    run_id = str(uuid.uuid4())
    with session_scope() as session:
        session.add(ResearchRun(id=run_id, ticker=sec.normalise_ticker(ticker), status="queued", steps=[]))
    return run_id


def execute_run(run_id: str) -> None:
    steps: list[str] = []

    def save(**changes) -> str:
        with session_scope() as session:
            run = session.get_one(ResearchRun, run_id)
            for name, value in changes.items():
                setattr(run, name, value)
            return run.ticker

    def on_step(node: str) -> None:
        steps.append(node)
        save(steps=list(steps))

    ticker = save(status="running")
    try:
        report = research(ticker, on_step)
        save(status="done", report=report.model_dump(mode="json"), finished_at=datetime.now(UTC))
    except Exception as exc:
        save(status="failed", error=str(exc), finished_at=datetime.now(UTC))


def fail_interrupted_runs() -> None:
    """Runs live inside the API process, so any that were active when it stopped are lost."""
    with session_scope() as session:
        for run in session.scalars(select(ResearchRun).where(ResearchRun.status.in_(["queued", "running"]))):
            run.status, run.error = "failed", "The server restarted before this run finished"


def get_run(run_id: str) -> ResearchRun | None:
    with session_scope() as session:
        return session.get(ResearchRun, run_id)


def list_runs(limit: int = 50) -> list[dict]:
    columns = (
        ResearchRun.id,
        ResearchRun.ticker,
        ResearchRun.status,
        ResearchRun.created_at,
        ResearchRun.report["score"]["view"].astext.label("view"),
        ResearchRun.report["score"]["composite"].as_float().label("composite"),
    )
    with session_scope() as session:
        rows = session.execute(select(*columns).order_by(ResearchRun.created_at.desc()).limit(limit))
        return [dict(r._mapping) for r in rows]


def latest_score(ticker: str) -> tuple[float, float] | None:
    """Composite score and data coverage from the newest finished report."""
    query = (
        select(ResearchRun.report["score"])
        .where(ResearchRun.ticker == ticker, ResearchRun.status == "done")
        .order_by(ResearchRun.created_at.desc())
        .limit(1)
    )
    with session_scope() as session:
        score = session.scalar(query)
    return (score["composite"], score["coverage"]) if score else None


# --- Questions about filings -----------------------------------------------------------------------


def ask(ticker: str, question: str) -> Answer:
    company = sec.resolve(ticker)
    store.ensure_indexed(company)
    passages = [
        Evidence(
            id=f"R{i}",
            agent="filings",
            statement=p.text,
            url=p.url,
            as_of=p.period,
            source=f"{p.form} for {p.period}, {p.section}",
        )
        for i, p in enumerate(store.search(company.ticker, question, k=6), start=1)
    ]
    mode, note = llm.mode(), None
    if not llm.available() or not passages:
        mode, note = "rule-based", None if llm.available() else "No language model is configured"
        claims = _quote_best_sentences(question, passages)
    else:
        try:
            claims = llm.structured(
                ClaimList,
                "Answer the question from the filing passages in 1 to 5 claims. If the passages do not "
                "answer it, return no claims.",
                f"Question: {question}\n\nEvidence:\n{llm.render(passages)}",
            ).claims
        except Exception as exc:
            reason = llm.explain(exc)
            mode, note = "rule-based", reason[0].upper() + reason[1:]
            claims = _quote_best_sentences(question, passages)
    good, bad = verifier.verify(claims, passages)
    return Answer(
        question=question,
        mode=mode,
        note=note,
        claims=good,
        passages=passages,
        verification=Verification(
            checked=len(claims),
            passed_first_time=len(good),
            removed=[RejectedClaim(claim=c, reasons=r) for c, r in bad],
        ),
    )


def _quote_best_sentences(question: str, passages: list[Evidence], limit: int = 3) -> list[Claim]:
    sentences = {}
    for p in passages[:4]:
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", p.statement):
            if 8 <= len(sentence.split()) <= 80:
                sentences.setdefault(sentence, p.id)
    if not sentences:
        return []
    embedder = get_embedder()
    texts = list(sentences)
    scores = np.array(embedder.documents(texts)) @ np.array(embedder.query(question))
    return [Claim(text=texts[i], evidence_ids=[sentences[texts[i]]]) for i in np.argsort(-scores)[:limit]]


# --- Portfolio -------------------------------------------------------------------------------------


def build_portfolio(tickers: list[str], profile: str = "balanced", max_weight: float = 0.35) -> dict:
    names = list(dict.fromkeys(sec.normalise_ticker(t) for t in tickers))
    if not 2 <= len(names) <= 20:
        raise ValueError("Choose between 2 and 20 different tickers")
    if profile not in portfolio.RISK_AVERSION:
        raise ValueError(f"The risk profile must be one of {', '.join(portfolio.RISK_AVERSION)}")
    benchmark = get_settings().benchmark
    # The benchmark may itself be one of the holdings, for example SPY.
    prices = market.prices(list(dict.fromkeys([*names, benchmark])))
    caps = np.array([market.profile(t).get("marketCap") or np.nan for t in names], dtype=float)
    notes = []
    if np.isnan(caps).any():
        notes.append("Some market values are missing, so equal weights stand in for the market portfolio.")
        caps = np.ones(len(names))
    scores = {t: latest_score(t) for t in names}
    missing = [t for t, s in scores.items() if s is None]
    if missing:
        notes.append(f"No research report exists for {', '.join(missing)}, so no view was applied there.")
    try:
        risk_free = macro.snapshot()["DGS3MO"]["value"] / 100
    except (RuntimeError, KeyError):
        risk_free = 0.04
        notes.append("No live Treasury yield was available, so a 4% risk-free rate was assumed.")
    history = prices[names].dropna()
    recent = history.pct_change().dropna().iloc[-504:]
    if len(recent) < 120:
        raise ValueError("These assets share fewer than 120 days of price history")
    allocation = portfolio.allocate(
        recent,
        caps,
        np.array([s[0] if s else 0.0 for s in scores.values()]),
        np.array([s[1] if s else 0.05 for s in scores.values()]),
        profile,
        max_weight,
    )
    try:
        backtest = portfolio.compare(history, prices[benchmark], max_weight, risk_free)
    except ValueError as exc:
        backtest = None
        notes.append(f"{exc}.")
    notes.append(
        "The backtest covers the price-only methods. Research scores are left out because today's scores "
        "were not known in the past. You chose these tickers today, which flatters every method."
    )
    return {
        "profile": profile,
        "max_weight": max_weight,
        "scores": {t: s and s[0] for t, s in scores.items()},
        "allocation": allocation,
        "backtest": backtest,
        "risk_free": risk_free,
        "notes": notes,
    }
