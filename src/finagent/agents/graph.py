"""The LangGraph workflow.

resolve ─┬─ fundamentals ─┐
         ├─ filings (RAG) ┤             ┌─ bull ─┐
         ├─ market ───────┼─ valuation ─┤        ├─ summary ─ verify ─┬─ publish
         ├─ macro ────────┤             └─ bear ─┘      ▲             │
         └─ news ─────────┘                          revise ◄── rejected claims
"""

import operator
from collections.abc import Callable
from functools import lru_cache
from typing import Annotated, Any, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ..analysis import scoring, valuation
from ..config import get_settings
from ..schemas import (
    Claim,
    ClaimList,
    Evidence,
    RejectedClaim,
    ResearchReport,
    RiskFactorDiff,
    Score,
    Verification,
)
from ..sources import sec
from . import collectors, llm, verifier

SECTIONS = ("summary", "bull", "bear")
FALLBACK_RISK_FREE = 0.045


def _merge(left: dict, right: dict) -> dict:
    return {**left, **right}


class State(TypedDict, total=False):
    ticker: str
    company: sec.Company
    evidence: Annotated[list[Evidence], operator.add]
    gaps: Annotated[list[str], operator.add]
    llm_sections: Annotated[list[str], operator.add]  # the sections a language model really wrote
    llm_failures: Annotated[list[tuple[str, str]], operator.add]  # (what it was asked for, why it failed)
    fundamentals: dict[str, Any]
    market: dict[str, Any]
    macro: dict[str, Any]
    risk_changes: RiskFactorDiff | None
    valuation: dict[str, Any] | None
    score: Score
    drafts: Annotated[dict[str, list[Claim]], _merge]
    rejected: list[tuple[str, Claim, list[str]]]
    verification: Verification
    report: ResearchReport


def resolve(state: State) -> State:
    return {"company": sec.resolve(state["ticker"])}


def _collector(name: str) -> Callable[[State], State]:
    def node(state: State) -> State:
        try:
            return getattr(collectors, f"{name}_agent")(state["company"])
        except Exception as exc:  # one dead source must not sink the report; it is disclosed instead
            return {"gaps": [f"{name}: {exc}"]}

    return node


def value_and_score(state: State) -> State:
    fund, mkt, macro = state.get("fundamentals") or {}, state.get("market") or {}, state.get("macro") or {}
    gaps, found, value = [], [], None
    if "DGS10" in macro:
        risk_free = macro["DGS10"]["value"] / 100
    else:
        risk_free = FALLBACK_RISK_FREE
        gaps.append(f"valuation: no live Treasury yield, so {FALLBACK_RISK_FREE:.1%} was assumed")
    if mkt:
        mkt = mkt | {"sharpe": (mkt["annual_return"] - risk_free) / mkt["volatility"], "risk_free": risk_free}
    cap = (mkt.get("profile") or {}).get("marketCap")

    def add(statement: str, signal: float | None = None) -> None:
        found.append(
            Evidence(
                id=f"V{len(found) + 1}",
                agent="valuation",
                statement=statement,
                source="Model calculation",
                signal=None if signal is None else collectors.clip(signal),
            )
        )

    if fund and cap:
        table = pd.DataFrame(fund["statements"]).astype(float)
        value = valuation.value_company(table, cap, mkt["beta"], risk_free, get_settings().equity_risk_premium)
    if value:
        up = value["upside"]
        add(
            f"A discounted cash flow model values the equity at {collectors.money(value['fair_value'])}, "
            f"{up:+.0%} relative to its market value of {collectors.money(cap)}, using a "
            f"{value['discount_rate']:.1%} discount rate and {value['growth']:.1%} initial growth.",
            up * 1.5,
        )
        if value["implied_growth"] is not None:
            gap = value["growth"] - value["implied_growth"]
            add(
                f"The market value implies initial free cash flow growth of {value['implied_growth']:.1%}, compared "
                f"with revenue growth of {value['historic_growth']:.1%} a year recently.",
                gap * 4,
            )
    else:
        gaps.append("valuation: a free cash flow model does not suit this company or lacks data, so it was skipped")

    ratios = fund["ratios"][fund["period_end"]] if fund else {}
    score = scoring.composite(
        ratios, fund.get("revenue_cagr_3y"), fund.get("piotroski"), fund.get("altman"), value, mkt or None
    )
    add(
        f"The composite research score is {score.composite:+.2f} on a scale from -1 to +1, a {score.view.lower()} "
        f"view, with {score.coverage:.0%} data coverage."
    )
    return {"evidence": found, "valuation": collectors.clean(value), "score": score, "gaps": gaps, "market": mkt}


# --- Writers ---------------------------------------------------------------------------------------

_TASKS = {
    "bull": "You are the bull analyst. Make the strongest honest case for the company in 3 to 5 claims.",
    "bear": "You are the bear analyst. Make the strongest honest case against the company in 3 to 5 claims, "
    "including risks the filings disclose and what the valuation demands.",
    "summary": "You are the lead analyst. Weigh both cases in 3 to 5 claims: what the business is doing, what "
    "the valuation assumes, the most important risk, and what the composite score says.",
}


def _by_rule(section: str, evidence: list[Evidence]) -> list[Claim]:
    """Without a model, quote the evidence with the strongest rule-based signals."""
    rated = sorted((e for e in evidence if e.signal is not None), key=lambda e: e.signal, reverse=True)
    bull = [e for e in rated if e.signal >= 0.2][:5]
    bear = [e for e in reversed(rated) if e.signal <= -0.2][:5]
    score = [e for e in evidence if e.agent == "valuation"][-1:]
    chosen = {"bull": bull, "bear": bear, "summary": score + bull[:2] + bear[:2]}[section]
    return [Claim(text=e.statement, evidence_ids=[e.id]) for e in chosen]


def _writer(section: str) -> Callable[[State], State]:
    def node(state: State) -> State:
        evidence = state["evidence"]
        if not llm.available():
            return {"drafts": {section: _by_rule(section, evidence)}}
        content = f"Company: {state['company'].name}\n\nEvidence:\n{llm.render(evidence)}"
        if section == "summary":
            for side in ("bull", "bear"):
                case = "\n".join(f"- {c.text} {c.evidence_ids}" for c in state["drafts"].get(side, []))
                content += f"\n\nThe {side} case:\n{case}"
        try:
            claims = llm.structured(ClaimList, _TASKS[section], content).claims
            return {"drafts": {section: claims}, "llm_sections": [section]}
        except Exception as exc:
            return {
                "drafts": {section: _by_rule(section, evidence)},
                "llm_failures": [(section if section == "summary" else f"{section} case", llm.explain(exc))],
            }

    return node


def verify(state: State) -> State:
    stats = state.get("verification")
    drafts, rejected = {}, []
    for section in SECTIONS:
        good, bad = verifier.verify(state["drafts"].get(section, []), state["evidence"])
        drafts[section] = good
        rejected += [(section, claim, reasons) for claim, reasons in bad]
    if stats is None:
        passed = sum(map(len, drafts.values()))
        stats = Verification(checked=passed + len(rejected), passed_first_time=passed)
    return {"drafts": drafts, "rejected": rejected, "verification": stats}


def after_verify(state: State) -> str:
    can_revise = llm.available() and state["verification"].revisions < get_settings().max_revisions
    return "revise" if state["rejected"] and can_revise else "publish"


def revise(state: State) -> State:
    """Give the writer its rejected claims and the reasons, and let it repair or drop them."""
    stats = state["verification"].model_copy(update={"revisions": state["verification"].revisions + 1})
    drafts = {}
    for section in SECTIONS:
        failed = [(c, r) for s, c, r in state["rejected"] if s == section]
        if not failed:
            continue
        listing = "\n".join(f"- {c.text} {c.evidence_ids} REJECTED: {'; '.join(r)}" for c, r in failed)
        try:
            fixed = llm.structured(
                ClaimList,
                "A fact checker rejected these claims. Rewrite each one so that the evidence supports it, or "
                "leave it out if nothing does. Return only the repaired claims.",
                f"Rejected claims:\n{listing}\n\nEvidence:\n{llm.render(state['evidence'])}",
            ).claims[: len(failed)]
        except Exception:
            fixed = [c for c, _ in failed]  # they fail again and are removed when publishing
        drafts[section] = state["drafts"][section] + fixed
    return {"drafts": drafts, "verification": stats}


def _written_by(state: State) -> str:
    """Name the model only for what it wrote: a configured model may still have failed."""
    written = set(state.get("llm_sections") or [])
    if not written:
        return "rule-based"
    if written == set(SECTIONS):
        return llm.mode()
    return f"{llm.mode()} ({', '.join(s for s in SECTIONS if s in written)}) and rules"


def _failure_notes(state: State) -> list[str]:
    parts: dict[str, list[str]] = {}
    for part, reason in state.get("llm_failures") or []:
        parts.setdefault(reason, []).append(part)
    return [f"AI writing: {reason}, so rules produced the {', '.join(p)}." for reason, p in parts.items()]


def publish(state: State) -> State:
    stats = state["verification"].model_copy(
        update={"removed": [RejectedClaim(claim=c, reasons=r) for _, c, r in state["rejected"]]}
    )
    company, drafts = state["company"], state["drafts"]
    report = ResearchReport(
        ticker=company.ticker,
        company=company.name,
        sector=((state.get("market") or {}).get("profile") or {}).get("sector") or company.industry,
        mode=_written_by(state),
        score=state["score"],
        summary=drafts["summary"],
        bull_case=drafts["bull"],
        bear_case=drafts["bear"],
        fundamentals=state.get("fundamentals") or {},
        valuation=state.get("valuation"),
        market=state.get("market") or {},
        macro=state.get("macro") or {},
        risk_changes=state.get("risk_changes"),
        evidence=state["evidence"],
        verification=stats,
        data_gaps=_failure_notes(state) + (state.get("gaps") or []),
    )
    return {"report": report}


COLLECTORS = ("fundamentals", "filings", "market", "macro", "news")


@lru_cache
def build_graph():
    graph = StateGraph(State)
    graph.add_node("resolve", resolve)
    graph.add_edge(START, "resolve")
    for name in COLLECTORS:
        graph.add_node(f"collect_{name}", _collector(name))
        graph.add_edge("resolve", f"collect_{name}")
    graph.add_node("value", value_and_score)
    graph.add_edge([f"collect_{name}" for name in COLLECTORS], "value")
    for section in SECTIONS:
        graph.add_node(f"write_{section}", _writer(section))
    graph.add_edge("value", "write_bull")
    graph.add_edge("value", "write_bear")
    graph.add_edge(["write_bull", "write_bear"], "write_summary")
    graph.add_node("verify", verify)
    graph.add_edge("write_summary", "verify")
    graph.add_node("revise", revise)
    graph.add_node("publish", publish)
    graph.add_conditional_edges("verify", after_verify, ["revise", "publish"])
    graph.add_edge("revise", "verify")
    graph.add_edge("publish", END)
    return graph.compile()
