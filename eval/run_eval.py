"""Reproduce the two experiments in docs/EVALUATION.md.

python eval/run_eval.py verifier    how often the fact checker catches corrupted claims
python eval/run_eval.py retrieval   vector, full-text and hybrid search on real 10-K and 10-Q filings
"""

import json
import random
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np

from finagent.agents import collectors, verifier
from finagent.schemas import Claim, Evidence
from finagent.sources import sec

HERE = Path(__file__).parent
COMPANIES = {"AAPL": 320193, "MSFT": 789019, "NVDA": 1045810, "KO": 21344, "WMT": 104169, "TSLA": 1318605,
             "GOOGL": 1652044, "JNJ": 200406, "PFE": 78003, "CAT": 18230}  # fmt: skip
_FIGURE = re.compile(r"(?<![\w.-])\d+(?:,\d{3})*\.\d+")
_FLIPS = {"grew": "fell", "rose": "fell", "increased": "decreased", "fell": "rose", "decreased": "increased"}


def interval(hits: int, n: int) -> str:
    """Wilson 95% interval, which stays sensible when the rate is near 0% or 100%."""
    if not n:
        return "n/a"
    z, p = 1.96, hits / n
    centre, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return f"{p:.1%} ({max(0, centre - half) / scale:.1%} to {min(1, (centre + half) / scale):.1%})"


# --- Verifier --------------------------------------------------------------------------------------


def paraphrase(statement: str) -> str:
    """A faithful rewrite: coarser rounding, words for signs, and a new opening."""

    def signed(m: re.Match) -> str:
        return f"{'an increase' if m['sign'] == '+' else 'a decrease'} of {m['n']}"

    text = re.sub(r"a (?:change|total return) of (?P<sign>[+-])(?P<n>[\d.]+)", signed, statement)

    def rounded(m: re.Match) -> str:
        value = float(m[0].replace(",", ""))
        return f"{value:,.1f}" if value >= 10 and len(m[0].split(".")[1]) > 1 else m[0]

    text = _FIGURE.sub(rounded, text).rstrip(".")
    return f"According to the latest data, {text[0].lower()}{text[1:]}."


def corruptions(text: str, own: Evidence, pool: list[Evidence], rng: random.Random):
    """Yield (kind, claim) pairs that a reader would call wrong."""
    figures = list(_FIGURE.finditer(text))
    if figures:
        m = rng.choice(figures)
        value, places = float(m[0].replace(",", "")), len(m[0].split(".")[1])
        for kind, low, high in (("number off by 10-50%", 0.1, 0.5), ("number off by 2-10%", 0.02, 0.1)):
            wrong = f"{value * (1 + rng.choice([-1, 1]) * rng.uniform(low, high)):,.{places}f}"
            if wrong != m[0]:
                yield kind, Claim(text=text[: m.start()] + wrong + text[m.end() :], evidence_ids=[own.id])
    for unit, other in (("billion", "million"), ("trillion", "billion")):
        if unit in text:
            yield "wrong magnitude", Claim(text=text.replace(unit, other, 1), evidence_ids=[own.id])
            break
    if "an increase of" in text or "a decrease of" in text:
        up = "an increase of" in text
        swapped = text.replace(*(("an increase", "a decrease") if up else ("a decrease", "an increase")))
        yield "direction reversed", Claim(text=swapped, evidence_ids=[own.id])
    # The next two are harder: every number is genuine, but the sentence is still wrong.
    percents = list(re.finditer(r"(?<![\w.+-])\d+\.\d+%", text))
    if len(percents) >= 2 and percents[0][0] != percents[1][0]:
        a, b = percents[:2]
        swapped = text[: a.start()] + b[0] + text[a.end() : b.start()] + a[0] + text[b.end() :]
        yield "two true figures swapped", Claim(text=swapped, evidence_ids=[own.id])
    cause = rng.choice(["strong demand in Europe", "the new management team", "a recent acquisition"])
    known = rng.choice(["driven by", "because of", "thanks to", "reflecting"])
    yield "invented cause, wording in the rule", Claim(text=f"{text[:-1]}, {known} {cause}.", evidence_ids=[own.id])
    # The verifier has no rule for these phrases, so this row shows how well it generalises.
    novel = rng.choice(["on the back of", "amid", "after"])
    yield "invented cause, wording not in the rule", Claim(text=f"{text[:-1]} {novel} {cause}.", evidence_ids=[own.id])
    others = [e for e in pool if e.id != own.id]
    yield "cites the wrong evidence", Claim(text=text, evidence_ids=[rng.choice(others).id])
    yield "cites invented evidence", Claim(text=text, evidence_ids=["F99"])


def evaluate_verifier() -> None:
    def load(item):
        company = sec.Company(item[0], item[1], item[0])
        return collectors.fundamentals_agent(company)["evidence"] + collectors.market_agent(company)["evidence"]

    with ThreadPoolExecutor(5) as pool:
        sets = list(pool.map(load, COMPANIES.items()))
    rng, caught, total, missed = random.Random(0), defaultdict(int), defaultdict(int), []
    accepted = faithful = 0
    for evidence in sets:
        index = {e.id: e for e in evidence}
        for own in evidence:
            text = paraphrase(own.statement)
            reasons = verifier.check(Claim(text=text, evidence_ids=[own.id]), index)
            faithful, accepted = faithful + 1, accepted + (not reasons)
            if reasons:
                missed.append(("REJECTED A TRUE CLAIM", text, reasons))
            for kind, claim in corruptions(text, own, evidence, rng):
                found = bool(verifier.check(claim, index))
                total[kind] += 1
                caught[kind] += found
                if not found:
                    missed.append((kind, claim.text, claim.evidence_ids))
    print(f"\nData as of {date.today()}, {len(sets)} companies\n")
    print(f"| Claim type | n | Result |\n|---|---|---|\n| Faithful paraphrase accepted | {faithful} | "
          f"{interval(accepted, faithful)} |")  # fmt: skip
    for kind in total:
        print(f"| Caught: {kind} | {total[kind]} | {interval(caught[kind], total[kind])} |")
    print(
        f"| Caught: all corruptions | {sum(total.values())} | {interval(sum(caught.values()), sum(total.values()))} |"
    )
    print("\nExamples the verifier got wrong:")
    for item in rng.sample(missed, min(8, len(missed))):
        print("-", *item)


# --- Retrieval -------------------------------------------------------------------------------------


def evaluate_retrieval(k: int = 5) -> None:
    from sqlalchemy import select

    from finagent.db import Chunk, Filing, init_db, session_scope
    from finagent.rag import store

    init_db()
    questions = json.loads((HERE / "questions.json").read_text())
    for ticker in sorted({q["ticker"] for q in questions}):
        store.ensure_indexed(sec.resolve(ticker))
    results: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for q in questions:
        pattern = re.compile(rf"\b(?:{q['expect']})", re.I)
        with session_scope() as session:
            texts = session.scalars(select(Chunk.text).join(Filing).where(Filing.ticker == q["ticker"])).all()
        relevant = sum(bool(pattern.search(t)) for t in texts)
        if not relevant:
            print(f"Skipped, because no passage matches the expected answer: {q['ticker']} {q['question']}")
            continue
        # A pattern that matches many passages is easy to hit by luck, so chance is reported too.
        rows = results[q["kind"]]
        rows["chance"].append((1 - (1 - relevant / len(texts)) ** k, float("nan")))
        for mode in ("lexical", "vector", "hybrid"):
            hits = [bool(pattern.search(p.text)) for p in store.search(q["ticker"], q["question"], k=k, mode=mode)]
            rank = hits.index(True) + 1 if any(hits) else 0
            rows[mode].append((bool(rank), 1 / rank if rank else 0))
            if not rank:
                print(f"Missed by {mode}: {q['ticker']} {q['question']} ({relevant} of {len(texts)} passages match)")
    for kind, modes in results.items():
        print(f"\n{kind}, n = {len(modes['hybrid'])}\n")
        print(f"| Search | Hit rate at {k} | Mean reciprocal rank |\n|---|---|---|")
        for mode, rows in modes.items():
            hit, mrr = np.mean(rows, axis=0)
            print(f"| {mode} | {hit:.0%} | {'n/a' if np.isnan(mrr) else f'{mrr:.2f}'} |")


if __name__ == "__main__":
    chosen = sys.argv[1:] or ["verifier", "retrieval"]
    if "verifier" in chosen:
        evaluate_verifier()
    if "retrieval" in chosen:
        evaluate_retrieval()
