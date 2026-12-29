"""SEC EDGAR: company lookup, filing text split into sections, and XBRL financial facts."""

import json
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache

import pandas as pd
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from .. import http

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)


class UnknownTicker(ValueError):
    pass


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: int
    name: str
    industry: str | None = None


@dataclass(frozen=True)
class FilingRef:
    accession: str
    form: str
    period: date
    filed: date
    url: str


@dataclass
class Financials:
    """Annual statements: rows are metrics, columns are fiscal period ends (oldest first)."""

    table: pd.DataFrame
    accessions: dict[date, str] = field(default_factory=dict)


@lru_cache
def _ticker_map() -> dict[str, tuple[int, str]]:
    rows = json.loads(http.get("https://www.sec.gov/files/company_tickers.json")).values()
    return {r["ticker"].upper(): (r["cik_str"], r["title"]) for r in rows}


def normalise_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def resolve(ticker: str) -> Company:
    symbol = normalise_ticker(ticker)
    if symbol not in _ticker_map():
        raise UnknownTicker(f"{symbol} is not a company that files with the US SEC")
    cik, name = _ticker_map()[symbol]
    info = _submissions(cik)
    return Company(symbol, cik, info.get("name") or name, info.get("sicDescription") or None)


def _submissions(cik: int) -> dict:
    return json.loads(http.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ttl=6 * 3600))


def filing_index_url(cik: int, accession: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/"


def _filing_tables(cik: int) -> Iterator[dict]:
    """The newest 1,000 or so filings, then the older pages that heavy filers such as banks spill into."""
    filings = _submissions(cik)["filings"]
    yield filings["recent"]
    for page in filings.get("files", []):
        yield json.loads(http.get(f"https://data.sec.gov/submissions/{page['name']}"))


def list_filings(cik: int, form: str, limit: int) -> list[FilingRef]:
    refs: list[FilingRef] = []
    for table in _filing_tables(cik):
        for i, found in enumerate(table["form"]):
            if found != form or not table["reportDate"][i] or not table["primaryDocument"][i]:
                continue
            accession = table["accessionNumber"][i]
            refs.append(
                FilingRef(
                    accession=accession,
                    form=form,
                    period=date.fromisoformat(table["reportDate"][i]),
                    filed=date.fromisoformat(table["filingDate"][i]),
                    url=filing_index_url(cik, accession) + table["primaryDocument"][i],
                )
            )
            if len(refs) == limit:
                return refs
    return refs


# --- Filing text -----------------------------------------------------------------------------------

_BLOCK_TAGS = ["p", "div", "tr", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "table"]
_ITEM = re.compile(r"^\s*item\s+(\d{1,2}[abc]?)\s*[.:\-–—]?\s*(.{0,120})$", re.I)
_SECTIONS = {
    "10-K": {
        "1": "Item 1 Business",
        "1a": "Item 1A Risk Factors",
        "3": "Item 3 Legal Proceedings",
        "7": "Item 7 MD&A",
        "7a": "Item 7A Market Risk",
        "8": "Item 8 Financial Statements",
    },
    "10-Q": {
        "1": "Item 1 Financial Statements",
        "1a": "Item 1A Risk Factors",
        "2": "Item 2 MD&A",
        "3": "Item 3 Market Risk",
    },
}


# Page headers and footers that land in the middle of the text.
_PAGE_FURNITURE = re.compile(
    r"\d{1,3}|table of contents|part\s+[ivx]+\.?|[^|]{2,60}\|\s*(?:20\d\d )?form 10-[kq]\b.{0,20}", re.I
)
_BARE_ITEM = re.compile(r"item\s+\d{1,2}[abc]?\.?", re.I)
REST = "Rest of document"
MIN_COVERAGE = 0.75


def _join_broken(lines: list[str]) -> list[str]:
    """Rejoin paragraphs that a page break cut in two, so that each half is not read as its own paragraph."""
    out: list[str] = []
    for line in lines:
        # "iPhone" also starts in lower case, but it opens a paragraph.
        if line[0].islower() and not line[1:2].isupper():
            back = next((i for i in range(len(out) - 1, -1, -1) if not _BARE_ITEM.fullmatch(out[i])), None)
            if back is not None and len(out[back].split()) >= 6 and out[back][-1] not in ".:;!?”":
                out[back] += " " + line
                continue
        out.append(line)
    return out


def html_to_lines(html: bytes | str) -> list[str]:
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()
    for tag in soup.find_all(["td", "th"]):
        tag.append(" ")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n")
        tag.append("\n")
    raw = soup.get_text().replace("\xa0", " ").replace("\u200b", "")
    lines = (re.sub(r"\s+", " ", line).strip() for line in raw.split("\n"))
    return _join_broken([ln for ln in lines if ln and not _PAGE_FURNITURE.fullmatch(ln)])


def split_sections(lines: list[str], form: str) -> dict[str, list[str]]:
    """Find each item's body.

    A heading appears in the table of contents as well as in the body, so for every item the
    occurrence followed by the most text wins.
    """
    wanted = _SECTIONS.get(form, {})
    marks = [(i, m.group(1).lower()) for i, line in enumerate(lines) if (m := _ITEM.match(line))]
    size = [len(line) for line in lines]
    best: dict[str, tuple[int, int]] = {}
    for n, (start, item) in enumerate(marks):
        if item not in wanted:
            continue
        # "Item 1A (continued)" style repeats must not cut a section short.
        end = next((i for i, other in marks[n + 1 :] if other != item), len(lines))
        name = wanted[item]
        if name not in best or sum(size[start + 1 : end]) > sum(size[slice(*best[name])]):
            best[name] = (start + 1, end)
    spans = {name: span for name, span in best.items() if sum(size[slice(*span)]) > 400}
    if not spans:
        return {"Full document": lines}
    sections = {name: [ln for ln in lines[a:b] if not _BARE_ITEM.fullmatch(ln)] for name, (a, b) in spans.items()}
    # Some filers, such as large banks, put the real content outside the items and only refer to it by page.
    used = {i for a, b in spans.values() for i in range(a, b)}
    if sum(size[i] for i in used) < MIN_COVERAGE * sum(size):
        sections[REST] = [line for i, line in enumerate(lines) if i not in used]
    return sections


def filing_sections(ref: FilingRef) -> dict[str, list[str]]:
    html = http.get(ref.url, ttl=float("inf"))  # a filing never changes once accepted
    return split_sections(html_to_lines(html), ref.form)


# --- XBRL facts ------------------------------------------------------------------------------------

# Companies tag the same line differently, so each metric lists its known tags in order of preference.
_DURATION = {
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
    "gross_profit": ["GrossProfit"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "rnd": ["ResearchAndDevelopmentExpense"],
    "interest_expense": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"],
    "pretax_income": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
    "income_tax": ["IncomeTaxExpenseBenefit"],
    "operating_cash_flow": [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "stock_compensation": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
}
_REVENUE = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "RevenuesNetOfInterestExpense",
]
_INSTANT = {
    "assets": ["Assets"],
    "current_assets": ["AssetsCurrent"],
    "current_liabilities": ["LiabilitiesCurrent"],
    "liabilities": ["Liabilities"],
    "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "short_term_investments": [
        "MarketableSecuritiesCurrent",
        "ShortTermInvestments",
        "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    ],
    "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"],
    "current_debt": ["LongTermDebtCurrent", "DebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"],
    "retained_earnings": ["RetainedEarningsAccumulatedDeficit"],
}


def _annual(facts: dict, tag: str, unit: str, instant: bool) -> dict[date, tuple[float, str]]:
    """Value per fiscal year end, taking the most recently filed figure when one was restated."""
    out: dict[date, tuple[str, float, str]] = {}
    for row in facts.get(tag, {}).get("units", {}).get(unit, []):
        if row["form"] not in ("10-K", "10-K/A"):
            continue
        end = date.fromisoformat(row["end"])
        if not instant:
            days = (end - date.fromisoformat(row["start"])).days
            if not 340 <= days <= 380:  # a 10-K also carries quarterly and multi-year figures
                continue
        if end not in out or row["filed"] >= out[end][0]:
            out[end] = (row["filed"], float(row["val"]), row["accn"])
    return {end: (value, accn) for end, (_, value, accn) in out.items()}


def parse_financials(payload: dict, years: int = 6) -> Financials:
    facts = payload.get("facts", {}).get("us-gaap", {})
    series: dict[str, dict[date, float]] = {}

    def collect(name: str, tags: list[str], unit: str = "USD", instant: bool = False) -> None:
        merged: dict[date, float] = {}
        for tag in tags:
            for end, (value, _) in _annual(facts, tag, unit, instant).items():
                merged.setdefault(end, value)
        series[name] = merged

    # Contract revenue can be a part of total revenue, so the largest reported figure is the total.
    revenue: dict[date, float] = {}
    accessions: dict[date, str] = {}
    for tag in _REVENUE:
        for end, (value, _) in _annual(facts, tag, "USD", False).items():
            revenue[end] = max(value, revenue.get(end, value))
    series["revenue"] = revenue
    for name, tags in _DURATION.items():
        collect(name, tags)
    for name, tags in _INSTANT.items():
        collect(name, tags, instant=True)
    collect("diluted_shares", ["WeightedAverageNumberOfDilutedSharesOutstanding"], unit="shares")
    collect("eps_diluted", ["EarningsPerShareDiluted"], unit="USD/shares")

    # Fiscal year ends are the dates on which a full-year income figure exists.
    ends = sorted(set(series["net_income"]) | set(revenue))[-years:]
    for tag in ["NetIncomeLoss", "ProfitLoss", *_REVENUE]:
        for end, (_, accn) in _annual(facts, tag, "USD", False).items():
            accessions.setdefault(end, accn)
    table = pd.DataFrame({end: {m: values.get(end) for m, values in series.items()} for end in ends})
    table = table.astype(float)
    if not table.empty:
        table.loc["gross_profit"] = table.loc["gross_profit"].fillna(
            table.loc["revenue"] - table.loc["cost_of_revenue"]
        )
        table.loc["liabilities"] = table.loc["liabilities"].fillna(table.loc["assets"] - table.loc["equity"])
    return Financials(table, {e: accessions[e] for e in ends if e in accessions})


def financials(cik: int) -> Financials:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
    return parse_financials(json.loads(http.get(url, ttl=6 * 3600)))
