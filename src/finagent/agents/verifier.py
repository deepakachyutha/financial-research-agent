"""Rule-based fact checker. It decides whether a claim may appear in a report, without using an LLM.

A claim passes when it cites evidence that exists, every number in it appears in that evidence (allowing
for rounding), its direction words do not contradict the evidence, any cause it gives is in the evidence, and
it is about the same subject. It cannot tell when two genuine figures from one source are mixed up.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass

from ..schemas import Claim, Evidence

_SCALE = {
    "trillion": 1e12,
    "tn": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
_NUMBER = re.compile(
    r"(?<![\w.])(?P<sign>[-+−–]?)(?P<currency>[$€£]?)(?P<sign2>[-−]?)(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<unit>%|percent\b|percentage points?\b|pp\b|bps\b|basis points\b|trillion\b|billion\b|million\b"
    r"|thousand\b|tn\b|bn\b|mn\b|[TBMK]\b)?",
    re.I,
)
# Labels that contain digits but state no quantity: form names, item numbers, dates and spans of time.
_LABELS = re.compile(
    r"\b10-?[KQ]\b|\b8-?K\b|\bitem\s+\d+[abc]?\b|\b(?:19|20)\d{2}-\d{2}-\d{2}\b|\bQ[1-4]\b|\bFY\s?\d{2,4}\b"
    r"|\b\d+[- ](?:day|week|month|quarter|year)s?\b"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2}(?:,\s*\d{4})?\b",
    re.I,
)
_UP = re.compile(
    r"\b(grew|grow|growth|grows|growing|rose|rise|rises|rising|increas\w+|gain\w*|expand\w*|higher"
    r"|climb\w*|up|improv\w+|accelerat\w+)\b",
    re.I,
)
_DOWN = re.compile(
    r"\b(fell|fall|falls|falling|declin\w+|decreas\w+|drop\w*|shrank|shrink\w*|contract(?:ed|ion|ing)"
    r"|lower|down|lost|loss|losses|deteriorat\w+|slump\w*)\b",
    re.I,
)
_CLAUSE = re.compile(r"[,;:](?!\d)\s*|\s+(?:while|whereas|but|although|though)\s+", re.I)
# Models like to add a plausible reason that no source gives, so a stated cause needs its own support.
_CAUSE = re.compile(
    r"\b(?:driven by|because(?: of)?|due to|thanks to|owing to|as a result of|caused by|led by|helped by|boosted by"
    r"|hurt by|attributable to|reflecting|stemming from)\b(?P<cause>[^.;]*)",
    re.I,
)
_STOP = set(
    "the a an and or of to in on for with by from at as is are was were be been that this it its their "
    "has have had which while than over under into about company year per".split()
)


@dataclass(frozen=True)
class Number:
    value: float
    kind: str  # "percent" or "plain"
    signed: bool
    tolerance: float


def numbers(text: str) -> list[Number]:
    found = []
    for m in _NUMBER.finditer(_LABELS.sub(" ", text)):
        digits = m["digits"].replace(",", "")
        value = float(digits)
        unit = (m["unit"] or "").lower()
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        # A bare four-digit year is a label too, though "$2,020" and "2020%" are quantities.
        if not unit and not m["currency"] and "," not in m["digits"] and not decimals and 1990 <= value <= 2100:
            continue
        step = 0.5 * 10**-decimals  # half of the last digit shown, which is what rounding allows
        kind = "plain"
        if unit in ("%", "percent", "pp") or unit.startswith("percentage"):
            kind = "percent"
        elif unit in ("bps", "basis points"):
            kind, value, step = "percent", value / 100, step / 100
        elif unit:
            value, step = value * _SCALE[unit], step * _SCALE[unit]
        negative = m["sign"] in ("-", "−", "–") or bool(m["sign2"])
        found.append(Number(-value if negative else value, kind, bool(m["sign"] or m["sign2"]), step))
    return found


def _matches(claimed: Number, known: Number) -> bool:
    if claimed.kind != known.kind:
        return False
    # The coarser of the two roundings decides: "$416 billion" is a fair way to write $416.16 billion.
    slack = max(claimed.tolerance, known.tolerance) * 1.001
    # Do not let heavy rounding hide an error: 0.4 must not pass as 0.
    slack = min(slack, 0.05 * max(abs(known.value), abs(claimed.value))) if known.value else slack
    return abs(abs(claimed.value) - abs(known.value)) <= slack


def _words(text: str) -> set[str]:
    return {w[:6] for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in _STOP}


def check(claim: Claim, evidence: dict[str, Evidence]) -> list[str]:
    """Reasons the claim must not be published; an empty list means it passed."""
    if not claim.evidence_ids:
        return ["cites no evidence"]
    unknown = [i for i in claim.evidence_ids if i not in evidence]
    if unknown:
        return [f"cites evidence that does not exist: {', '.join(unknown)}"]
    cited = [evidence[i] for i in claim.evidence_ids]
    reasons = []
    known = [n for e in cited for n in numbers(e.statement)]
    # Direction words are read clause by clause: "growth" in one clause says nothing about a fall in another.
    for clause in _CLAUSE.split(claim.text):
        up, down = bool(_UP.search(clause)), bool(_DOWN.search(clause))
        for number in numbers(clause):
            shown = f"{number.value:g}{'%' if number.kind == 'percent' else ''}"
            matches = [k for k in known if _matches(number, k)]
            if not matches:
                reasons.append(f"the number {shown} is not in the cited evidence")
                continue
            signs = {m.value < 0 for m in matches if m.signed}
            if len(signs) != 1:  # the evidence states no direction, or states both
                continue
            negative = signs.pop()
            if number.signed:
                wrong = (number.value < 0) != negative
            else:  # mixed wording is ambiguous, so it is not judged
                wrong = up != down and up == negative
            if wrong:
                reasons.append(f"the direction stated for {shown} contradicts the evidence")
    subject = _words(claim.text)
    support = set().union(*(_words(e.statement) for e in cited))
    if subject and len(subject & support) / len(subject) < 0.2:
        reasons.append("the claim shares almost no subject matter with the cited evidence")
    for m in _CAUSE.finditer(claim.text):
        cause = _words(m["cause"])
        if cause and len(cause & support) / len(cause) < 0.5:
            reasons.append(f"the cited evidence does not give this cause: {m[0].strip()}")
    return reasons


def verify(claims: Iterable[Claim], evidence: Iterable[Evidence]) -> tuple[list[Claim], list[tuple[Claim, list[str]]]]:
    index = {e.id: e for e in evidence}
    good, bad = [], []
    for claim in claims:
        reasons = check(claim, index)
        bad.append((claim, reasons)) if reasons else good.append(claim)
    return good, bad
