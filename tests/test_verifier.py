import pytest

from finagent.agents.verifier import check, numbers
from finagent.schemas import Claim, Evidence

EVIDENCE = {
    e.id: e
    for e in [
        Evidence(id="F1", agent="f", source="s", statement="Revenue was $416.16 billion in the fiscal year ended "
                 "2025-09-27, a change of +6.4% from the year before."),
        Evidence(id="F2", agent="f", source="s", statement="Operating margin was 12.0%, a change of -1.5 percentage "
                 "points from 13.5%."),
        Evidence(id="V1", agent="v", source="s", statement="A model values the equity at $2.07 trillion, -59% relative "
                 "to its market value of $5.00 trillion, using 7.7% initial growth."),
        Evidence(id="R1", agent="r", source="s", 
                 statement="We rely on a single supplier in Taiwan for advanced chips."),
    ]
}  # fmt: skip


@pytest.mark.parametrize("text, ids", [
    ("Revenue was $416.16 billion in fiscal 2025.", ["F1"]),
    ("Revenue rose 6.4% to about $416 billion.", ["F1"]),
    ("Revenue reached $416,160 million.", ["F1"]),
    ("Operating margin fell 1.5 percentage points to 12%.", ["F2"]),
    ("Operating margin fell by 150 bps.", ["F2"]),
    ("Revenue grew 6.4% while operating margin fell 1.5 percentage points.", ["F1", "F2"]),
    (EVIDENCE["V1"].statement, ["V1"]),
    ("Chips are at risk because of a single supplier in Taiwan.", ["R1"]),
    ("The 10-K says the company relies on a single supplier in Taiwan.", ["R1"]),
])  # fmt: skip
def test_supported_claims_pass(text, ids):
    assert check(Claim(text=text, evidence_ids=ids), EVIDENCE) == []


@pytest.mark.parametrize("text, ids, reason", [
    ("Revenue was $461.16 billion.", ["F1"], "not in the cited evidence"),
    ("Revenue was $416.16 million.", ["F1"], "not in the cited evidence"),
    ("Revenue rose 6.4 billion.", ["F1"], "not in the cited evidence"),
    ("Revenue rose 7%.", ["F1"], "not in the cited evidence"),
    ("Revenue fell 6.4%.", ["F1"], "contradicts"),
    ("Operating margin rose 1.5 percentage points.", ["F2"], "contradicts"),
    ("Revenue changed by -6.4%.", ["F1"], "contradicts"),
    ("Revenue was $416.16 billion.", ["F2"], "not in the cited evidence"),
    ("Revenue was $416.16 billion.", ["X9"], "does not exist"),
    ("Revenue was strong.", [], "cites no evidence"),
    ("Revenue rose 6.4%, driven by strong demand in Europe.", ["F1"], "does not give this cause"),
    ("Dividends will double next spring.", ["R1"], "subject matter"),
])  # fmt: skip
def test_unsupported_claims_fail(text, ids, reason):
    reasons = check(Claim(text=text, evidence_ids=ids), EVIDENCE)
    assert any(reason in r for r in reasons), reasons


def test_labels_are_not_numbers():
    assert numbers("In the 10-K for 2025, Item 1A, a 10-year note, FY2025, Q3 and 2025-09-27") == []


@pytest.mark.parametrize("text, value, kind", [
    ("$1.5bn", 1.5e9, "plain"), ("-$2.3 billion", -2.3e9, "plain"), ("1,234.5", 1234.5, "plain"),
    ("25 bps", 0.25, "percent"), ("−3.2%", -3.2, "percent"), ("$2,020", 2020, "plain"),
])  # fmt: skip
def test_number_parsing(text, value, kind):
    (n,) = numbers(text)
    assert n.value == pytest.approx(value) and n.kind == kind
