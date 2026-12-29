from datetime import date

import pytest

from finagent.sources import sec

LONG = "The company depends on a small number of suppliers and could face delays in delivery. " * 8


def test_section_body_wins_over_table_of_contents():
    html = f"""<html><body><table><tr><td>Item 1A.</td><td>Risk Factors</td><td>5</td></tr>
    <tr><td>Item 7.</td><td>Management's Discussion</td><td>20</td></tr></table>
    <div><span>Item 1A.</span> <span>Risk Factors</span></div><p>{LONG}</p><p>Second&nbsp;risk. {LONG}</p>
    <div>Item 1B. Unresolved Staff Comments</div><p>None.</p>
    <div>Item 7. Management's Discussion</div><p>Sales rose. {LONG}</p><div>Item 8. Financials</div></body></html>"""
    sections = sec.split_sections(sec.html_to_lines(html), "10-K")
    assert set(sections) == {"Item 1A Risk Factors", "Item 7 MD&A"}
    assert len(sections["Item 1A Risk Factors"]) == 2
    assert sections["Item 1A Risk Factors"][1].startswith("Second risk.")
    assert "None." not in " ".join(sections["Item 1A Risk Factors"])


def test_inline_tags_do_not_split_words_and_hidden_xbrl_is_dropped():
    lines = sec.html_to_lines("<ix:header>secret</ix:header><p>Re<b>ven</b>ue <i>rose</i></p><p>12</p>")
    assert lines == ["Revenue rose"]


def test_document_without_items_is_kept_whole():
    assert list(sec.split_sections(["Some text"], "10-K")) == ["Full document"]


def test_paragraphs_cut_by_a_page_break_are_rejoined():
    html = """<p>Item 1A</p><p>Attackers may exploit a weakness that compromises the safety and</p><p>12</p>
    <p>Acme Inc. | 2026 Form 10-K | 9</p><p>PART I</p><p>Item 1A</p><p>security of a device.</p>
    <p>Products</p><p>iPhone is a line of phones.</p>"""
    lines = sec.html_to_lines(html)
    assert "Attackers may exploit a weakness that compromises the safety and security of a device." in lines
    assert lines[-2:] == ["Products", "iPhone is a line of phones."]


def test_content_outside_the_items_is_not_lost():
    filler = [f"Net interest income discussion, part {i}. {LONG}" for i in range(5)]
    lines = ["Item 1A. Risk Factors", LONG, "Item 7. MD&A", "Refer to pages 48 to 90.", *filler]
    lines.insert(4, "Item 9. Changes in accountants")
    sections = sec.split_sections(lines, "10-K")
    assert set(sections) == {"Item 1A Risk Factors", sec.REST}
    assert set(filler) <= set(sections[sec.REST])


def _row(start, end, val, filed, form="10-K", accn="a"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "accn": accn}


def test_facts_skip_quarters_and_prefer_restated_values():
    payload = {"facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [
            _row("2024-01-01", "2024-12-31", 10, "2025-02-01"),
            _row("2024-01-01", "2024-12-31", 9, "2026-02-01"),  # restated a year later
            _row("2024-10-01", "2024-12-31", 3, "2025-02-01"),  # one quarter
            _row("2025-01-01", "2025-12-31", 12, "2026-02-01"),
            _row("2025-01-01", "2025-12-31", 99, "2026-03-01", form="10-Q"),
        ]}},
        "Revenues": {"units": {"USD": [_row("2025-01-01", "2025-12-31", 100, "2026-02-01")]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
            _row("2025-01-01", "2025-12-31", 80, "2026-02-01")]}},
        "CostOfRevenue": {"units": {"USD": [_row("2025-01-01", "2025-12-31", 60, "2026-02-01")]}},
    }}}  # fmt: skip
    table = sec.parse_financials(payload).table
    assert list(table.columns) == [date(2024, 12, 31), date(2025, 12, 31)]
    assert table.loc["net_income"].tolist() == [9, 12]
    assert table.loc["revenue", date(2025, 12, 31)] == 100  # total, not the contract part
    assert table.loc["gross_profit", date(2025, 12, 31)] == 40


def test_companies_without_xbrl_give_an_empty_table():
    assert sec.parse_financials({}).table.empty


def test_older_index_pages_are_read_when_needed(monkeypatch):
    def page(accession):
        return {"form": ["10-K"], "reportDate": ["2024-12-31"], "filingDate": ["2025-02-01"],
                "accessionNumber": [accession], "primaryDocument": ["x.htm"]}  # fmt: skip

    monkeypatch.setattr(
        sec, "_submissions", lambda _: {"filings": {"recent": page("0-1"), "files": [{"name": "old.json"}]}}
    )
    calls = []
    import json

    monkeypatch.setattr(sec.http, "get", lambda url, **_: calls.append(url) or json.dumps(page("0-2")))
    assert [r.accession for r in sec.list_filings(5, "10-K", 1)] == ["0-1"]
    assert not calls
    assert [r.accession for r in sec.list_filings(5, "10-K", 2)] == ["0-1", "0-2"]


def test_unknown_ticker(monkeypatch):
    monkeypatch.setattr(sec, "_ticker_map", lambda: {})
    with pytest.raises(sec.UnknownTicker):
        sec.resolve("nope")
    assert sec.normalise_ticker(" brk.b ") == "BRK-B"
