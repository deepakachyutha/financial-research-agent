from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pytest

from finagent.agents import collectors
from finagent.rag import store
from finagent.rag.chunking import OVERLAP_WORDS, TARGET_WORDS, chunk
from finagent.rag.riskdiff import compare_risk_factors
from finagent.sources import sec
from finagent.sources.sec import FilingRef


def test_chunks_respect_size_and_keep_every_sentence():
    sentences = [f"Sentence number {i} explains one detail of the business in plain words." for i in range(120)]
    chunks = chunk([" ".join(sentences)])
    assert all(len(c.split()) <= TARGET_WORDS for c in chunks)
    assert all(any(s in c for c in chunks) for s in sentences)
    shared = set(chunks[0].split(". ")) & set(chunks[1].split(". "))
    assert 0 < sum(len(s.split()) for s in shared) <= OVERLAP_WORDS + 5


def test_a_sentence_longer_than_a_chunk_is_split():
    words = " ".join(f"w{i}" for i in range(TARGET_WORDS * 2 + 10))
    assert " ".join(chunk([words])).split() == words.split()


def _paragraph(topic: str) -> str:
    return f"{topic} could materially harm our results, because {topic} affects customers, suppliers and costs, and we may be unable to respond to {topic} quickly enough to protect our margins in {{year}}."  # noqa: E501


def test_risk_diff_finds_new_and_dropped_risks():
    keep, gone, new = map(
        _paragraph, ("currency movements", "pandemic lockdowns", "generative artificial intelligence")
    )
    diff = compare_risk_factors(
        [keep.format(year=2026), new.format(year=2026)], [keep.format(year=2025), gone.format(year=2025)],
        date(2026, 1, 1), date(2025, 1, 1),
    )  # fmt: skip
    kept = compare_risk_factors([keep.format(year=2026)], [keep.format(year=2025)], date(2026, 1, 1), date(2025, 1, 1))
    assert kept.overall_similarity == pytest.approx(1) and not kept.added
    assert diff.overall_similarity < 1
    assert compare_risk_factors([], [keep], date(2026, 1, 1), date(2025, 1, 1)) is None


def _ref(accession: str, year: int) -> FilingRef:
    return FilingRef(accession, "10-K", date(year, 12, 31), date(year + 1, 2, 1), f"https://example.test/{accession}")


SECTIONS = {
    "Item 1A Risk Factors": ["Our supplier concentration in Taiwan could delay shipments."],
    "Item 7 MD&A": ["Subscription revenue increased because more customers renewed."],
}
SECTIONS_MDA = {"Item 7 MD&A": SECTIONS["Item 7 MD&A"]}


@pytest.mark.db
@pytest.mark.parametrize("mode", ["hybrid", "vector", "lexical"])
def test_search_finds_the_right_section(database, mode):
    store.index_filing("ACME", _ref("a-1", 2024), SECTIONS)
    store.index_filing("ACME", _ref("a-2", 2025), SECTIONS)
    store.index_filing("OTHER", _ref("b-1", 2025), SECTIONS)
    hits = store.search("ACME", "Is there supplier concentration in Taiwan?", k=5, mode=mode)
    assert hits[0].section == "Item 1A Risk Factors"
    assert {(h.ticker, h.period.year) for h in hits} == {("ACME", 2025)}
    old = store.search("ACME", "supplier concentration", k=5, mode=mode, newest_only=False)
    assert {h.period.year for h in old} == {2024, 2025}
    only = store.search("ACME", "supplier revenue", mode=mode, sections=["Item 7 MD&A"])
    assert {h.section for h in only} <= {"Item 7 MD&A"}


@pytest.mark.db
def test_indexing_is_idempotent_even_in_parallel(database):
    with ThreadPoolExecutor(4) as pool:
        added = list(pool.map(lambda _: store.index_filing("ACME", _ref("a-1", 2025), SECTIONS), range(4)))
    assert sorted(added) == [0, 0, 0, 2]
    assert len(store.search("ACME", "supplier customers", k=10)) == 2


@pytest.mark.db
def test_query_without_words_returns_nothing(database):
    store.index_filing("ACME", _ref("a-1", 2025), SECTIONS)
    assert store.search("ACME", "??? !!!", mode="lexical") == []


@pytest.mark.db
def test_filings_agent_searches_the_new_report_and_compares_it_with_the_old(database, monkeypatch, company):
    keep, new = map(_paragraph, ("currency movements", "generative artificial intelligence"))
    texts = {
        "k-25": {"Item 1A Risk Factors": [keep.format(year=2025), new.format(year=2025)], **SECTIONS_MDA},
        "k-24": {"Item 1A Risk Factors": [keep.format(year=2024)], **SECTIONS_MDA},
    }
    refs = {"10-K": [_ref("k-25", 2025), _ref("k-24", 2024)], "10-Q": []}
    monkeypatch.setattr(sec, "list_filings", lambda _, form, limit: refs[form][:limit])
    monkeypatch.setattr(sec, "filing_sections", lambda ref: texts[ref.accession])
    result = collectors.filings_agent(company)
    assert not store.is_indexed("k-24")  # embedding last year's report would only cost time
    assert result["gaps"] == []
    assert result["risk_changes"].previous_period == date(2024, 12, 31)
    by_id = {e.id: e for e in result["evidence"]}
    assert by_id["R1"].url.endswith("k-25") and by_id["R1"].as_of == date(2025, 12, 31)
    assert len(by_id) == len(result["evidence"])


@pytest.mark.db
def test_filings_agent_reports_when_there_is_nothing_to_compare(database, monkeypatch, company):
    monkeypatch.setattr(sec, "list_filings", lambda _, form, limit: [_ref("k-25", 2025)] if form == "10-K" else [])
    monkeypatch.setattr(sec, "filing_sections", lambda _: SECTIONS)
    result = collectors.filings_agent(company)
    assert result["risk_changes"] is None and "could not be compared" in result["gaps"][0]
