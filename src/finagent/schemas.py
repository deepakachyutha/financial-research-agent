"""Typed contracts passed between agents, the API and the dashboard."""

from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """One sourced fact. Agents may only make claims that cite these."""

    id: str
    agent: str
    statement: str
    source: str
    url: str | None = None
    as_of: date | None = None
    signal: float | None = Field(None, ge=-1, le=1, description="Rule-based polarity, -1 bad to +1 good")
    untrusted: bool = Field(False, description="Free text written by third parties, such as news")


class Claim(BaseModel):
    text: str = Field(description="One sentence. Every number must appear in the cited evidence.")
    evidence_ids: list[str] = Field(description="Ids of the evidence items that support the sentence")


class ClaimList(BaseModel):
    claims: list[Claim]


class QueryPlan(BaseModel):
    queries: list[str] = Field(description="Focused search queries to run over the company's SEC filings")


class RejectedClaim(BaseModel):
    claim: Claim
    reasons: list[str]


class Verification(BaseModel):
    checked: int = 0
    passed_first_time: int = 0
    revisions: int = 0
    removed: list[RejectedClaim] = []


class Factor(BaseModel):
    name: str
    score: float = Field(ge=-1, le=1)
    weight: float
    rationale: str


class Score(BaseModel):
    composite: float
    view: Literal["Positive", "Neutral", "Negative", "Insufficient data"]
    coverage: float = Field(description="Share of factor weight for which data was available")
    factors: list[Factor]


class RiskFactorChange(BaseModel):
    kind: Literal["added", "removed"]
    text: str
    similarity: float


class RiskFactorDiff(BaseModel):
    current_period: date
    previous_period: date
    overall_similarity: float
    added: list[RiskFactorChange]
    removed: list[RiskFactorChange]


class ResearchReport(BaseModel):
    ticker: str
    company: str
    sector: str | None = None
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    mode: str = Field(description="Who wrote the text: the model's name, 'rule-based', or both")
    score: Score
    summary: list[Claim]
    bull_case: list[Claim]
    bear_case: list[Claim]
    fundamentals: dict[str, Any] = {}
    valuation: dict[str, Any] | None = None
    market: dict[str, Any] = {}
    macro: dict[str, Any] = {}
    risk_changes: RiskFactorDiff | None = None
    evidence: list[Evidence]
    verification: Verification
    data_gaps: list[str] = []
    disclaimer: str = (
        "Automated research for education and information only. It is not investment advice, "
        "it does not consider your circumstances, and it may contain errors."
    )


class Passage(BaseModel):
    chunk_id: int
    ticker: str
    form: str
    period: date
    section: str
    text: str
    url: str
    score: float


class Answer(BaseModel):
    question: str
    mode: str
    note: str | None = Field(None, description="Why rules answered instead of a language model")
    claims: list[Claim]
    passages: list[Evidence]
    verification: Verification
