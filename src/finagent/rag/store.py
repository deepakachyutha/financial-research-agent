"""Filing index: ingestion, and retrieval by vector, full-text or hybrid search."""

from collections.abc import Sequence
from typing import Literal

from sqlalchemy import Select, Text, delete, func, select, text
from sqlalchemy.exc import IntegrityError

from ..db import Chunk, Filing, session_scope
from ..schemas import Passage
from ..sources import sec
from .chunking import chunk
from .embeddings import get_embedder

Mode = Literal["hybrid", "vector", "lexical"]
RRF_K = 60  # standard constant from Cormack et al. (2009)


def is_indexed(accession: str) -> bool:
    query = select(Filing.id).where(Filing.accession == accession, Filing.embedding_model == get_embedder().name)
    with session_scope() as session:
        return session.scalar(query) is not None


def index_filing(ticker: str, ref: sec.FilingRef, sections: dict[str, list[str]]) -> int:
    """Embed and store one filing. Returns the number of passages, or 0 if it was already indexed."""
    if is_indexed(ref.accession):
        return 0
    embedder = get_embedder()
    rows = [(name, i, body) for name, lines in sections.items() for i, body in enumerate(chunk(lines))]
    # The header tells the embedding which company, year and section a passage belongs to.
    vectors = embedder.documents([f"{ticker} {ref.form} {ref.period.year}, {name}. {body}" for name, _, body in rows])
    filing = Filing(
        ticker=ticker,
        accession=ref.accession,
        form=ref.form,
        period=ref.period,
        filed=ref.filed,
        url=ref.url,
        embedding_model=embedder.name,
        chunks=[
            Chunk(section=name, position=i, text=body, embedding=vector)
            for (name, i, body), vector in zip(rows, vectors, strict=True)
        ],
    )
    try:
        with session_scope() as session:
            session.add(filing)
    except IntegrityError:
        return 0  # another worker stored the same filing first
    return len(rows)


def remove_ticker(ticker: str) -> None:
    with session_scope() as session:
        session.execute(delete(Filing).where(Filing.ticker == ticker))


def _scoped(
    columns: Sequence, ticker: str, forms: Sequence[str] | None, sections: Sequence[str] | None, newest_only: bool
) -> Select:
    model = get_embedder().name
    query = select(*columns).join(Filing).where(Filing.ticker == ticker, Filing.embedding_model == model)
    if forms:
        query = query.where(Filing.form.in_(forms))
    if sections:
        query = query.where(Chunk.section.in_(sections))
    if newest_only:
        # Without this, last year's near-identical text would crowd out the current filing.
        newest = (
            select(Filing.form, func.max(Filing.period).label("period"))
            .where(Filing.ticker == ticker, Filing.embedding_model == model)
            .group_by(Filing.form)
            .subquery()
        )
        query = query.join(newest, (Filing.form == newest.c.form) & (Filing.period == newest.c.period))
    return query


def search(
    ticker: str,
    question: str,
    k: int = 6,
    mode: Mode = "vector",
    forms: Sequence[str] | None = None,
    sections: Sequence[str] | None = None,
    newest_only: bool = True,
    pool: int = 40,
) -> list[Passage]:
    """Find passages by meaning (vector), by shared words (lexical), or by fusing both rankings (hybrid).

    Vector is the default because hybrid search did not beat it in docs/EVALUATION.md.
    """
    scope = (ticker, forms, sections, newest_only)
    rankings: list[list[int]] = []
    with session_scope() as session:
        if mode in ("hybrid", "vector"):
            # Keep scanning the HNSW graph until enough rows survive the company filter.
            session.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
            distance = Chunk.embedding.cosine_distance(get_embedder().query(question))
            rankings.append(list(session.scalars(_scoped([Chunk.id], *scope).order_by(distance).limit(pool))))
        if mode in ("hybrid", "lexical"):
            # plainto_tsquery joins words with AND, which a full question never satisfies: use OR.
            words = session.scalar(select(func.plainto_tsquery("english", question).cast(Text)))
            if words:
                tsquery = func.to_tsquery("english", words.replace("&", "|"))
                ranked = (
                    _scoped([Chunk.id], *scope)
                    .where(Chunk.tsv.op("@@")(tsquery))
                    .order_by(func.ts_rank_cd(Chunk.tsv, tsquery, 1).desc(), Chunk.id)
                    .limit(pool)
                )
                rankings.append(list(session.scalars(ranked)))
        scores: dict[int, float] = {}
        for ranking in rankings:
            for rank, chunk_id in enumerate(ranking, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
        top = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        rows = {c.id: (c, f) for c, f in session.execute(select(Chunk, Filing).join(Filing).where(Chunk.id.in_(top)))}
        return [
            Passage(
                chunk_id=i,
                ticker=f.ticker,
                form=f.form,
                period=f.period,
                section=c.section,
                text=c.text,
                url=f.url,
                score=round(scores[i], 5),
            )
            for i in top
            for c, f in [rows[i]]
        ]


def ensure_indexed(company: sec.Company, annual: int = 1, quarterly: int = 1) -> list[sec.FilingRef]:
    """Index the newest filings that are not stored yet, and return what is available."""
    refs = sec.list_filings(company.cik, "10-K", annual) + sec.list_filings(company.cik, "10-Q", quarterly)
    for ref in refs:
        if not is_indexed(ref.accession):
            index_filing(company.ticker, ref, sec.filing_sections(ref))
    return refs
