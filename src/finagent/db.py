"""PostgreSQL schema. pgvector holds embeddings next to the relational data they belong to."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from functools import lru_cache

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    Computed,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship

from .config import EMBEDDING_DIM, get_settings


class Base(DeclarativeBase):
    pass


class Filing(Base):
    __tablename__ = "filings"
    __table_args__ = (UniqueConstraint("accession", "embedding_model"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    ticker: Mapped[str] = mapped_column(String(12), index=True)
    accession: Mapped[str] = mapped_column(String(25))
    form: Mapped[str] = mapped_column(String(12))
    period: Mapped[date] = mapped_column(Date)
    filed: Mapped[date] = mapped_column(Date)
    url: Mapped[str] = mapped_column(Text)
    # Vectors from different models are not comparable, so each filing records which one it used.
    embedding_model: Mapped[str] = mapped_column(String(80))
    chunks: Mapped[list["Chunk"]] = relationship(back_populates="filing", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        Index("ix_chunks_tsv", "tsv", postgresql_using="gin"),
        Index(
            "ix_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    filing_id: Mapped[int] = mapped_column(ForeignKey("filings.id", ondelete="CASCADE"), index=True)
    section: Mapped[str] = mapped_column(String(80))
    position: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    tsv: Mapped[str] = mapped_column(TSVECTOR, Computed("to_tsvector('english', text)", persisted=True))
    filing: Mapped[Filing] = relationship(back_populates="chunks")


class FinancialFact(Base):
    """Annual figures as reported in XBRL, kept so they can be queried with plain SQL."""

    __tablename__ = "financial_facts"

    ticker: Mapped[str] = mapped_column(String(12), primary_key=True)
    metric: Mapped[str] = mapped_column(String(40), primary_key=True)
    period_end: Mapped[date] = mapped_column(Date, primary_key=True)
    value: Mapped[float] = mapped_column(Float)
    accession: Mapped[str | None] = mapped_column(String(25))


class ResearchRun(Base):
    __tablename__ = "research_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    ticker: Mapped[str] = mapped_column(String(12), index=True)
    status: Mapped[str] = mapped_column(String(12), default="queued")
    steps: Mapped[list] = mapped_column(JSONB, default=list)
    report: Mapped[dict | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


@lru_cache
def get_engine():
    return create_engine(get_settings().database_url, pool_pre_ping=True)


def init_db() -> None:
    with get_engine().begin() as conn:
        # Serialise start-up: CREATE EXTENSION IF NOT EXISTS can still race between processes.
        conn.execute(text("SELECT pg_advisory_xact_lock(727274)"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(conn)


@contextmanager
def session_scope() -> Iterator[Session]:
    with Session(get_engine(), expire_on_commit=False) as session, session.begin():
        yield session
