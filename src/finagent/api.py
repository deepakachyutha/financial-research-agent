"""REST API. Research takes a while, so a request starts a run and the client polls it."""

import secrets
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sqlalchemy import text

from . import __version__, report, service
from .agents import llm
from .config import get_settings
from .db import get_engine, init_db
from .http import SecAccessDenied
from .schemas import Answer, ResearchReport
from .sources import sec

Ticker = Annotated[str, Field(pattern=r"^[A-Za-z][A-Za-z0-9.\-]{0,9}$", examples=["AAPL"])]


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    service.fail_interrupted_runs()
    app.state.pool = ThreadPoolExecutor(max_workers=2)  # each run already fans out to several sources
    yield
    app.state.pool.shutdown(wait=False, cancel_futures=True)


def require_key(given: Annotated[str | None, Depends(APIKeyHeader(name="X-API-Key", auto_error=False))]) -> None:
    expected = get_settings().api_key
    if expected and not secrets.compare_digest((given or "").encode(), expected.get_secret_value().encode()):
        raise HTTPException(401, "Missing or wrong API key")


app = FastAPI(title="Financial Research Agent", version=__version__, lifespan=lifespan)
secured = [Depends(require_key)]


@app.exception_handler(sec.UnknownTicker)
async def unknown_ticker(_: Request, exc: sec.UnknownTicker) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, 404)


@app.exception_handler(SecAccessDenied)
async def sec_denied(_: Request, exc: SecAccessDenied) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, 503)


class ResearchRequest(BaseModel):
    ticker: Ticker


class AskRequest(BaseModel):
    ticker: Ticker
    question: str = Field(min_length=5, max_length=500)


class PortfolioRequest(BaseModel):
    tickers: list[Ticker] = Field(min_length=2, max_length=20)
    profile: Literal["conservative", "balanced", "growth"] = "balanced"
    max_weight: float = Field(0.35, gt=0, le=1)


@app.get("/health")
def health() -> dict:
    with get_engine().connect() as conn:
        conn.execute(text("SELECT 1"))
    return {"status": "ok", "version": __version__, "writer": llm.mode()}


@app.post("/research", status_code=202, dependencies=secured)
def start_research(body: ResearchRequest, request: Request) -> dict:
    sec.resolve(body.ticker)  # reject unknown tickers now, not after the run has started
    run_id = service.create_run(body.ticker)
    request.app.state.pool.submit(service.execute_run, run_id)
    return {"id": run_id, "status": "queued"}


@app.get("/research", dependencies=secured)
def list_research() -> list[dict]:
    return service.list_runs()


@app.get("/research/{run_id}", dependencies=secured)
def get_research(run_id: str) -> dict:
    run = service.get_run(run_id)
    if run is None:
        raise HTTPException(404, "No such research run")
    return {
        "id": run.id,
        "ticker": run.ticker,
        "status": run.status,
        "steps": run.steps,
        "error": run.error,
        "created_at": run.created_at,
        "finished_at": run.finished_at,
        "report": run.report,
    }


@app.get("/research/{run_id}/markdown", dependencies=secured)
def get_markdown(run_id: str) -> Response:
    run = service.get_run(run_id)
    if run is None or run.report is None:
        raise HTTPException(404, "No finished report with this id")
    return Response(report.to_markdown(ResearchReport.model_validate(run.report)), media_type="text/markdown")


@app.post("/ask", dependencies=secured)
def ask(body: AskRequest) -> Answer:
    return service.ask(body.ticker, body.question)


@app.post("/portfolio", dependencies=secured)
def build_portfolio(body: PortfolioRequest) -> dict:
    try:
        return service.build_portfolio(body.tickers, body.profile, body.max_weight)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except RuntimeError as exc:  # the market data source is unavailable or does not know a ticker
        raise HTTPException(502, str(exc)) from exc
