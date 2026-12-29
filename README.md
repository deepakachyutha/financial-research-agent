# Financial Research Agent

[![CI](https://github.com/deepakachyutha/financial-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/deepakachyutha/financial-research-agent/actions/workflows/ci.yml)

A multi-agent equity research system in which **language models may argue but not assert**: every sentence in a report
must cite evidence, and a rule-based checker removes the ones its evidence does not support.

Give it a US ticker. Five data agents read SEC filings, XBRL financials, prices, macro data and news, then a bull analyst
and a bear analyst argue the case. You get a sourced report, cited answers to questions about the filings, and a model
portfolio with a walk-forward backtest.

![A research report on Apple with a score, a summary, and a source under every claim](docs/images/report.png)

> For education and research only. This is not investment advice.

## Results

Measured on live data in December 2026. [The evaluation](docs/EVALUATION.md) has the method, intervals and limits.

| Question | Result |
|---|---|
| Does the checker accept true claims? | 146 of 146 faithful paraphrases, across 10 companies |
| Does it catch wrong numbers, directions and citations? | 98% to 100%, depending on the error type |
| What does it miss? | Causes invented in wording it has no rule for, and two true figures swapped: 0% caught |
| Does search find the right passage? | In the top five for 95% of 20 questions, against 26% by chance |
| Is hybrid search better than vector search? | No, so the simpler vector search is the default |

## How it works

```mermaid
flowchart LR
  T[Ticker] --> F[Fundamentals] & D[Filings RAG] & M[Market] & E[Macro] & N[News]
  F & D & M & E & N --> V[Valuation and score]
  V --> B[Bull analyst] & R[Bear analyst] --> L[Lead analyst] --> C{Fact checker}
  C -- rejected --> X[Revise] --> C
  C -- supported --> P[Report]
```

Code calculates every number, and the language model only chooses and explains. The system also runs without a model: rules
then write the report from the same evidence, and the report says so.

| Area | Built with |
|---|---|
| Agents | LangGraph, LangChain, OpenAI structured outputs, MCP |
| Retrieval | bge-small embeddings (ONNX), PostgreSQL with pgvector |
| Analysis | pandas, NumPy, SciPy, scikit-learn, QuantStats |
| Serving | FastAPI, SQLAlchemy, Pydantic, Streamlit, Plotly |
| Quality | pytest, Ruff, Docker, GitHub Actions |

| Six years of reported figures | What changed in the risk factors since last year |
|---|---|
| ![Revenue, cash flow and margin charts](docs/images/financials.png) | ![New paragraphs in this year's 10-K](docs/images/risk-changes.png) |

## Project layout

```text
src/finagent/
  sources/    clients for SEC EDGAR, Yahoo Finance, FRED and news
  rag/        chunking, embeddings, vector search, risk factor comparison
  analysis/   ratios, valuation, risk, scoring, portfolio construction
  agents/     data agents, LangGraph workflow, fact checker, model access
  service.py  shared by api.py, mcp_server.py and cli.py
app/          Streamlit dashboard, which only talks to the API
eval/         experiments behind the results above
tests/        run without the network
docs/         architecture and evaluation
```

## Quick start

You need [Docker](https://docs.docker.com/get-docker/).

```bash
cp .env.example .env      # then set SEC_USER_AGENT to your name and email
docker compose up --build
```

Open the dashboard on http://localhost:8501. The API documentation is on http://localhost:8000/docs.

The SEC refuses clients that do not name a contact, so company lookups fail until `SEC_USER_AGENT` is set. The first report
for a company takes longer, because its filings are downloaded and embedded. Later ones reuse the index.

### Run it without containers

This suits development. It needs [uv](https://docs.astral.sh/uv/), which also installs Python 3.12.

```bash
make setup        # installs dependencies and creates .env
make db           # PostgreSQL with pgvector, in Docker
make api
make dashboard    # in a second terminal
```

To use your own PostgreSQL, install pgvector 0.8 or newer and set `DATABASE_URL`.

## Other ways to use it

```bash
uv run finagent research AAPL --out aapl.md
uv run finagent ask NVDA "How do export controls affect sales?"
uv run finagent portfolio AAPL MSFT JPM KO --profile conservative
uv run finagent mcp          # MCP server for Claude Desktop, IDEs and other clients
```

| Endpoint | Purpose |
|---|---|
| `POST /research` | Start a report and get its id |
| `GET /research/{id}` | Progress, then the full report as JSON |
| `GET /research/{id}/markdown` | The report as Markdown |
| `POST /ask` | A cited answer from the newest 10-K and 10-Q |
| `POST /portfolio` | Model portfolio and backtest |

Set `API_KEY` before you expose the API. Clients then send it as `X-API-Key`.

## Tests and evaluation

```bash
TEST_DATABASE_URL=postgresql+psycopg://finagent:finagent@localhost:5432/finagent_test make test
make eval
```

Create the `finagent_test` database first: the tests empty it. Without `TEST_DATABASE_URL`, database tests are skipped.
Tests never use the network.

## Documentation

- [Architecture](docs/ARCHITECTURE.md): how it works, why it is built this way, and the papers behind it
- [Evaluation](docs/EVALUATION.md): what was measured, including what fails

## Limits to know about

- The language model writer has only been tested with stand-in replies, not yet with real OpenAI output.
- US companies that file with the SEC only.
- Yahoo Finance prices are delayed and for personal use. A commercial product needs a licensed feed.
- The cash flow model is not used for banks, insurers or companies with negative free cash flow.
- The score's weights are judgement, not fitted, and it has not been shown to predict returns.
- The backtest uses tickers chosen today, so it carries survivorship and selection bias.
- Research runs live inside the API process, so run one API process. A restart marks active runs as failed.

## Licence

All rights reserved. You may read the code here, but not reuse it without permission. See [LICENSE](LICENSE).
