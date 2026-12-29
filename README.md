# Financial Research Agent

Give it a US ticker. Five data agents read SEC filings, XBRL financials, prices, macro data and news. A bull analyst
and a bear analyst argue the case, and a rule-based fact checker removes any claim its evidence does not support.
You get a sourced report, answers to questions about the filings, and a model portfolio with a walk-forward backtest.

It runs without any paid API key. Adding an OpenAI key replaces the rule-based writer with a language model; the
numbers, the score and the fact checker stay the same.

> For education and research only. This is not investment advice.

![A research report on Apple with a score, a summary, and a source under every claim](docs/images/report.png)

| Six years of reported figures | What changed in the risk factors since last year |
|---|---|
| ![Revenue, cash flow and margin charts](docs/images/financials.png) | ![New paragraphs in this year's 10-K](docs/images/risk-changes.png) |

## Quick start

You need [Docker](https://docs.docker.com/get-docker/) and [uv](https://docs.astral.sh/uv/) (which installs Python 3.12
for you).

```bash
make setup        # installs dependencies and creates .env
```

Open `.env` and set `SEC_USER_AGENT` to your name and email. The SEC refuses clients that do not name a contact.

```bash
make db           # PostgreSQL with pgvector
make api          # REST API on http://localhost:8000/docs
make dashboard    # in a second terminal: http://localhost:8501
```

`make up` runs all three in Docker instead. To use your own PostgreSQL, install pgvector 0.8 or newer and set
`DATABASE_URL`.

The first report for a company takes longer, because its filings are downloaded and embedded. Later ones reuse the index.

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

- US companies that file with the SEC only.
- Yahoo Finance prices are delayed and for personal use. A commercial product needs a licensed feed.
- The cash flow model is not used for banks, insurers or companies with negative free cash flow.
- The score's weights are judgement, not fitted, and it has not been shown to predict returns.
- The backtest uses tickers chosen today, so it carries survivorship and selection bias.
- Research runs live inside the API process, so run one API process. A restart marks active runs as failed.

## Licence

All rights reserved. You may read the code here, but not reuse it without permission. See [LICENSE](LICENSE).
