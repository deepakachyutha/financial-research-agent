# Architecture

```mermaid
flowchart LR
  UI[Streamlit dashboard] --> API[FastAPI]
  CLI --> S[Service layer]
  MCP[MCP server] --> S
  API --> S
  S --> G
  subgraph G[LangGraph workflow]
    R[Resolve ticker] --> F[Fundamentals] & D[Filings RAG] & M[Market] & E[Macro] & N[News]
    F & D & M & E & N --> V[Valuation and score]
    V --> BU[Bull analyst] & BE[Bear analyst]
    BU & BE --> L[Lead analyst] --> C{Fact checker}
    C -- rejected --> X[Revise] --> C
    C -- supported --> P[Publish]
  end
  F & D --> SEC[(SEC EDGAR)]
  M --> Y[(Yahoo Finance)]
  E --> FR[(FRED)]
  N --> T[(Tavily or Yahoo)]
  D <--> PG[(PostgreSQL + pgvector)]
  S --> PG
```

## The central idea: evidence in, claims out

Agents exchange two types, defined in `schemas.py`:

- **Evidence**: one sourced statement with an id, a link and a date. Only data agents and the valuation step create it.
- **Claim**: one sentence plus the ids of the evidence behind it. Writers may only produce claims.

The language model therefore never fetches a figure, calculates one or decides the score. It chooses and explains.
Everything it writes passes through `agents/verifier.py`, which uses no model, so the checker cannot be talked round by
the same mistake that fooled the writer.

## What each part does

| Part | File | Method |
|---|---|---|
| Fundamentals | `sources/sec.py`, `analysis/fundamentals.py` | XBRL annual facts, ratios, Piotroski F-score, Altman Z'' |
| Filings RAG | `rag/` | Section-aware chunks, bge-small or OpenAI embeddings, vector search |
| Risk factor changes | `rag/riskdiff.py` | TF-IDF similarity between this year's and last year's Item 1A |
| Market | `analysis/risk.py` | Volatility, beta, drawdown, VaR and CVaR against SPY |
| Valuation | `analysis/valuation.py` | Ten-year DCF, sensitivity grid, and the growth the price implies |
| Score | `analysis/scoring.py` | Five weighted factors with fixed, documented scales |
| Portfolio | `analysis/portfolio.py` | Ledoit-Wolf covariance, Black-Litterman, walk-forward backtest |

### Retrieval

Each filing is split by item, then into passages of up to 220 words that overlap by whole sentences. Some filers, such as
JPMorgan, put most of the content outside the numbered items and refer to it by page, so when the items cover less than
75% of a filing the rest is indexed too. Passages are found by cosine distance on an HNSW index. By default only the
newest filing of each form is embedded and searched, because companies repeat most text each year and old copies crowd
out new ones.

Two other modes exist for comparison: PostgreSQL full text, and a hybrid that merges both rankings with reciprocal rank
fusion. Hybrid was the original default. It did not beat plain vector search in [the evaluation](EVALUATION.md), so the
simpler method replaced it.

### Fact checker

A claim is published only if:

1. every evidence id it cites exists;
2. every number in it appears in the cited evidence, with the same unit and scale, allowing for rounding;
3. its direction words agree with the sign in the evidence;
4. a cause it gives ("driven by", "because of") is in the evidence;
5. it shares subject matter with the evidence.

Rejected claims return to the writer with the reasons, at most twice. What still fails is removed and listed in the report.

### Portfolio

Market values give equilibrium returns. Research scores enter Black-Litterman as views, and less data coverage means less
weight on the view. The backtest is separate and covers price-only methods, because today's scores were not known in the
past. Weights use data up to each month's last close and apply from the next day; a test changes future prices and
confirms that earlier results stay identical.

## Decisions

| Decision | Alternative | Reason |
|---|---|---|
| XBRL from the SEC for financials | yfinance statements | The primary source, with a filing to link to |
| Rule-based verifier | A second model as judge | Repeatable, free, testable, and independent of the writer |
| Vector search by default | Hybrid search | Hybrid was no better on 35 test queries, and it runs two searches |
| pgvector | A separate vector database | One database, with filters and vectors in the same query |
| Works without keys | OpenAI required | Anyone can run, mark and test it at no cost |
| Local embeddings by default | OpenAI embeddings | Free and private; one setting switches it |
| Runs polled from the database | A long HTTP request | Progress is visible and results survive a page reload |

## Safety

- News and web text is marked untrusted, cannot close its own wrapper, and reaches the reader only through checked claims.
- Filing and news text is escaped before the dashboard shows it, and only https links are made clickable.
- Containers run as a normal user, and ports are bound to localhost.
- Keys live in `.env`, which Git ignores. The SEC contact string is sent only to `sec.gov`.

## References

- Altman (1968), *Financial Ratios, Discriminant Analysis and the Prediction of Corporate Bankruptcy*, Journal of Finance
- Black and Litterman (1992), *Global Portfolio Optimization*, Financial Analysts Journal
- Piotroski (2000), *Value Investing: The Use of Historical Financial Statement Information*, Journal of Accounting Research
- Ledoit and Wolf (2004), *A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices*, Journal of Multivariate Analysis
- Cormack, Clarke and Büttcher (2009), *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS
- Cohen, Malloy and Nguyen (2020), *Lazy Prices*, Journal of Finance
