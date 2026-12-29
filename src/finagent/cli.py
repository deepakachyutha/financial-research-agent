"""Command line entry point."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown

from . import report, service
from .db import init_db

app = typer.Typer(help="Evidence-verified equity research.", no_args_is_help=True)
console = Console()


@app.callback()
def _setup() -> None:
    init_db()


@app.command()
def research(ticker: str, out: Annotated[Path | None, typer.Option(help="Also save the Markdown here")] = None):
    """Run the full workflow for one company and store the result."""
    run_id = service.create_run(ticker)
    with console.status(f"Researching {ticker.upper()}"):
        service.execute_run(run_id)
    run = service.get_run(run_id)
    if run.status != "done":
        console.print(f"[red]Failed:[/red] {run.error}")
        raise typer.Exit(1)
    text = report.to_markdown(report.ResearchReport.model_validate(run.report))
    if out:
        out.write_text(text, encoding="utf-8")
    console.print(Markdown(text))


@app.command()
def ask(ticker: str, question: str):
    """Ask a question about a company's newest filings."""
    answer = service.ask(ticker, question)
    for claim in answer.claims:
        console.print(f"• {claim.text} {claim.evidence_ids}", markup=False)
    if not answer.claims:
        console.print("The filings did not contain a supported answer.")
    for p in answer.passages:
        console.print(f"{p.id}: {p.source} {p.url}", markup=False, style="dim")


@app.command()
def portfolio(tickers: list[str], profile: str = "balanced", max_weight: float = 0.35):
    """Build a model portfolio from stored research scores."""
    try:
        result = service.build_portfolio(tickers, profile, max_weight)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
    for name, weight in result["allocation"]["weights"].items():
        console.print(f"{name:8} {weight:6.1%}")
    for note in result["notes"]:
        console.print(note, style="dim", markup=False)


@app.command()
def mcp():
    """Serve the tools over MCP on standard input and output."""
    from .mcp_server import server

    server.run()


if __name__ == "__main__":
    app()
