"""Render a research report as Markdown."""

from .schemas import Claim, ResearchReport


def _claims(claims: list[Claim]) -> str:
    return "\n".join(f"- {c.text} [{', '.join(c.evidence_ids)}]" for c in claims) or "- No supported claims."


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def to_markdown(r: ResearchReport) -> str:
    v = r.verification
    out = [
        f"# {r.company} ({r.ticker})",
        f"{r.sector or 'Sector unknown'} · {r.generated_at:%d %B %Y, %H:%M} UTC · written by: {r.mode}",
        f"**View: {r.score.view}** · composite score {r.score.composite:+.2f} · data coverage {r.score.coverage:.0%}",
        "## Summary",
        _claims(r.summary),
        "## Bull case",
        _claims(r.bull_case),
        "## Bear case",
        _claims(r.bear_case),
        "## Score breakdown",
        "| Factor | Score | Weight | Based on |\n|---|---|---|---|\n"
        + "\n".join(f"| {f.name} | {f.score:+.2f} | {f.weight:.0%} | {_cell(f.rationale)} |" for f in r.score.factors),
    ]
    if r.risk_changes:
        d = r.risk_changes
        out += [
            f"## Risk factor changes, {d.previous_period} to {d.current_period}",
            f"Similarity to last year's text: {d.overall_similarity:.0%}.",
            "\n".join(f"- **{c.kind.title()}:** {c.text}" for c in d.added + d.removed)
            or "- No paragraph changed substantially.",
        ]
    out += [
        "## Fact check",
        f"{v.checked} claims checked, {v.passed_first_time} passed at once, {v.revisions} revision rounds, "
        f"{len(v.removed)} removed.",
    ]
    if r.data_gaps:
        out += ["## Data gaps", "\n".join(f"- {g}" for g in r.data_gaps)]
    out += [
        "## Evidence",
        "| Id | Statement | Source | Date |\n|---|---|---|---|\n"
        + "\n".join(
            f"| {e.id} | {_cell(e.statement[:300])}{'…' if len(e.statement) > 300 else ''} "
            f"| {f'[{_cell(e.source)}]({e.url})' if e.url else _cell(e.source)} | {e.as_of or ''} |"
            for e in r.evidence
        ),
        f"*{r.disclaimer}*",
    ]
    return "\n\n".join(out) + "\n"
