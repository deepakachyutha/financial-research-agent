"""Plotly figures. The palette is colour-blind safe in this order; keep the order when adding series."""

import plotly.graph_objects as go
import streamlit as st

LIGHT = {
    "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"],
    "surface": "#ffffff",
    "text": "#191919",
    "muted": "#666666",
    "grid": "#e6e6e6",
    "bad": "#ec4647",
    "mid": "#efefef",
}
DARK = {
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"],
    "surface": "#191919",
    "text": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#333333",
    "bad": "#eb6263",
    "mid": "#383838",
}


def palette() -> dict:
    return DARK if st.context.theme.type == "dark" else LIGHT


def _layout(fig: go.Figure, height: int = 320, legend: bool = True, **axes) -> go.Figure:
    p = palette()
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=36 if legend else 12, b=8),
        showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text"], size=13),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
        bargap=0.35,
        bargroupgap=0.06,
        **axes,
    )
    fig.update_xaxes(gridcolor=p["grid"], zerolinecolor=p["grid"], showgrid=False, tickfont_color=p["muted"])
    fig.update_yaxes(gridcolor=p["grid"], zerolinecolor=p["muted"], tickfont_color=p["muted"])
    return fig


def lines(x: list, series: dict[str, list], y_format: str, hover: str) -> go.Figure:
    colors, fig = palette()["series"], go.Figure()
    for i, (name, y) in enumerate(series.items()):
        fig.add_scatter(
            x=x,
            y=y,
            name=name,
            mode="lines" if len(x) > 12 else "lines+markers",
            line=dict(color=colors[i], width=2),
            marker_size=8,
            hovertemplate=f"%{{y:{hover}}}",
        )
    fig.update_layout(hovermode="x unified")
    return _layout(fig, yaxis_tickformat=y_format, legend=len(series) > 1)


def bars(x: list, series: dict[str, list], y_format: str, prefix: str = "") -> go.Figure:
    colors, fig = palette()["series"], go.Figure()
    for i, (name, y) in enumerate(series.items()):
        fig.add_bar(
            x=x,
            y=y,
            name=name,
            marker=dict(color=colors[i], cornerradius=4),
            hovertemplate=f"%{{x}}: {prefix}%{{y:{y_format}}}",
        )
    return _layout(fig, yaxis_tickformat=y_format.replace(".1f", ".0f"), yaxis_tickprefix=prefix, xaxis_type="category")


def factor_bars(factors: list[dict]) -> go.Figure:
    p, rows = palette(), factors[::-1]
    fig = go.Figure(
        go.Bar(
            x=[f["score"] for f in rows],
            y=[f["name"] for f in rows],
            orientation="h",
            marker=dict(color=[p["series"][0] if f["score"] >= 0 else p["bad"] for f in rows], cornerradius=4),
            text=[f"{f['score']:+.2f}" for f in rows],
            textposition="outside",
            cliponaxis=False,
            customdata=[f["rationale"] for f in rows],
            hovertemplate="%{y}: %{x:+.2f}<br>%{customdata}<extra></extra>",
        )
    )
    return _layout(fig, height=260, legend=False, xaxis=dict(range=[-1.25, 1.25], zeroline=True, tickformat="+.1f"))


def sensitivity(grid: dict) -> go.Figure:
    p = palette()
    fig = go.Figure(
        go.Heatmap(
            z=grid["upside"],
            x=[f"{g:.1%}" for g in grid["growth_rates"]],
            y=[f"{r:.1%}" for r in grid["discount_rates"]],
            zmid=0,
            zmin=-1,
            zmax=1,
            colorscale=[[0, p["bad"]], [0.5, p["mid"]], [1, p["series"][0]]],
            showscale=False,
            texttemplate="%{z:+.0%}",
            xgap=2,
            ygap=2,
            hovertemplate="Discount rate %{y}, growth %{x}: %{z:+.0%} versus market<extra></extra>",
        )
    )
    return _layout(
        fig,
        height=240,
        legend=False,
        xaxis=dict(title="Initial growth", type="category"),
        yaxis=dict(title="Discount rate", type="category", autorange="reversed"),
    )
