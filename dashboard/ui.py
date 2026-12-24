"""What the dashboard's pages share: reading the Delta tables, colours, and the card, table and chart helpers.

The gold tables are read with delta-rs, so looking at results needs no Spark.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pyarrow.dataset as ds
import streamlit as st
from deltalake import DeltaTable

from cricklake.config import get_settings

CFG = get_settings()

# Colours as (light, dark) pairs. The browser picks one of each pair, so a page follows the reader's theme the moment it
# changes. The colours Streamlit knows about, chart series included, are in .streamlit/config.toml.
COLOURS = {
    "card": ("#ffffff", "#1c1f1c"), "border": ("#e7e2da", "#2e332d"), "grid": ("#ece7df", "#2b2f2a"),
    "ink": ("#1b1a17", "#efece6"), "ink2": ("#5b5750", "#bab5ab"),
    "lilac": ("#eeeaf6", "#2a2735"), "lilac-line": ("#ddd6ec", "#3b364b"),
    "button": ("#16181d", "#efece6"), "button-ink": ("#ffffff", "#16181d"),
    "mark": ("#1f5fa8", "#7fb2ec"), "mark-ink": ("#ffffff", "#141613"),
    "side-line": ("#d3e1d7", "#2a342d"), "side-hover": ("#d9e7dd", "#232c25"), "side-now": ("#ffffff", "#141613"),
}
FAINT = "rgba(128, 128, 128, .5)"       # reference lines: shows on a light card and on a dark one
# the word carries the meaning; the see-through tint works on both themes
STATUS = {"pass": ("Pass", "rgba(40, 160, 95, .18)"), "warn": ("Warning", "rgba(110, 140, 190, .22)"),
          "fail": ("Failed", "rgba(220, 60, 45, .2)")}
# a ball with a win-probability line across it
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28" fill="none" stroke="#000" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round"><circle cx="14" cy="14" r="12"/>'
        '<path d="M6.5 17.5l3.8-3.2 3.4 2.6 3.9-7.4 4.2 2.2"/></svg>')


# ---------------------------------------------------------------------------------------------- reading the tables
def exists(layer: str, name: str) -> bool:
    """A Delta table exists once its first commit file is written (the log folder alone can be mid-creation)."""
    log_dir = Path(CFG.table(layer, name)) / "_delta_log"
    return log_dir.exists() and any(log_dir.glob("*.json"))


@st.cache_data(ttl=120, show_spinner=False)
def table(layer: str, name: str, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    if not exists(layer, name):
        return pd.DataFrame(columns=list(columns or ()))
    return DeltaTable(CFG.table(layer, name)).to_pandas(columns=list(columns) if columns else None)


@st.cache_data(ttl=120, show_spinner=False)
def match_balls(match_id: str) -> pd.DataFrame:
    balls = DeltaTable(CFG.table("gold", "win_probability")).to_pyarrow_dataset()
    return in_order(balls.to_table(filter=ds.field("match_id") == match_id).to_pandas())


@st.cache_data(ttl=120, show_spinner=False)
def size_of_lakehouse() -> dict[str, int]:
    return {"matches": len(table("silver", "matches", ("match_id",))),
            "balls": DeltaTable(CFG.table("gold", "win_probability")).to_pyarrow_dataset().count_rows(),
            "players": len(table("silver", "players", ("player_id",)))}


@st.cache_data(ttl=60, show_spinner=False)
def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def is_simulated() -> bool:
    return any(CFG.path("ground_truth").glob("players_*.csv"))


def in_order(balls: pd.DataFrame) -> pd.DataFrame:
    return balls.sort_values(["innings_no", "delivery_no"]).reset_index(drop=True)


# ---------------------------------------------------------------------------------------------- page pieces
def head(title: str, text: str) -> None:
    """Page title with one line under it. Stops the page with instructions when there is nothing to show yet."""
    st.title(title, anchor=False)
    st.markdown(f":gray[{text}]")
    if not exists("gold", "match_excitement"):
        st.info("The lakehouse is empty. Run `make pipeline` (simulated leagues) or `make real-pipeline` "
                "(real matches) first.")
        st.stop()


def card(name: str, title: str | None = None, text: str | None = None):
    """A white card with an optional heading. `name` must be unique on the page."""
    box = st.container(border=True, key=f"card-{name}")
    if title:
        box.subheader(title, anchor=False)
    if text:
        box.markdown(f":gray[{text}]")
    return box


def facts(name: str, items: Iterable[tuple], widths: list[float] | None = None) -> None:
    """A card of key facts: (label, value) or (label, value, help)."""
    items = list(items)
    with card(name):
        for column, (label, value, *note) in zip(st.columns(widths or len(items)), items, strict=True):
            column.metric(label, value, help=note[0] if note else None)


def pick_season(excitement: pd.DataFrame) -> tuple[str, int]:
    """Competition and season pickers. The choice is kept when the reader moves to another page."""
    counts = excitement.event_name.value_counts()
    names = list(counts.index)
    kept = st.session_state.get("competition")
    left, right = st.columns([2, 1])
    competition = left.selectbox("Competition", names, index=names.index(kept) if kept in names else 0,
                                 format_func=lambda n: f"{n} ({counts[n]:,} match{'es' if counts[n] != 1 else ''})")
    per_season = excitement[excitement.event_name == competition].season_year.value_counts().sort_index(ascending=False)
    seasons = list(per_season.index)
    kept = st.session_state.get("season")
    # a season that has only just begun makes a poor first page, so open on the latest one with ten matches
    first = next((i for i, n in enumerate(per_season) if n >= 10), 0)
    season = right.selectbox("Season", seasons, index=seasons.index(kept) if kept in seasons else first)
    st.session_state.update(competition=competition, season=season)
    return competition, season


def show_table(df: pd.DataFrame, columns: dict | None = None, **kwargs) -> None:
    st.dataframe(df, width="stretch", hide_index=True, column_config=columns, placeholder="", **kwargs)


def number(label: str, digits: int = 0, unit: str = "", note: str | None = None, signed: bool = False):
    return st.column_config.NumberColumn(label, format=f"%{'+' if signed else ''}.{digits}f{unit}", help=note)


def tint_status(df: pd.DataFrame, column: str = "Result"):
    tints = dict(STATUS.values())
    return df.style.map(lambda word: f"background-color: {tints[word]}" if word in tints else "", subset=[column])


# ---------------------------------------------------------------------------------------------- charts
def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def lay_out(fig: go.Figure, height: int = 340, x_title: str | None = None, y_title: str | None = None,
            grid: str = "y") -> go.Figure:
    axis = dict(zeroline=False, tickfont=dict(size=13), title_font=dict(size=13), fixedrange=True, automargin=True)
    fig.update_layout(
        height=height, margin=dict(l=4, r=12, t=28, b=4), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_size=13, barcornerradius=4, bargap=0.38, hoverlabel=dict(font_size=13, align="left"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font_size=13))
    fig.update_xaxes(**axis, title_text=x_title, showgrid="x" in grid)
    fig.update_yaxes(**axis, title_text=y_title, showgrid="y" in grid)
    return fig


def line(x, y, name: str = "", dots: bool = True, **kwargs) -> go.Scatter:
    return go.Scatter(x=x, y=y, name=name, mode="lines+markers" if dots else "lines", line_width=2,
                      marker=dict(size=8, line_width=2), **kwargs)


def bars(values: pd.Series, labels: pd.Series, fmt: str = "{:+.2f}", notes: pd.Series | None = None) -> go.Figure:
    """Ranked horizontal bars, best at the top, each with its value. `notes` go under the labels, so long ones still fit."""
    if notes is not None:
        labels = labels + "<br><span style='font-size:12px'>" + notes + "</span>"
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", text=[fmt.format(v) for v in values],
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
    fig = lay_out(fig, height=(30 if notes is None else 40) * len(values) + 40, grid="")
    fig.update_xaxes(showticklabels=False, range=[min(0, 1.15 * min(values)), 1.35 * max(max(values), 1e-9)])
    fig.update_yaxes(autorange="reversed", ticks="outside", ticklen=8,
                     tickcolor="rgba(0,0,0,0)")     # an invisible tick keeps the names off the bars
    fig.update_layout(margin=dict(l=4, r=12, t=4, b=4))
    return fig


def day(date) -> str:
    date = pd.Timestamp(date)
    return f"{date.day} {date:%b %Y}"


def overs(legal_balls: int) -> str:
    return f"{int(legal_balls) // 6}.{int(legal_balls) % 6}"


def result_of_ball(is_wicket: bool, runs: int) -> str:
    if is_wicket:
        return "Wicket"
    return "No run" if not runs else f"{int(runs)} run{'s' if runs > 1 else ''}"


def points(share: float, digits: int = 0) -> str:
    """A change in probability as signed percentage points: 0.31 -> '+31 points'."""
    return f"{100 * share:+.{digits}f} points".replace("-", "−")


def biggest_moves(balls: pd.DataFrame, n: int) -> pd.DataFrame:
    return balls.loc[balls.delta_wp.abs().nlargest(n).index]


def scores(balls: pd.DataFrame) -> str:
    """Both sides' scores so far: "India 150/5, Pakistan 146 all out"."""
    ends = [part.iloc[-1] for _, part in balls.groupby("innings_no")]
    return ", ".join(f"{r.batting_team} {r.cum_runs}" + (" all out" if r.cum_wickets >= 10 else f"/{r.cum_wickets}")
                     for r in ends)


def worm(balls: pd.DataFrame, team: str, marks: int = 3) -> go.Figure:
    """The team's chance of winning after every ball, both innings side by side on one axis of overs.

    The biggest moves carry a number, in the same order as `biggest_moves`.
    """
    gap = max(20, balls.legal_balls.max() / 6) + 4.5      # where the second innings starts, in overs
    balls = balls.assign(chance=100 * balls.win_prob.where(balls.batting_team == team, 1 - balls.win_prob),
                         before=100 * balls.wp_before.where(balls.batting_team == team, 1 - balls.wp_before),
                         x=(balls.innings_no - 1) * gap + balls.legal_balls / 6)
    x, y, text, ticks, fig = [], [], [], [], go.Figure()
    for innings, part in balls.groupby("innings_no"):
        start = (innings - 1) * gap
        x += [None, start, *part.x]                       # the blank breaks the line between the innings
        y += [None, part.before.iloc[0], *part.chance]
        text += ["", "Before the first ball",
                 *(f"<b>{r.batting_team} {r.cum_runs}/{r.cum_wickets}</b> after {overs(r.legal_balls)} overs"
                   f"<br>{r.batter} facing {r.bowler}: {result_of_ball(r.is_wicket, r.runs_total).lower()}"
                   f"<br>{team} to win: {r.chance:.0f}%" for r in part.itertuples())]
        fig.add_annotation(x=start, y=1.02, yref="paper", yanchor="bottom", xanchor="left", showarrow=False, xshift=-4,
                           text={1: "First innings", 2: "Second innings"}[innings], font_size=14)
        ticks += [(start + o, str(o)) for o in range(0, int(gap), 5)]
    fig.add_trace(line(x, y, dots=False, showlegend=False, text=text, hovertemplate="%{text}<extra></extra>"))
    big = biggest_moves(balls, marks).iloc[::-1]          # drawn last to first, so 1 sits on top when two dots touch
    fig.add_trace(go.Scatter(x=big.x, y=big.chance, mode="markers+text", showlegend=False, hoverinfo="skip",
                             cliponaxis=False, marker=dict(size=20, line_width=2), textfont_size=12,
                             text=[str(n) for n in range(len(big), 0, -1)]))
    fig = lay_out(fig, height=390, x_title="Overs")
    fig.add_hline(y=50, line_width=1, line_color=FAINT, layer="below")
    fig.update_layout(margin=dict(t=44), hovermode="closest", hoverdistance=30)
    fig.update_xaxes(tickvals=[t for t, _ in ticks], ticktext=[t for _, t in ticks], range=[-0.7, 2 * gap - 4])
    fig.update_yaxes(range=[-1, 101], tickvals=[0, 25, 50, 75, 100], ticktext=["0%", "25%", "50%", "75%", "100%"])
    return fig


# ---------------------------------------------------------------------------------------------- the frame around pages
def style() -> None:
    """What Streamlit's theme settings cannot say: white cards, a black main button, grouped side links, chart text."""
    pairs = " ".join(f"--{name}: light-dark({light}, {dark});" for name, (light, dark) in COLOURS.items())
    logo = f"url(data:image/svg+xml;base64,{base64.b64encode(LOGO.encode()).decode()})"
    st.html(f"""<style>
      :root {{ {pairs} }}
      .block-container {{ max-width: 1180px; padding-top: 3.2rem; }}
      h1 {{ letter-spacing: -.02em; padding-bottom: 0; }}
      [class*="st-key-card-"] {{ background: var(--card); padding: 20px 22px; border-radius: 10px; gap: 10px; }}
      [class*="st-key-card-"] h3 {{ padding: 0; }}
      [class*="st-key-card-"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {{ margin-bottom: 0; }}
      [data-testid="stMetricValue"] :is(div, p) {{ white-space: normal; line-height: 1.25; }}
      .st-key-guide {{ background: var(--lilac); border: 1px solid var(--lilac-line); border-radius: 10px; padding: 14px 20px; }}
      .st-key-guide p {{ max-width: 78ch; }}

      [data-testid="stPlotlyChart"] text {{ fill: var(--ink2) !important; }}
      [data-testid="stPlotlyChart"] :is(.annotation-text, .hoverlayer text) {{ fill: var(--ink) !important; }}
      [data-testid="stPlotlyChart"] .gridlayer path {{ stroke: var(--grid) !important; }}
      [data-testid="stPlotlyChart"] :is(.points, .legendpoints) path {{ stroke: var(--card) !important; }}
      [data-testid="stPlotlyChart"] .trace:has(.textpoint) .point {{ fill: var(--mark) !important; }}
      [data-testid="stPlotlyChart"] .textpoint text {{ fill: var(--mark-ink) !important; }}

      [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 2px; }}
      [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{ padding: 6px 10px; border-radius: 7px; }}
      [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {{ color: var(--ink2); font-weight: 500; }}
      [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{ background: var(--side-hover); }}
      .st-key-now [data-testid="stPageLink-NavLink"], .st-key-now [data-testid="stPageLink-NavLink"]:hover {{
        background: var(--side-now); box-shadow: inset 0 0 0 1px var(--border); }}
      .st-key-now [data-testid="stPageLink-NavLink"] p {{ color: var(--ink); }}
      [data-testid="stSidebar"] [data-testid="stLinkButton"] a {{
        background: var(--button); border-color: var(--button); color: var(--button-ink); }}
      .brand {{ display: flex; align-items: center; gap: 10px; padding: 0 8px 14px; color: var(--ink);
        font: 600 20px/1.1 Newsreader, Georgia, serif; letter-spacing: -.01em; }}
      .brand i {{ width: 26px; height: 26px; background: currentColor; mask: {logo} center / contain no-repeat; }}
      .group {{ padding: 16px 10px 4px; color: var(--ink2); font-size: 13px; font-weight: 500; letter-spacing: .04em;
        text-transform: uppercase; }}
      .about {{ margin-top: 18px; padding: 14px 10px 0; border-top: 1px solid var(--side-line); color: var(--ink2);
        font-size: 13px; line-height: 1.6; }}
      .about b {{ font-weight: 500; color: var(--ink); }}
    </style>""")


def sidebar(groups: dict[str, list], current, demo_url: str) -> None:
    with st.sidebar:
        st.html('<div class="brand"><i></i><span>Win Probability</span></div>')
        st.link_button("Try the what-if demo", demo_url, icon=":material/open_in_new:", width="stretch")
        for title, pages in groups.items():
            st.html(f'<div class="group">{escape(title)}</div>')
            for page in pages:
                with st.container(key="now" if page == current else None):
                    st.page_link(page, width="stretch")
        if exists("gold", "win_probability"):
            size = size_of_lakehouse()
            source = "Simulated leagues" if is_simulated() else "Real matches from Cricsheet"
            st.html(f'<div class="about"><b>{source}</b><br>{size["matches"]:,} matches<br>{size["balls"]:,} balls scored'
                    f'<br>{size["players"]:,} players</div>')
