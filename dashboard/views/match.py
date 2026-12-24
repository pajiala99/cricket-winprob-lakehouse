"""Match centre: pick a match and see how the chance of winning moved with every ball."""

import pandas as pd
import streamlit as st
import ui

ui.head("Match centre", "How each side's chance of winning moved, ball by ball.")
excitement = ui.table("gold", "match_excitement")

with st.container(key="guide"):
    st.markdown("**New here?** Pick a match and follow the line. It is the model's estimate after every ball, so it jumps "
                "when a ball changes the match and barely moves when it doesn't. Matches are listed from the most "
                "dramatic to the most one-sided.")

competition, season = ui.pick_season(excitement)
pool = excitement[(excitement.event_name == competition) & (excitement.season_year == season)]
pool = pool.sort_values("excitement_index", ascending=False).set_index("match_id")


def label(match_id: str) -> str:
    m = pool.loc[match_id]
    outcome = f"{m.winner} won" if pd.notna(m.winner) else m.result_type
    return f"{m.batting_first} v {m.chasing}, {ui.day(m.match_date)} · {outcome}"


match_id = st.selectbox("Match", list(pool.index), format_func=label)
match, balls = pool.loc[match_id], ui.match_balls(match_id)
winner = match.winner if pd.notna(match.winner) else None
team = winner or match.chasing

ui.facts("match", [
    ("Winner", winner or match.result_type.capitalize()),
    ("Winner's lowest chance", f"{100 * match.winner_lowest_wp:.0f}%" if winner else "None"),
    ("Biggest move", f"{100 * match.biggest_swing:.0f} points",
     "How far the chance of winning moved on the single most important ball"),
    ("Drama", f"{match.excitement_index:.1f}",
     "Every ball's move in the chance of winning, added up. One-sided matches score about 2, thrillers 7 or more"),
], widths=[1.9, 1.2, 1.2, 0.7])

with ui.card("worm", f"Chance of {team} winning",
             f"{ui.scores(balls)}, at {match.venue}. Point at the line to see any ball. The numbers mark the three "
             "biggest moves, listed below."):
    ui.show(ui.worm(balls, team))

with ui.card("moments", "Balls that changed the match"):
    top = ui.biggest_moves(balls, 8)
    ui.show_table(pd.DataFrame({
        " ": range(1, len(top) + 1),
        "Innings": top.innings_no.map({1: "First", 2: "Second"}), "Over": top.legal_balls.map(ui.overs),
        "Batting": top.batting_team, "Batter": top.batter, "Bowler": top.bowler,
        "Ball": [ui.result_of_ball(w, r) for w, r in zip(top.is_wicket, top.runs_total, strict=True)],
        "Move": 100 * top.delta_wp, "Pressure": top.leverage_index}),
        {" ": st.column_config.NumberColumn(width=40),
         "Move": ui.number("Move for the batting side", 0, " points", signed=True),
         "Pressure": ui.number("Pressure", 1, "×", "How much a typical ball in this situation moves the chance of "
                               "winning, compared with an average ball")})
