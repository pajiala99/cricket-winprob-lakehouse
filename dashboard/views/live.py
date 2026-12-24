"""Live match: the streaming job's scores, refreshed every three seconds."""

import pandas as pd
import streamlit as st
import ui
from deltalake import DeltaTable

ui.head("Live match", "Every ball is scored by the trained model as it arrives.")


@st.fragment(run_every="3s")
def live_match() -> None:
    if not ui.exists("gold", "live_win_probability"):
        with ui.card("empty", "No match is being played right now"):
            st.markdown("Start one in two terminals. This page picks it up by itself.")
            target = "make live" if ui.is_simulated() else "make real-live"
            st.code(f"{target}-score    # terminal 1: Spark scores each ball as it lands\n"
                    f"{target}-feed     # terminal 2: plays a match, one small file at a time", language="bash")
        return
    scored = DeltaTable(ui.CFG.table("gold", "live_win_probability")).to_pandas()
    match_id = scored.sort_values("scored_at").match_id.iloc[-1]
    balls = scored[scored.match_id == match_id].drop_duplicates(["innings_no", "delivery_no"], keep="last")
    balls = ui.in_order(balls)
    now, team = balls.iloc[-1], balls.batting_team.iloc[0]
    if now.innings_no == 2 and now.target > 0:
        short, left = int(now.target - now.cum_runs), int(now.balls_remaining)
        if short <= 0:
            need = ("Result", f"{now.batting_team} won")
        elif left <= 0 or now.cum_wickets >= 10:
            need = ("Result", "Scores level" if short == 1 else f"{now.bowling_team} won")
        else:
            need = ("To win", f"{short} off {left} ball{'s' if left > 1 else ''}")
    else:
        need = ("Run rate", f"{now.run_rate:.2f} an over")
    ui.facts("live", [
        (now.batting_team, f"{now.cum_runs}/{now.cum_wickets} after {ui.overs(now.legal_balls)}"), need,
        (f"{now.batting_team} to win", f"{100 * now.win_prob:.0f}%"),
        ("Last ball", ui.points(now.delta_wp, 1), "How far the last ball moved the batting side's chance of winning"),
    ])
    with ui.card("worm", f"Chance of {team} winning", f"{ui.scores(balls)}, at {now.venue}."):
        ui.show(ui.worm(balls, team, marks=0))
    swings = balls[balls.is_swing.astype(bool)].iloc[::-1]
    if len(swings):
        with ui.card("swings", "Balls that swung the match", "Latest first."):
            ui.show_table(pd.DataFrame({
                "Innings": swings.innings_no.map({1: "First", 2: "Second"}), "Over": swings.legal_balls.map(ui.overs),
                "Batter": swings.batter, "Bowler": swings.bowler,
                "Ball": [ui.result_of_ball(w, r) for w, r in zip(swings.is_wicket, swings.runs_total, strict=True)],
                "Move": 100 * swings.delta_wp}),
                {"Move": ui.number("Move for the batting side", 0, " points", signed=True)})


live_match()
