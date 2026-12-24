"""Player impact: who moved their side's chance of winning the most, and who did it under pressure."""

import plotly.graph_objects as go
import streamlit as st
import ui

ui.head("Player impact", "Who won matches, measured by how far each ball moved their side's chance of winning.")
competition, season = ui.pick_season(ui.table("gold", "match_excitement"))
impact = ui.table("gold", "player_impact")
impact = impact[(impact.event_name == competition) & (impact.season_year == season)]


def ranking(name: str, title: str, text: str, column: str) -> None:
    with ui.card(name, title, text):
        best = impact[impact[column] > 0.005].nlargest(10, column)
        if best.empty:
            st.markdown("Too few balls this season to rank anyone.")
        else:
            ui.show(ui.bars(best[column], best.player_name, notes=best.team))


left, right = st.columns(2)
with left:
    ranking("value", "Most valuable", "Batting and bowling together. +1.00 is worth taking a side from no chance to certain victory.",
            "total_wpa")
with right:
    ranking("clutch", "Best under pressure", "Counting only the balls when the match was most in the balance.",
            "clutch_wpa")

with ui.card("table", "Every player this season"):
    ui.show_table(
        impact.sort_values("total_wpa", ascending=False)[
            ["player_name", "team", "total_wpa", "batting_wpa", "bowling_wpa", "clutch_wpa", "runs", "strike_rate",
             "wickets", "economy"]],
        {"player_name": st.column_config.Column("Player", width=130), "team": st.column_config.Column("Team", width=195),
         "total_wpa": ui.number("Impact", 2, signed=True), "batting_wpa": ui.number("Batting", 2, signed=True),
         "bowling_wpa": ui.number("Bowling", 2, signed=True), "clutch_wpa": ui.number("Pressure", 2, signed=True), "runs": "Runs",
         "strike_rate": ui.number("Strike rate", 1), "wickets": "Wickets", "economy": ui.number("Economy", 2)})

check = ui.read_json(ui.CFG.models / "wpa_validation.json")
if check and not check.get("skipped"):
    with ui.card("check", "Does impact find the players who really are better?",
                 "The simulator gives every player a hidden skill, so the ranking can be checked against the truth. "
                 "1.0 would be a perfect ranking and 0 no better than chance."):
        bat, bowl = check["batting"], check["bowling"]
        series = {"Impact per ball": {"Batters": bat["wpa_per_ball_vs_true_skill"],
                                      "Bowlers": bowl["wpa_per_ball_vs_true_skill"]},
                  "Strike rate or economy": {"Batters": bat["strike_rate_vs_true_skill"],
                                             "Bowlers": bowl["economy_vs_true_skill"]},
                  "Wickets per ball": {"Bowlers": bowl["wickets_per_ball_vs_true_skill"]}}
        fig = go.Figure([
            go.Bar(name=name, x=list(v), y=list(v.values()), width=0.2, text=[f"{r:.2f}" for r in v.values()],
                   textposition="outside", hovertemplate=name + ", %{x}: %{y:.2f}<extra></extra>")
            for name, v in series.items()])
        fig = ui.lay_out(fig, height=300)
        fig.update_yaxes(range=[0, 1.05], tickvals=[0, 0.5, 1])
        ui.show(fig)
        st.markdown(":gray[Under pressure, the ranking matches the hidden skill at "
                    f"{check['clutch_batting']['clutch_score_vs_true_clutch']:.2f} for batters and "
                    f"{check['clutch_bowling']['clutch_score_vs_true_clutch']:.2f} for bowlers.]")
