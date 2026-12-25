"""Leagues and venues: the points table, how the competition has changed, and what each ground is like."""

import streamlit as st
import ui

ui.head("Leagues and venues", "Points tables, how scoring has changed, and what each ground is like.")
excitement = ui.table("gold", "match_excitement")
competition, season = ui.pick_season(excitement)

standings = ui.table("gold", "team_standings")
standings = standings[(standings.event_name == competition) & (standings.season == season)]
standings = standings.sort_values(["group_name", "position"])
groups = ["group_name"] if standings.group_name.any() else []
rules = "Two points for a win, one for a tie or no result. Level on points, more wins come first, then net run rate."
if not ui.is_simulated():
    rules += (" The official table can differ: a match abandoned before the first ball has no file, one replayed later "
              "has two, Cricsheet [leaves out](https://cricsheet.org/withheld-matches) Afghanistan's men, and some "
              "leagues gave points their own way, like the Big Bash in 2020/21 and 2021/22.")
with ui.card("points", f"{competition}, {season}", rules):
    ui.show_table(
        standings.assign(team=standings.team + standings.is_champion.map({True: " (champions)", False: ""}))[
            [*groups, "position", "team", "played", "won", "lost", "tied", "no_result", "points", "net_run_rate"]],
        {"group_name": st.column_config.TextColumn("Group", width="small"),
         "position": st.column_config.NumberColumn("Place", width="small"), "team": "Team", "played": "Played",
         "won": "Won", "lost": "Lost", "tied": "Tied", "no_result": "No result", "points": "Points",
         "net_run_rate": ui.number("Net run rate", 3, signed=True)})

scoring = ui.table("gold", "season_scoring")
scoring = scoring[(scoring.event_name == competition) & (scoring.matches >= 10)].sort_values("season")
if len(scoring) >= 3:       # one or two seasons are not a trend
    years = dict(type="category", nticks=6, tickangle=0)       # names, because some seasons are "2011/12"
    left, right = st.columns(2)
    with left, ui.card("scores", "Average first-innings score", "Runs, in seasons with ten matches or more."):
        fig = ui.line(scoring.season, scoring.avg_first_innings, hovertemplate="%{x}: %{y:.0f} runs<extra></extra>")
        ui.show(ui.lay_out(ui.go.Figure(fig), height=280).update_xaxes(**years))
    with right, ui.card("chases", "Matches won by the side batting second", "In seasons with ten matches or more."):
        fig = ui.line(scoring.season, scoring.chase_win_pct, hovertemplate="%{x}: %{y:.0f}%<extra></extra>")
        fig = ui.lay_out(ui.go.Figure(fig), height=280).update_xaxes(**years)
        fig.add_hline(y=50, line_width=1, line_color=ui.FAINT, layer="below")
        fig.update_yaxes(ticksuffix="%")
        ui.show(fig)

venues = ui.table("gold", "venue_stats")
gender = excitement.loc[excitement.event_name == competition, "gender"].iloc[0]
venues = venues[venues.gender == gender].sort_values("avg_first_innings", ascending=False)
with ui.card("venues", "Grounds",
             f"{'Women' if gender == 'female' else 'Men'}'s matches in every competition, by average first-innings score."):
    ui.show_table(venues.drop(columns="gender"), {
        "venue": "Ground", "matches": "Matches", "avg_first_innings": ui.number("Average"),
        "highest_first_innings": "Highest", "chase_win_pct": ui.number("Won batting second", 0, "%%"),
        "toss_winner_win_pct": ui.number("Toss winner won", 0, "%%"),
        "chose_to_field_pct": ui.number("Chose to field", 0, "%%")})
