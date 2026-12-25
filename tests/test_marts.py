"""Points tables, season names and players' figures agree with the way cricket counts them."""

import datetime as dt

import pytest
from pyspark.sql import functions as F

from cricklake.pipelines.features import name_seasons
from cricklake.pipelines.impact import apply_terminal_states, player_impact
from cricklake.pipelines.marts import team_standings


def test_seasons_are_named_after_the_year_they_were_played_in(spark):
    played = {("IPL", "2009"): ["2009-04-18"], ("IPL", "2009/10"): ["2010-03-12", "2010-04-25"],
              ("Big Bash", "2011/12"): ["2011-12-16", "2012-01-28"],
              ("Tri-series", "2025"): ["2025-07-06"], ("Tri-series", "2025/26"): ["2025-11-06"]}
    rows = [(event, "male", season, dt.date.fromisoformat(day))
            for (event, season), days in played.items() for day in days]
    named = name_seasons(
        spark.createDataFrame(rows, "event_name string, gender string, season string, match_date date"))
    assert {(r.event_name, str(r.match_date)): r.season for r in named.collect()} == {
        ("IPL", "2009-04-18"): "2009", ("IPL", "2010-03-12"): "2010", ("IPL", "2010-04-25"): "2010",
        ("Big Bash", "2011-12-16"): "2011/12", ("Big Bash", "2012-01-28"): "2011/12",
        ("Tri-series", "2025-07-06"): "2025", ("Tri-series", "2025-11-06"): "2025/26"}


def test_points_table_counts_like_the_official_one(spark):
    games = [   # group, stage, batting first, runs, chasing, runs, balls used, target, overs, result, winner, method
        ("A", None, "North", 180, "South", 150, 108, 181, 20.0, "win", "North", None),      # bowled out early
        ("A", None, "South", 150, "West", 100, 90, 151, 20.0, "win", "South", None),        # nine down, one hurt
        ("A", None, "North", 120, "West", 62, 40, 61, 8.0, "win", "West", "D/L"),           # rain: 61 to win in 8 overs
        ("A", None, "South", 140, "North", 140, 120, 141, 20.0, "tie", None, None),
        ("A", None, "South", 100, "West", 20, 18, 101, 20.0, "no result", None, None),
        ("B", None, "East", 90, "North", 91, 100, None, None, "win", "North", None),        # a file without a target
        ("B", None, "East", 100, "North", 99, 120, 101, 20.0, "win", "East", None),
        ("B", None, "West", 100, "South", 100, 120, 101, 20.0, "tie", None, None),
        ("B", None, "West", 100, "North", 10, 6, 101, 20.0, "no result", None, None),
        (None, "Final", "North", 150, "South", 151, 119, 151, 20.0, "win", "South", None)]
    matches, deliveries = [], []
    for n, (group, stage, first, runs, chasing, made, used, target, overs, *outcome) in enumerate(games):
        matches.append((str(n), "Test Cup", "2025", group, stage, first, chasing, *outcome, 20))
        deliveries += [(str(n), 1, first, chasing, runs, 120, None, None, False),
                       (str(n), 2, chasing, first, made, used, target, overs, False)]
    table = team_standings(
        spark.createDataFrame(matches, "match_id string, event_name string, season string, group_name string, "
                                       "stage string, team_1 string, team_2 string, result_type string, winner string, "
                                       "method string, scheduled_overs int"),
        spark.createDataFrame(deliveries, "match_id string, innings_no int, batting_team string, bowling_team string, "
                                          "runs_total int, legal_ball_no int, target_runs int, target_overs double, "
                                          "is_super_over boolean")).orderBy("group_name", "position").collect()

    # won, lost, tied, no result, points. In group B, East is above West for its win, though its run rate is worse
    assert [(r.group_name, r.team, r.won, r.lost, r.tied, r.no_result, r.points) for r in table] == [
        ("A", "South", 1, 1, 1, 1, 4), ("A", "North", 1, 1, 1, 0, 3), ("A", "West", 1, 1, 0, 1, 3),
        ("B", "North", 1, 1, 0, 1, 3), ("B", "East", 1, 1, 0, 0, 2), ("B", "West", 0, 0, 1, 1, 2),
        ("B", "South", 0, 0, 1, 0, 1)]
    assert {r.team for r in table if r.is_champion} == {"South"}
    rate = {(r.group_name, r.team): r.net_run_rate for r in table}
    assert rate["A", "South"] == pytest.approx((150 + 150 + 140) / 60 - (180 + 100 + 140) / 60, abs=5e-4)
    assert rate["A", "North"] == pytest.approx((180 + 60 + 140) / 48 - (150 + 62 + 140) / (280 / 6), abs=5e-4)
    assert rate["B", "North"] == pytest.approx((91 + 99) / (220 / 6) - (90 + 100) / 40, abs=5e-4)
    assert rate["B", "East"] < rate["B", "West"] == 0


def test_the_last_ball_of_a_match_gets_its_result(spark):
    cols = ("ball string, innings_no int, cum_runs int, target int, wickets_in_hand int, balls_remaining int, "
            "result_type string, winner string, batting_team string, is_match_end boolean, model_win_prob double")
    state = spark.createDataFrame(
        [("nine down, one hurt", 2, 100, 151, 1, 30, "win", "A", "B", True, 0.1),
         ("won in the rain", 2, 60, 134, 8, 0, "win", "B", "B", True, 0.7),
         ("tied, won in the super over", 2, 150, 151, 0, 0, "tie", "B", "B", True, 0.4),
         ("target reached", 2, 151, 151, 4, 6, "win", "B", "B", True, 0.9),
         ("still going", 2, 140, 151, 4, 9, "win", "B", "B", False, 0.6)], cols)
    stored = {r.ball: r.win_prob for r in apply_terminal_states(state).collect()}
    assert stored == {"nine down, one hurt": 0.0, "won in the rain": 1.0, "tied, won in the super over": 0.5,
                      "target reached": 1.0, "still going": 0.6}
    # live, only the score can say that it is over
    live = {r.ball: r.win_prob for r in apply_terminal_states(state.drop("is_match_end")).collect()}
    assert live == {**stored, "nine down, one hurt": 0.1, "won in the rain": 0.0}


def test_players_get_the_figures_of_a_scorecard(spark):
    # Z bowls A a six, a no-ball, a wide, a leg bye and a wicket. In the next match Z bats and A bowls.
    balls = [("1", "A", "Z", 6, 6, True, True, False), ("1", "A", "Z", 0, 1, False, True, False),
             ("1", "A", "Z", 0, 1, False, False, False), ("1", "A", "Z", 0, 0, True, True, False),
             ("1", "A", "Z", 0, 0, True, True, True), ("2", "Z", "A", 1, 1, True, True, False)]
    wp = spark.createDataFrame(balls, "match_id string, batter string, bowler string, runs_batter int, "
                                      "runs_conceded int, is_legal boolean, is_faced boolean, bowler_wicket boolean")
    wp = wp.withColumns({
        "batter_id": F.lower("batter"), "bowler_id": F.lower("bowler"), "batting_team": F.lit("North"),
        "bowling_team": F.lit("South"), "event_name": F.lit("Test Cup"), "season": F.lit("2025"),
        "gender": F.lit("male"), "match_date": F.current_date(),
        "is_high_leverage": F.lit(False), "batter_wpa": F.lit(0.01), "bowler_wpa": F.lit(-0.01),
        "is_four": F.lit(False), "is_six": F.col("runs_batter") == 6})
    a, z = player_impact(wp).orderBy("player_id").collect()
    assert (a.runs, a.balls_faced, a.strike_rate) == (6, 4, 150.0)
    assert (z.runs_conceded, z.balls_bowled, z.economy, z.wickets) == (8, 3, 16.0, 1)
    assert a.matches == z.matches == 2     # one with the bat and one with the ball
