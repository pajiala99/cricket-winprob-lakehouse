"""Every dashboard page renders, on a tiny lakehouse written with delta-rs (no Spark) and on an empty one."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from deltalake import write_deltalake
from streamlit.testing.v1 import AppTest

import cricklake.config
from tests.conftest import make_settings

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
TITLES = {"match": "Match centre", "live": "Live match", "players": "Player impact", "league": "Leagues and venues",
          "model": "The model", "data": "Data checks and runs"}


def innings(match_id: str, innings_no: int, batting: str, bowling: str, **extra) -> pd.DataFrame:
    """Twelve balls: a six off the fifth, a wicket off the ninth, singles in between."""
    runs = [6 if i == 4 else 0 if i == 8 else 1 for i in range(12)]
    chance = [0.5, 0.5, 0.51, 0.52, 0.66, 0.66, 0.67, 0.67, 0.45, 0.46, 0.47, 1.0 if innings_no == 2 else 0.4]
    balls = pd.DataFrame({
        "match_id": match_id, "innings_no": innings_no, "delivery_no": range(1, 13), "legal_balls": range(1, 13),
        "batting_team": batting, "bowling_team": bowling, "batter": "A Batter", "bowler": "B Bowler", "venue": "Test Ground",
        "runs_total": runs, "is_wicket": [i == 8 for i in range(12)], "cum_runs": pd.Series(runs).cumsum(),
        "cum_wickets": [int(i >= 8) for i in range(12)], "win_prob": chance, "wp_before": [0.5, *chance[:-1]],
        "leverage_index": 1.0, "balls_remaining": range(119, 107, -1), "target": 150 if innings_no == 2 else -1, "run_rate": 8.0})
    return balls.assign(delta_wp=balls.win_prob - balls.wp_before, **extra)


@pytest.fixture
def app(tmp_path, monkeypatch):
    """Open the dashboard on an empty lakehouse in a temporary folder."""
    cfg = make_settings(tmp_path)
    monkeypatch.setattr(cricklake.config, "get_settings", lambda: cfg)
    monkeypatch.syspath_prepend(str(APP.parent))
    monkeypatch.delitem(sys.modules, "ui", raising=False)
    # Streamlit puts the page here, and on a Mac the worker processes of later tests would start from it
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])
    st.cache_data.clear()
    yield cfg, lambda: AppTest.from_file(str(APP), default_timeout=30).run()
    sys.modules.pop("ui", None)


def fill(cfg) -> None:
    def save(layer: str, name: str, rows) -> None:
        write_deltalake(cfg.table(layer, name), rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows))

    league = {"event_name": "Test League", "gender": "female"}
    match = {**league, "season": "2024", "venue": "Test Ground", "batting_first": "North", "chasing": "South",
             "match_date": pd.Timestamp("2024-04-01"), "biggest_swing": 0.22}
    save("gold", "match_excitement", [
        {**match, "match_id": "1", "winner": "South", "result_type": "win", "excitement_index": 3.2, "winner_lowest_wp": 0.31},
        {**match, "match_id": "2", "winner": None, "result_type": "tie", "excitement_index": 4.1, "winner_lowest_wp": None}])
    balls = pd.concat([innings(m, n, *teams) for m in ("1", "2") for n, teams in ((1, ("North", "South")), (2, ("South", "North")))])
    save("gold", "win_probability", balls)
    save("silver", "matches", {"match_id": ["1", "2"]})
    save("silver", "players", {"player_id": ["a", "b"]})
    save("silver", "quarantine", {"reason": ["missing_result"]})
    save("gold", "player_impact", [{**league, "season": "2024", "player_id": p, "player_name": p, "team": "South", "matches": 2,
                                    "total_wpa": w, "batting_wpa": w, "bowling_wpa": 0.0, "clutch_wpa": 0.0, "runs": 30,
                                    "strike_rate": 130.0, "wickets": 0, "economy": None} for p, w in (("A", 0.4), ("B", -0.1))])
    save("gold", "team_standings", [{**league, "season": "2024", "group_name": "A", "position": i, "team": t, "played": 2, "won": 1,
                                     "lost": 0, "tied": 1, "no_result": 0, "points": 3, "net_run_rate": 0.1, "is_champion": i == 1}
                                    for i, t in ((1, "South"), (2, "North"))])
    save("gold", "season_scoring", [{**league, "season": y, "matches": 20, "avg_first_innings": 150.0 + n,
                                     "chase_win_pct": 51.0} for n, y in enumerate(("2021/22", "2023", "2024"))])
    save("gold", "venue_stats", [{"venue": "Test Ground", "gender": "female", "matches": 9, "avg_first_innings": 151.0,
                                  "highest_first_innings": 201, "chase_win_pct": 55.0, "toss_winner_win_pct": 48.0,
                                  "chose_to_field_pct": 60.0}])
    save("quality", "dq_results", [{"suite": "silver", "run_id": "r1", "checked_at": pd.Timestamp("2024-05-01"), "passed": ok,
                                    "severity": level, "check_name": f"check_{level}", "table_name": "silver.matches",
                                    "failing_rows": int(not ok), "total_rows": 2, "tolerance": 0.01}
                                   for ok, level in ((True, "error"), (False, "warn"), (False, "error"))])
    save("gold", "live_win_probability", innings("9", 1, "North", "South", is_swing=[i in (4, 8) for i in range(12)],
                                                 scored_at=pd.Timestamp("2024-05-02")))
    cfg.runs.mkdir(parents=True)
    (cfg.runs / "r1.json").write_text(json.dumps({"run_id": "r1", "mode": "full", "status": "success", "total_seconds": 42.0,
                                                  "tasks": [{"name": "train", "seconds": 30.0}, {"name": "marts", "seconds": 5.0}]}))
    scores = {"log_loss": 0.5, "brier": 0.17, "brier_skill_score": 0.3, "auc": 0.8, "accuracy": 0.74, "ece": 0.02,
              "calibration": [{"mean_predicted": p, "observed_win_rate": p, "n": 100} for p in (0.1, 0.5, 0.9)]}
    split = {"rows": 100, "from": "2020-01-01", "to": "2023-12-31"}
    moves = {k: {"boundaries_that_cost": 0.01, "wickets_that_gained": 0.02, "quiet_balls_that_jumped": 0.0}
             for k in ("first_innings", "chase")}
    cfg.models.mkdir(parents=True)
    (cfg.models / "model_card.json").write_text(json.dumps({
        "champion": "xgboost", "metrics": {"xgboost": {"valid": scores, "test": scores, "train_seconds": 30.0}},
        "splits": {s: split for s in ("train", "valid", "test")}, "odd_moves": {"test": moves},
        "feature_importance": [{"feature": "pace_gap", "importance": 0.6}, {"feature": "a_new_one", "importance": 0.4}],
        "test_by_match_progress": [{"innings_no": i, "overs": o, "accuracy": 0.7} for i in (1, 2) for o in ("0-5", "5-10")]}))
    (cfg.models / "wpa_validation.json").write_text(json.dumps({
        "batting": {"wpa_per_ball_vs_true_skill": 0.4, "strike_rate_vs_true_skill": 0.3},
        "bowling": {"wpa_per_ball_vs_true_skill": 0.4, "economy_vs_true_skill": 0.1, "wickets_per_ball_vs_true_skill": 0.7},
        "clutch_batting": {"clutch_score_vs_true_clutch": 0.4}, "clutch_bowling": {"clutch_score_vs_true_clutch": 0.4}}))


def test_every_page_renders(app):
    cfg, open_app = app
    fill(cfg)
    at = open_app()
    for page, title in TITLES.items():
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception, f"{page}: {at.exception[0].message}"
        assert [t.value for t in at.title] == [title]


def test_a_match_without_a_winner_renders(app):
    cfg, open_app = app
    fill(cfg)
    at = open_app()
    at.selectbox[2].select("2").run()
    assert not at.exception
    assert [m.value for m in at.metric][:2] == ["Tie", "None"]


def test_an_empty_lakehouse_says_what_to_run(app):
    _, open_app = app
    at = open_app()
    for page in TITLES:
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception
        assert "make pipeline" in at.info[0].value
