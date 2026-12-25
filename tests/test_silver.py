import copy

from pyspark.sql import functions as F

from cricklake.pipelines import silver
from tests.conftest import bronze_frame, make_settings


def _balls(doc):
    return sum(len(o["deliveries"]) for inn in doc["innings"] for o in inn["overs"])


def test_silver_explodes_every_ball(spark, lakehouse):
    cfg, docs = lakehouse
    deliveries = spark.read.format("delta").load(cfg.table("silver", "deliveries"))
    assert deliveries.count() == sum(_balls(d) for d in docs)
    matches = spark.read.format("delta").load(cfg.table("silver", "matches"))
    assert matches.count() == len(docs)
    assert deliveries.filter("NOT is_super_over").agg(F.max("legal_ball_no")).first()[0] == 120


def ball(batter="A", bowler="Z", bat=0, wickets=(), **extras) -> dict:
    more = sum(v for k, v in extras.items() if k != "non_boundary")
    runs = {"batter": bat, "extras": more, "total": bat + more, "non_boundary": extras.pop("non_boundary", None)}
    return {"batter": batter, "bowler": bowler, "non_striker": "B", "runs": runs, "extras": extras,
            "wickets": [{"kind": kind, "player_out": who} for kind, who in wickets]}


def scorecard(match_id: str, *innings: dict, outcome: dict, day="2025-05-01", season="2025", **info) -> dict:
    event = {"name": info.pop("event", "Test Cup"), "group": info.pop("group", None)}
    return {"match_id": match_id, "meta": {"revision": 1}, "innings": list(innings), "info": {
        "teams": ["North", "South"], "dates": [day], "season": season, "event": event, "gender": "male",
        "venue": "Oval", "match_type": "T20", "team_type": "club", "balls_per_over": 6, "overs": 20, "outcome": outcome,
        "registry": {"people": {who: who.lower() for who in "ABCZ"}}, **info}}


def test_scores_follow_the_laws(spark, tmp_path):
    """The small print that a plain count gets wrong, each case taken from a real scorecard."""
    first = {"team": "North", "penalty_runs": {"post": 5}, "overs": [
        {"over": 0, "deliveries": [ball(bat=6), ball(bat=6, non_boundary=True), ball(noballs=1), ball(wides=2),
                                   ball(legbyes=4), ball(wickets=[("retired hurt", "A")]), ball("C"), ball("C"),
                                   ball("C", bat=1)]},
        {"over": 1, "deliveries": [ball("C", wickets=[("run out", "C"), ("retired out", "B")]),
                                   ball(wickets=[("bowled", "A")])]}]}
    chase = {"team": "South", "target": {"overs": 15, "runs": 26}, "overs": [{"over": 0, "deliveries": [ball(bat=4)]}]}
    pakistan = {"event": "Pakistan Super League", "season": "2020/21"}
    docs = [scorecard("1", first, chase, outcome={"winner": "North", "by": {"runs": 21}}),
            scorecard("2", first, chase, outcome={"winner": "North", "method": "D/L"}, day="2021-03-01", **pakistan),
            scorecard("3", first, outcome={"result": "tie", "bowl_out": "South"}, day="2020-11-17", overs=50, **pakistan)]
    cfg = make_settings(tmp_path)
    silver.process_batch(bronze_frame(spark, docs, tmp_path / "batch.ndjson"), 0, cfg, aliases=None)

    matches = {m.match_id: m for m in spark.read.format("delta").load(cfg.table("silver", "matches")).collect()}
    # both sides knew about the 15 overs, unless the rain rule was used, and no T20 has 50, whatever the file says
    assert [matches[i].scheduled_overs for i in "123"] == [15, 20, 20]
    # a tournament that stopped for months is one season again
    assert [matches[i].season for i in "123"] == ["2025", "2021", "2020"]
    # a bowl-out has a winner, as in India against Pakistan in 2007
    assert matches["3"].winner == "South"

    balls = (spark.read.format("delta").load(cfg.table("silver", "deliveries"))
             .filter("match_id = '1' AND innings_no = 1").orderBy("delivery_no").toPandas())
    assert list(balls.legal_ball_no) == [1, 2, 2, 2, 3, 4, 5, 6, 6, 7, 8]    # a seventh ball adds nothing
    assert list(balls.wickets) == [0] * 9 + [2, 1]                           # retired hurt is not out
    assert list(balls.wicket_kind.dropna()) == ["run out", "bowled"] and balls.bowler_wicket.sum() == 1
    assert balls.runs_total.sum() == 25 and balls.penalty.sum() == 5         # the target was 26
    assert balls.runs_conceded.sum() == 16                                   # leg byes and penalty runs are nobody's
    assert balls.is_faced.sum() == 10 and balls.is_six.sum() == 1            # a no-ball is faced, a run six is no boundary


def test_one_name_per_ground(spark):
    """A city, a sponsor or a full stop doesn't split a ground, and two cities' grounds of one name stay apart."""
    expected = [("Patiala Stadium, Patiala", "Patiala", "Patiala Stadium"), ("Shimla Oval", "Shimla", "Shimla Oval"),
                ("M.Chinnaswamy Stadium", "Bengaluru", "M Chinnaswamy Stadium"),
                ("Feroz Shah Kotla", None, "Arun Jaitley Stadium"),
                ("County Ground", "Bristol", "County Ground, Bristol"),
                ("County Ground, Derby", "Derby", "County Ground, Derby"),
                ("National Stadium, Karachi", "Karachi", "National Stadium, Karachi"),
                ("National Stadium", "Hamilton", "Bermuda National Stadium")]
    rows = spark.createDataFrame(expected, "venue string, city string, ground string")
    named = rows.select("ground", silver.ground_name(F.col("venue"), F.col("city")).alias("named")).collect()
    assert [r.named for r in named] == [r.ground for r in named]


def test_names_file_gives_each_name_one_meaning():
    for kind in ("grounds", "competitions"):
        others = [other for listed in silver.NAMES[kind].values() for other in listed]
        assert len(others) == len(set(others)) and not set(others) & set(silver.NAMES[kind])


def test_revision_replaces_match_atomically(spark, tmp_path, lakehouse):
    cfg, docs = lakehouse
    revised = copy.deepcopy(docs[0])
    revised["meta"]["revision"] = 2
    last_over = revised["innings"][1]["overs"][-1]
    last_over["deliveries"] = last_over["deliveries"][:-1] or last_over["deliveries"]
    expected = _balls(revised)

    stale = copy.deepcopy(docs[1])  # same revision as already loaded -> must be ignored
    silver.process_batch(bronze_frame(spark, [revised, stale], tmp_path / "batch1.ndjson"), 1, cfg, aliases=None)

    matches = spark.read.format("delta").load(cfg.table("silver", "matches"))
    deliveries = spark.read.format("delta").load(cfg.table("silver", "deliveries"))
    assert matches.filter("match_id = '9000'").first()["revision"] == 2
    assert deliveries.filter("match_id = '9000'").count() == expected
    assert matches.count() == len(docs)
    assert deliveries.select("match_id", "innings_no", "delivery_no").distinct().count() == deliveries.count()
