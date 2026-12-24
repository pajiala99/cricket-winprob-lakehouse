"""The model must not depend on how the gold table is laid out, must only move the sensible way, and must report odd moves."""

import json

import pytest
import xgboost as xgb
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from cricklake.ml import train
from cricklake.ml.train import MODEL_DIR, ROW_KEY, canonical_order, odd_moves, tree_model
from cricklake.pipelines.features import DIRECTION, FEATURES, build_ball_state
from cricklake.pipelines.impact import score

SMALL = {"workers": 2, "n_estimators": 20, "max_depth": 3, "learning_rate": 0.3, "subsample": 0.8,
         "colsample_bynode": 0.5, "min_child_weight": 5}


@pytest.fixture(scope="module")
def balls(spark, lakehouse):
    cfg, _ = lakehouse
    return build_ball_state(spark, cfg).persist()


def shuffled(df, seed: int, partitions: int):
    return df.orderBy(F.rand(seed)).repartition(partitions)


def layout(df) -> list[list[tuple]]:
    return [[tuple(r) for r in part] for part in canonical_order(df.select(*ROW_KEY), 4).rdd.glom().collect()]


def booster(df) -> xgb.Booster:
    return tree_model(SMALL).fit(canonical_order(df, 2)).stages[-1].get_booster()


def test_canonical_order_ignores_input_layout(balls):
    assert layout(shuffled(balls, 1, 3)) == layout(shuffled(balls, 2, 5))


def test_trees_are_identical_for_reordered_input(balls):
    first, second = (booster(shuffled(balls, *how)).get_dump(with_stats=True) for how in ((1, 3), (2, 5)))
    assert len(first) == SMALL["n_estimators"] and first == second


def test_each_feature_only_moves_the_forecast_its_own_way(balls):
    model, states = booster(balls), balls.select(*FEATURES).toPandas().astype(float)
    before = model.predict(xgb.DMatrix(states))
    moved = set()
    for feature, direction in DIRECTION.items():
        change = direction * (model.predict(xgb.DMatrix(states.assign(**{feature: states[feature] + 6}))) - before)
        assert change.min() > -1e-6, f"raising {feature} moved the forecast the wrong way"
        if change.max() > 1e-6:
            moved.add(feature)
    assert len(moved) >= 5   # the check means nothing if the trees ignore the features


def test_odd_moves_finds_balls_that_make_no_sense(spark):
    # one chase: a four that costs 10 points, a four that gains, a wicket that "gains" 6, a dot ball that costs 12, a dot
    # ball that costs 1, a run-out after three runs (allowed to gain), then the winning hit (pinned, so left out)
    df = spark.createDataFrame([("m1", 2, 0, 0, 0, False, 60, 40, 8, 0.50),
                                ("m1", 2, 1, 4, 4, False, 56, 39, 8, 0.40),
                                ("m1", 2, 2, 4, 4, False, 52, 38, 8, 0.55),
                                ("m1", 2, 3, 0, 0, True, 52, 37, 7, 0.61),
                                ("m1", 2, 4, 0, 0, False, 52, 36, 7, 0.49),
                                ("m1", 2, 5, 0, 0, False, 52, 35, 7, 0.48),
                                ("m1", 2, 6, 3, 3, True, 49, 34, 6, 0.55),
                                ("m1", 2, 7, 4, 4, False, 0, 33, 6, 0.20)],
                               [*ROW_KEY, "runs_batter", "runs_total", "is_wicket", "runs_needed", "balls_remaining",
                                "wickets_in_hand", "win_prob"])
    assert odd_moves(df) == {"chase": {"boundaries": 2, "boundaries_that_cost": 0.5,
                                       "wickets": 1, "wickets_that_gained": 1.0,
                                       "quiet_balls": 2, "quiet_balls_that_jumped": 0.5}}


def test_training_saves_a_model_that_scores_balls(spark, lakehouse, balls, monkeypatch):
    cfg, _ = lakehouse
    ids = sorted(r.match_id for r in balls.select("match_id").distinct().collect())
    split = F.when(F.col("match_id").isin(ids[:4]), "train").when(F.col("match_id") == ids[4], "valid").otherwise("test")
    # the first training match counts as settled by the rain rule, so none of its balls may be used
    (balls.withColumn("split", split).withColumn("is_revised", F.col("match_id") == ids[0])
     .write.format("delta").mode("overwrite").save(cfg.table("gold", "ball_state")))
    monkeypatch.setattr(train, "get_settings", lambda: cfg)
    monkeypatch.setitem(cfg["model"], "xgboost", SMALL)
    result = train.run(spark)

    card = json.loads((cfg.models / "model_card.json").read_text())
    assert result["champion"] == card["champion"] and set(card["metrics"]) == {"xgboost", "logistic_regression"}
    usable = balls.filter(F.col("match_id").isin(ids[1:4]) & train.still_open()).count()
    assert card["splits"]["train"]["rows"] == usable
    assert abs(sum(f["importance"] for f in card["feature_importance"]) - 1) < 1e-9
    assert set(card["odd_moves"]["test"]) == {"first_innings", "chase"}

    scored = score(PipelineModel.load(str(cfg.models / MODEL_DIR)), balls)
    assert set(scored.columns) - set(balls.columns) == {"model_win_prob", "win_prob"}
    lowest, highest, blank = scored.select(F.min("win_prob"), F.max("win_prob"),
                                           F.count(F.when(F.col("win_prob").isNull(), 1))).first()
    assert 0 <= lowest < highest <= 1 and blank == 0
