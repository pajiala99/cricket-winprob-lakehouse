"""Train the ball-by-ball win-probability model: XGBoost on Spark, against a logistic regression from MLlib.

* Time-based split (train <= 2023, validate 2024, test 2025+): a match never spans two splits and the model
  is always judged on seasons it has never seen. The champion is picked on validation log loss.
* Trained and judged only on balls it is used for: the result is still open, and no rain rule rewrote the target.
* Metrics that matter for probabilities, not just classification: log loss, Brier (skill) score and
  expected calibration error, plus AUC and accuracy for reference.
* Metrics that matter for WPA: how often a single ball moves the forecast in a way that makes no sense (odd_moves).
* A model card (JSON) records metrics, calibration, feature importances, data splits and hyperparameters.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import Column, DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from xgboost.spark import SparkXGBClassifier

from cricklake.config import get_settings
from cricklake.pipelines.features import DIRECTION, FEATURES, LABEL, ONE_INNINGS_ONLY

log = logging.getLogger("cricklake.train")
EPS = 1e-6
MODEL_DIR = "win_prob"
ROW_KEY = ("match_id", "innings_no", "delivery_no")


def canonical_order(df: DataFrame, partitions: int) -> DataFrame:
    """Put every ball in the same partition and position, whatever the table's file layout or the core count.

    Row subsampling and split binning work partition by partition, so the same rows read in another order (a rebuilt
    gold table, a machine with more or fewer cores) would otherwise train a different model.
    """
    return df.repartition(partitions, "match_id").sortWithinPartitions(*ROW_KEY)


def still_open() -> Column:
    """The result is not known yet. Once a chase is over its forecast is pinned (impact.apply_terminal_states)."""
    return (F.col("innings_no") == 1) | ((F.col("balls_remaining") > 0) & (F.col("wickets_in_hand") > 0)
                                         & (F.col("runs_needed") > 0))


def tree_model(hp: dict) -> Pipeline:
    """Gradient-boosted trees that can only move the forecast the sensible way for each feature.

    XGBoost and not MLlib's GBTClassifier, which gives its first tree full weight and only the later ones the learning
    rate. That one tree's cut points turned into cliffs: a ball without a run could move the forecast by 59 points.
    """
    return Pipeline(stages=[SparkXGBClassifier(
        features_col=FEATURES, label_col=LABEL, num_workers=hp["workers"], n_estimators=hp["n_estimators"],
        max_depth=hp["max_depth"], learning_rate=hp["learning_rate"], subsample=hp["subsample"],
        colsample_bynode=hp["colsample_bynode"], min_child_weight=hp["min_child_weight"], tree_method="hist",
        monotone_constraints=DIRECTION, random_state=42, verbose_eval=False)])


def baseline_model() -> Pipeline:
    filled = {f: f"{f}_filled" for f in ONE_INNINGS_ONLY}        # a linear model cannot read blanks
    fill = ", ".join(f"coalesce({f}, 0D) AS {name}" for f, name in filled.items())
    return Pipeline(stages=[
        SQLTransformer(statement=f"SELECT *, {fill} FROM __THIS__"),
        VectorAssembler(inputCols=[filled.get(f, f) for f in FEATURES], outputCol="features"),
        StandardScaler(inputCol="features", outputCol="scaled_features"),
        LogisticRegression(labelCol=LABEL, featuresCol="scaled_features", maxIter=200, regParam=1e-4)])


def feature_importance(model, name: str) -> list[dict]:
    """Share of the model's work done by each feature, largest first."""
    last = model.stages[-1]
    if name == "xgboost":
        gain = last.get_booster().get_score(importance_type="total_gain")
        weights = [gain.get(f, 0.0) for f in FEATURES]
    else:
        weights = [abs(w) for w in last.coefficients.toArray()]
    total = sum(weights) or 1.0
    return sorted(({"feature": f, "importance": float(w / total)} for f, w in zip(FEATURES, weights, strict=True)),
                  key=lambda d: -d["importance"])


def with_win_prob(pred: DataFrame) -> DataFrame:
    return pred.withColumn("win_prob", vector_to_array("probability").getItem(1))


def evaluate(pred: DataFrame) -> dict:
    y = F.col(LABEL).cast("double")
    p = F.least(F.greatest(F.col("win_prob"), F.lit(EPS)), F.lit(1 - EPS))
    agg = pred.select(
        F.avg(-(y * F.log(p) + (1 - y) * F.log(1 - p))).alias("log_loss"),
        F.avg((F.col("win_prob") - y) ** 2).alias("brier"),
        F.avg(((F.col("win_prob") >= 0.5).cast("double") == y).cast("double")).alias("accuracy"),
        F.avg(y).alias("base_rate"),
        F.count("*").alias("rows"),
    ).first()
    auc = BinaryClassificationEvaluator(labelCol=LABEL, rawPredictionCol="rawPrediction").evaluate(pred)
    bins = (pred.withColumn("bin", F.least(F.floor(F.col("win_prob") * 10), F.lit(9)).cast("int"))
            .groupBy("bin").agg(F.avg("win_prob").alias("mean_predicted"), F.avg(y).alias("observed_win_rate"),
                                F.count("*").alias("n"))
            .orderBy("bin").collect())
    n = sum(b["n"] for b in bins)
    ece = sum(b["n"] / n * abs(b["mean_predicted"] - b["observed_win_rate"]) for b in bins)
    reference = agg["base_rate"] * (1 - agg["base_rate"])
    return {
        "log_loss": agg["log_loss"], "brier": agg["brier"], "brier_skill_score": 1 - agg["brier"] / reference,
        "auc": auc, "accuracy": agg["accuracy"], "ece": ece, "rows": agg["rows"],
        "calibration": [b.asDict() for b in bins],
    }


def by_progress(pred: DataFrame) -> list[dict]:
    """How sharp is the model as the match unfolds? Metrics per innings and 5-over stage."""
    y = F.col(LABEL).cast("double")
    p = F.least(F.greatest(F.col("win_prob"), F.lit(EPS)), F.lit(1 - EPS))
    rows = (pred.withColumn("stage", F.least(F.floor(F.col("legal_balls") / 30), F.lit(3)).cast("int"))
            .groupBy("innings_no", "stage")
            .agg(F.avg(-(y * F.log(p) + (1 - y) * F.log(1 - p))).alias("log_loss"),
                 F.avg((F.col("win_prob") - y) ** 2).alias("brier"),
                 F.avg(((F.col("win_prob") >= 0.5).cast("double") == y).cast("double")).alias("accuracy"),
                 F.count("*").alias("n"))
            .orderBy("innings_no", "stage").collect())
    return [{**r.asDict(), "overs": f"{r['stage'] * 5}-{r['stage'] * 5 + 5}"} for r in rows]


def odd_moves(pred: DataFrame) -> dict:
    """Balls that move the forecast in a way no cricket follower would accept, as a share of such balls, per innings.

    boundaries_that_cost     a four or six that lowers the batting side's chance by 5 points or more
    wickets_that_gained      a wicket, with no run completed, that raises it by 5 points or more
    quiet_balls_that_jumped  no run, no wicket, five overs or more to go, and it still moves by 10 points or more

    WPA pays players for each ball's change in win probability, so a model can score well overall and still be wrong
    for WPA. Balls that end a chase are left out: those results are pinned.
    """
    seq = Window.partitionBy("match_id", "innings_no").orderBy("delivery_no")
    boundary = (F.col("runs_batter") >= 4) & ~F.col("is_wicket")
    wicket = F.col("is_wicket") & (F.col("runs_total") == 0)
    quiet = (F.col("runs_total") == 0) & ~F.col("is_wicket") & (F.col("balls_remaining") >= 30)
    moves = (pred.withColumn("move", F.col("win_prob") - F.lag("win_prob").over(seq))
             .filter(F.col("move").isNotNull() & still_open()))

    def share(which: Column, odd: Column) -> Column:
        return F.avg(F.when(which, odd.cast("double")))

    rows = moves.groupBy("innings_no").agg(
        F.count(F.when(boundary, 1)).alias("boundaries"),
        share(boundary, F.col("move") <= -0.05).alias("boundaries_that_cost"),
        F.count(F.when(wicket, 1)).alias("wickets"),
        share(wicket, F.col("move") >= 0.05).alias("wickets_that_gained"),
        F.count(F.when(quiet, 1)).alias("quiet_balls"),
        share(quiet, F.abs("move") >= 0.10).alias("quiet_balls_that_jumped"),
    ).collect()
    return {"chase" if r["innings_no"] == 2 else "first_innings":
            {k: v for k, v in r.asDict().items() if k != "innings_no"} for r in sorted(rows, key=lambda r: r["innings_no"])}


def run(spark: SparkSession) -> dict:
    cfg = get_settings()
    hp = cfg["model"]["xgboost"]
    data = (spark.read.format("delta").load(cfg.table("gold", "ball_state"))
            .filter(F.col(LABEL).isNotNull() & ~F.col("is_revised") & still_open())
            .select(*FEATURES, LABEL, "split", "match_id", "match_date", "delivery_no", "runs_batter", "runs_total",
                    "is_wicket", "wickets_in_hand")
            .transform(lambda df: canonical_order(df, cfg["spark"]["shuffle_partitions"]))
            .persist())
    counts = {r["split"]: r["count"] for r in data.groupBy("split").count().collect()}
    date_ranges = {r["split"]: (str(r["lo"]), str(r["hi"])) for r in
                   data.groupBy("split").agg(F.min("match_date").alias("lo"), F.max("match_date").alias("hi")).collect()}
    train, valid, test = (data.filter(F.col("split") == s) for s in ("train", "valid", "test"))
    log.info("Training rows by split: %s", {k: f"{v:,}" for k, v in counts.items()})

    candidates = {   # one partition per XGBoost worker, so that Spark does not deal the rows out again
        "xgboost": (tree_model(hp), canonical_order(train, hp["workers"])),
        "logistic_regression": (baseline_model(), train),
    }
    fitted, report = {}, {}
    for name, (pipeline, rows) in candidates.items():
        started = time.time()
        model = pipeline.fit(rows)
        fitted[name] = model
        report[name] = {
            "train_seconds": round(time.time() - started, 1),
            "valid": evaluate(with_win_prob(model.transform(valid))),
            "test": evaluate(with_win_prob(model.transform(test))),
        }
        t = report[name]["test"]
        log.info("%-20s test log_loss=%.4f brier=%.4f auc=%.4f ece=%.4f (%.0fs)", name, t["log_loss"], t["brier"],
                 t["auc"], t["ece"], report[name]["train_seconds"])

    champion = min(report, key=lambda k: report[k]["valid"]["log_loss"])
    best = fitted[champion]
    cfg.models.mkdir(parents=True, exist_ok=True)
    best.write().overwrite().save(str(cfg.models / MODEL_DIR))

    card = {
        "model_name": "ball_by_ball_win_probability",
        "version": datetime.now(UTC).strftime("%Y%m%dT%H%M%S"),
        "champion": champion,
        "label": f"{LABEL} (1 = batting side goes on to win)",
        "features": FEATURES,
        "splits": {s: {"rows": counts.get(s, 0), "from": date_ranges.get(s, (None,))[0],
                       "to": date_ranges.get(s, (None, None))[1]} for s in ("train", "valid", "test")},
        "hyperparameters": hp,
        "metrics": report,
        "test_by_match_progress": by_progress(with_win_prob(best.transform(test))),
        "odd_moves": {name: odd_moves(with_win_prob(best.transform(split)))
                      for name, split in (("valid", valid), ("test", test))},
        "feature_importance": feature_importance(best, champion),
    }
    (cfg.models / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
    with open(cfg.models / "registry.jsonl", "a") as fh:
        t = report[champion]["test"]
        fh.write(json.dumps({"version": card["version"], "champion": champion, "test_log_loss": t["log_loss"],
                             "test_brier": t["brier"], "test_auc": t["auc"], "test_ece": t["ece"]}) + "\n")
    data.unpersist()
    t = report[champion]["test"]
    log.info("Champion: %s -> saved to %s", champion, cfg.models / MODEL_DIR)
    for innings, odd in card["odd_moves"]["test"].items():
        log.info("Odd moves, %s: %s", innings, {k: f"{100 * v:.2f}%" for k, v in odd.items() if isinstance(v, float)})
    return {"champion": champion, "test_log_loss": round(t["log_loss"], 4), "test_brier": round(t["brier"], 4),
            "test_auc": round(t["auc"], 4), "test_ece": round(t["ece"], 4)}


if __name__ == "__main__":
    from cricklake.spark import get_spark

    run(get_spark("train"))
