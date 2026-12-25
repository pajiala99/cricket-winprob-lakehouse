"""Gold feature layer: the match state after every ball, labelled with the final result.

gold.ball_state      one row per ball + one "start of innings" row (delivery_no = 0) per innings.
                     Feeds model training, batch win-probability scoring and WPA.
gold.venue_par_latest  rolling par score per venue, used by the live scorer.

Column definitions are mirrored by the streaming state machine (cricklake.streaming.state) and a unit
test asserts both produce identical features for the same match (train/serve parity).
"""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from cricklake.config import Settings, get_settings

log = logging.getLogger("cricklake.features")

FEATURES = [
    "innings_no", "legal_balls", "balls_remaining", "cum_runs", "cum_wickets", "runs_last_30", "wickets_last_30",
    "smoothed_run_rate", "venue_par", "is_female",
    "par_pace_gap",                                                              # first innings only
    "target", "runs_needed", "required_rate", "pace_gap", "target_gap",          # chase only
]
# Which way a feature may move the batting side's forecast when nothing else changes: more runs never hurt, more wickets
# never help. The trees are held to this, so noise in a few matches cannot teach them otherwise. The features left out
# (innings, ground par, women's match) can go either way.
DIRECTION = {
    "legal_balls": -1, "balls_remaining": 1, "cum_runs": 1, "cum_wickets": -1, "runs_last_30": 1, "wickets_last_30": -1,
    "smoothed_run_rate": 1, "par_pace_gap": 1, "target": -1, "runs_needed": -1, "required_rate": -1, "pace_gap": 1,
    "target_gap": -1,
}
# Left blank in the innings where the question makes no sense. An in-range placeholder would be read as a real chase in
# that state: 0 for "runs ahead of the pace" once marked every first innings as exactly on it.
ONE_INNINGS_ONLY = ("par_pace_gap", "pace_gap", "target_gap")
LABEL = "batting_team_won"
DEFAULT_PAR = 160.0
PAR_WINDOW = 20          # matches
RECENT_WINDOW = 30       # deliveries
# A plain run rate is wild early on: a four off the first ball is 24 an over, and trees that split on it learned to
# distrust a good start. smoothed_run_rate counts this many overs at the ground's usual rate before the real ones.
RATE_PRIOR_OVERS = 3

IDENTITY = ["match_id", "match_date", "season", "season_year", "event_name", "gender", "venue", "innings_no",
            "batting_team", "bowling_team", "winner", "result_type"]


def overs_to_balls(col):
    """Cricket notation: 16.4 overs = 16 overs and 4 balls = 100 balls."""
    return (F.floor(col) * 6 + F.round((col - F.floor(col)) * 10)).cast("int")


def name_seasons(matches: DataFrame) -> DataFrame:
    """Name every season after the year it was played in: the IPL filed under 2009/10 was the IPL of 2010.

    Its first four characters alone would put it in one table with the IPL of 2009. A season over New Year keeps both
    years (2011/12), and so do two of one competition in the same year.
    """
    season = Window.partitionBy("event_name", "gender", "season")
    first, last = (F.year(day("match_date").over(season)) for day in (F.min, F.max))
    same_year = Window.partitionBy("event_name", "gender", "_year")
    alone = F.size(F.collect_set("season").over(same_year)) == 1
    return (matches.withColumn("_year", F.when(first == last, first).cast("string"))
            .withColumn("season", F.when(alone & F.col("_year").isNotNull(), F.col("_year")).otherwise(F.col("season")))
            .drop("_year"))


def venue_par(matches: DataFrame, deliveries: DataFrame) -> DataFrame:
    """As-of par score: mean first-innings total of the previous 20 completed innings at the venue.

    Strictly uses matches *before* the current one (rowsBetween(-20, -1)) so no future data leaks in.
    """
    first = (deliveries.filter("innings_no = 1").groupBy("match_id")
             .agg(F.sum("runs_total").alias("first_innings_runs"), F.max("legal_ball_no").alias("first_innings_balls"),
                  F.sum("wickets").alias("first_innings_wickets")))
    m = (matches.select("match_id", "match_date", "venue", "gender", "event_name", "scheduled_overs")
         .join(first, "match_id", "left"))
    complete = (F.coalesce("scheduled_overs", F.lit(20)) == 20) & (
        (F.col("first_innings_balls") >= 114) | (F.col("first_innings_wickets") >= 10))
    runs = F.when(complete, F.col("first_innings_runs"))
    order = ["match_date", "match_id"]
    w_venue = Window.partitionBy("venue", "gender").orderBy(*order).rowsBetween(-PAR_WINDOW, -1)
    w_event = Window.partitionBy("event_name", "gender").orderBy(*order).rowsBetween(-3 * PAR_WINDOW, -1)
    return (m.withColumn("_runs", runs)
            .withColumn("venue_avg", F.avg("_runs").over(w_venue))
            .withColumn("venue_n", F.count("_runs").over(w_venue))
            .withColumn("event_avg", F.avg("_runs").over(w_event))
            .withColumn("venue_par", F.when(F.col("venue_n") >= 5, F.col("venue_avg"))
                        .otherwise(F.coalesce(F.col("event_avg"), F.lit(DEFAULT_PAR))))
            .select("match_id", "venue", "gender", "event_name", "match_date", "_runs", "venue_par"))


def add_state_features(df: DataFrame) -> DataFrame:
    """Derive model features from the running totals (cum_runs, cum_wickets, legal_balls, last-30 window)."""
    inn2 = F.col("innings_no") == 2
    max_balls = F.when(inn2, F.coalesce(overs_to_balls(F.col("target_overs")), F.lit(120))) \
                 .otherwise(F.coalesce(F.col("scheduled_overs"), F.lit(20)) * 6)
    target = F.when(inn2, F.coalesce(F.col("target_runs"), F.col("first_innings_total") + 1))
    df = (
        df.withColumn("max_balls", max_balls.cast("int"))
        .withColumn("balls_remaining", F.greatest(F.col("max_balls") - F.col("legal_balls"), F.lit(0)))
        .withColumn("wickets_in_hand", 10 - F.col("cum_wickets"))
        .withColumn("run_rate", F.coalesce(F.try_divide(F.col("cum_runs") * 6.0, F.col("legal_balls")), F.lit(0.0)))
        .withColumn("venue_par", F.coalesce(F.col("venue_par"), F.lit(DEFAULT_PAR)).cast("double"))
        .withColumn("target", F.coalesce(target, F.lit(-1)).cast("int"))
        .withColumn("runs_needed", F.when(inn2, F.col("target") - F.col("cum_runs")).otherwise(F.lit(-1)))
    )
    rrr = F.when(F.col("runs_needed") <= 0, F.lit(0.0)).otherwise(
        F.least(F.coalesce(F.try_divide(F.col("runs_needed") * 6.0, F.col("balls_remaining")), F.lit(36.0)),
                F.lit(36.0)))
    return (
        df.withColumn("required_rate", F.when(inn2, rrr).otherwise(F.lit(-1.0)))
        .withColumn("smoothed_run_rate", (F.col("cum_runs") + F.col("venue_par") / 20 * RATE_PRIOR_OVERS) * 6
                    / (F.col("legal_balls") + 6 * RATE_PRIOR_OVERS))
        # runs ahead of the pace that the ground's usual score (made in 20 overs), or the target, asks for
        .withColumn("par_pace_gap", F.when(~inn2, F.col("cum_runs") - F.col("venue_par") * F.col("legal_balls") / 120))
        .withColumn("pace_gap", F.when(inn2, F.col("cum_runs") - F.col("target") * F.col("legal_balls")
                                       / F.col("max_balls")))
        .withColumn("target_gap", F.when(inn2, F.col("target") - F.col("venue_par") * F.col("max_balls") / 120))
        .withColumn("is_female", F.coalesce((F.col("gender") == "female").cast("int"), F.lit(0)))
        .withColumn(LABEL, F.when(F.col("result_type").isin("no result", "draw") | F.col("winner").isNull(),
                                  F.lit(None).cast("int"))
                    .otherwise((F.col("winner") == F.col("batting_team")).cast("int")))
    )


def build_ball_state(spark: SparkSession, cfg: Settings) -> DataFrame:
    types = cfg["model"]["match_types"]
    # Twenty20 with six-ball overs only (real data also holds formats like The Hundred), shortened by rain or not
    matches = (name_seasons(spark.read.format("delta").load(cfg.table("silver", "matches")))
               .filter(F.col("match_type").isin(types) & (F.col("balls_per_over") == 6)
                       & (F.coalesce(F.col("scheduled_overs"), F.lit(20)) <= 20)))
    deliveries = (spark.read.format("delta").load(cfg.table("silver", "deliveries"))
                  .filter(F.col("match_type").isin(types) & ~F.col("is_super_over") & F.col("innings_no").isin(1, 2)))
    par = venue_par(matches, deliveries)
    first_total = deliveries.filter("innings_no = 1").groupBy("match_id").agg(
        F.sum("runs_total").alias("first_innings_total"))

    awarded = F.coalesce(F.col("method") == "Awarded", F.lit(False))
    base = (deliveries
            .join(F.broadcast(matches.select("match_id", "season", "winner", "result_type", "scheduled_overs",
                                             F.col("method").isNotNull().alias("is_revised"),
                                             (F.col("result_type").isin("win", "tie") & ~awarded).alias("played_out"))),
                  "match_id")
            .join(F.broadcast(first_total), "match_id", "left")
            .join(F.broadcast(par.select("match_id", "venue_par")), "match_id", "left"))

    seq = Window.partitionBy("match_id", "innings_no").orderBy("delivery_no")
    running = seq.rowsBetween(Window.unboundedPreceding, Window.currentRow)
    recent = seq.rowsBetween(-(RECENT_WINDOW - 1), Window.currentRow)
    # is_revised: the rain rule (or the umpires) set the result, so the recorded target was not known during the chase
    context = ["target_runs", "target_overs", "scheduled_overs", "first_innings_total", "venue_par", "is_revised"]
    counts = ["runs_batter", "runs_total", "runs_conceded", "wickets"]
    flags = ["is_legal", "is_faced", "is_wicket", "is_four", "is_six", "bowler_wicket"]
    ball_cols = ["delivery_no", "over_no", "phase", "batter", "batter_id", "bowler", "bowler_id", *counts, *flags]

    balls = base.select(
        *IDENTITY, *context, *ball_cols,
        F.sum("runs_total").over(running).cast("int").alias("cum_runs"),
        F.least(F.sum("wickets").over(running), F.lit(10)).cast("int").alias("cum_wickets"),
        F.col("legal_ball_no").cast("int").alias("legal_balls"),
        F.sum("runs_total").over(recent).cast("int").alias("runs_last_30"),
        F.sum("wickets").over(recent).cast("int").alias("wickets_last_30"),
        # the ball after which the result was known: the last of the chase, unless the match was given up or awarded
        (F.col("played_out") & (F.col("innings_no") == 2) & F.lead("delivery_no").over(seq).isNull())
        .alias("is_match_end"),
    )
    starts = base.filter("delivery_no = 1").select(
        *IDENTITY, *context,
        F.lit(0).alias("delivery_no"), F.lit(0).alias("over_no"), F.lit("start").alias("phase"),
        *[F.lit(None).cast("string").alias(c) for c in ("batter", "batter_id", "bowler", "bowler_id")],
        *[F.lit(0).alias(c) for c in counts],
        *[F.lit(False).alias(c) for c in (*flags, "is_match_end")],
        *[F.lit(0).alias(c) for c in ("cum_runs", "cum_wickets", "legal_balls", "runs_last_30", "wickets_last_30")],
    )
    model_cfg = cfg["model"]
    split = (F.when(F.col("match_date") <= F.lit(model_cfg["train_until"]).cast("date"), "train")
             .when(F.col("match_date") <= F.lit(model_cfg["valid_until"]).cast("date"), "valid")
             .otherwise("test"))
    return add_state_features(balls.unionByName(starts)).withColumn("split", split)


def run(spark: SparkSession) -> dict:
    cfg = get_settings()
    state = build_ball_state(spark, cfg)
    (state.write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .partitionBy("season_year").save(cfg.table("gold", "ball_state")))

    # latest par per venue for the live scorer (includes the most recent match, unlike the as-of par)
    matches = spark.read.format("delta").load(cfg.table("silver", "matches"))
    deliveries = spark.read.format("delta").load(cfg.table("silver", "deliveries")).filter(
        "NOT is_super_over AND innings_no IN (1, 2)")
    par = venue_par(matches, deliveries).filter(F.col("_runs").isNotNull())
    latest = Window.partitionBy("venue", "gender").orderBy(F.col("match_date").desc(), F.col("match_id").desc())
    (par.withColumn("_rn", F.row_number().over(latest))
     .filter(F.col("_rn") <= PAR_WINDOW)
     .groupBy("venue", "gender").agg(F.avg("_runs").alias("venue_par"), F.count("*").alias("innings_sample"))
     .write.format("delta").mode("overwrite").option("overwriteSchema", "true")
     .save(cfg.table("gold", "venue_par_latest")))

    out = spark.read.format("delta").load(cfg.table("gold", "ball_state"))
    stats = {row["split"]: row["count"] for row in out.groupBy("split").count().collect()}
    log.info("gold.ball_state rows by split: %s", {k: f"{v:,}" for k, v in sorted(stats.items())})
    return {"ball_state_rows": sum(stats.values()), **{f"rows_{k}": v for k, v in stats.items()}}


if __name__ == "__main__":
    from cricklake.spark import get_spark

    run(get_spark("features"))
