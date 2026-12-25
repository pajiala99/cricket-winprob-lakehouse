"""Classic analytics marts built straight from silver (no model involved).

gold.team_standings        league table per season and group: results, points, net run rate, champion
gold.venue_stats           per ground: average first-innings score, chase success, toss impact
gold.season_scoring        average first-innings score per competition and season (era inflation)
gold.batting_phase_stats   strike rate, boundary % and dot % by phase (powerplay / middle / death)
gold.bowling_phase_stats   economy, dot % and wickets by phase
"""

from __future__ import annotations

import logging

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from cricklake.config import get_settings
from cricklake.pipelines.features import name_seasons, overs_to_balls

log = logging.getLogger("cricklake.marts")


def team_standings(matches: DataFrame, deliveries: DataFrame) -> DataFrame:
    """One table per season, or per group where there were groups, worked out like the official ones.

    Two points for a win, one each for a tie or no result. Level on points, more wins come first, then net run rate:
    runs scored an over minus runs conceded an over. By the playing conditions, the side batting first counts as having
    made one run less than the target in all the overs of the chase, which covers a side bowled out early and the rain
    rule in one. The chasing side counts the balls it used if it got there, and all its overs if it did not.
    """
    keys = ["event_name", "season", "group_name"]
    league = matches.fillna("", ["group_name"]).filter("stage IS NULL OR group_name <> ''")
    awarded = F.coalesce(F.col("method") == "Awarded", F.lit(False))
    innings = deliveries.filter("innings_no IN (1, 2) AND NOT is_super_over")
    first = innings.filter("innings_no = 1").groupBy("match_id").agg(F.sum("runs_total").alias("first_runs"))
    chases = (innings.filter("innings_no = 2").groupBy("match_id")
              .agg(F.first("batting_team").alias("chasing"), F.first("bowling_team").alias("batted_first"),
                   F.sum("runs_total").alias("runs"), F.max("legal_ball_no").alias("used"),
                   F.max("target_runs").alias("target"), F.max(overs_to_balls(F.col("target_overs"))).alias("quota"))
              .join(first, "match_id")
              .join(league.filter(F.col("result_type").isin("win", "tie") & ~awarded)
                    .select("match_id", *keys, "scheduled_overs"), "match_id")
              .withColumn("target", F.coalesce("target", F.col("first_runs") + 1))
              .withColumn("quota", F.coalesce("quota", F.col("scheduled_overs") * 6))
              .withColumn("balls", F.when(F.col("runs") >= F.col("target"), F.col("used")).otherwise(F.col("quota"))))
    one_side = chases.select(*keys, F.col("batted_first").alias("team"),
                             (F.col("target") - 1).alias("scored"), F.col("quota").alias("faced"),
                             F.col("runs").alias("conceded"), F.col("balls").alias("bowled"))
    other_side = chases.select(*keys, F.col("chasing").alias("team"),
                               F.col("runs").alias("scored"), F.col("balls").alias("faced"),
                               (F.col("target") - 1).alias("conceded"), F.col("quota").alias("bowled"))
    run_rates = one_side.unionByName(other_side).groupBy(*keys, "team").agg(
        (F.try_divide(F.sum("scored") * 6.0, F.sum("faced")) - F.try_divide(F.sum("conceded") * 6.0, F.sum("bowled")))
        .alias("net_run_rate"))
    result, winner = F.col("result_type"), F.col("winner")
    results = (league.select(*keys, F.explode(F.array("team_1", "team_2")).alias("team"), "winner", "result_type")
               .groupBy(*keys, "team").agg(
                   F.count("*").alias("played"),
                   F.count_if(winner == F.col("team")).alias("won"),
                   F.count_if(winner != F.col("team")).alias("lost"),
                   F.count_if((result == "tie") & winner.isNull()).alias("tied"),
                   F.count_if(result == "no result").alias("no_result")))
    champions = (matches.filter("stage = 'Final' AND winner IS NOT NULL")
                 .select("event_name", "season", F.col("winner").alias("team"), F.lit(True).alias("is_champion"))
                 .distinct())
    rank = Window.partitionBy(*keys).orderBy(*(F.col(c).desc() for c in ("points", "won", "net_run_rate")))
    return (results.join(run_rates, [*keys, "team"], "left")
            .join(champions, ["event_name", "season", "team"], "left")
            .withColumn("points", 2 * F.col("won") + F.col("tied") + F.col("no_result"))
            .withColumn("is_champion", F.coalesce(F.col("is_champion"), F.lit(False)))
            .withColumn("position", F.row_number().over(rank))
            .select(*keys, "position", "team", "played", "won", "lost", "tied", "no_result", "points",
                    F.round("net_run_rate", 3).alias("net_run_rate"), "is_champion"))


def venue_stats(matches: DataFrame, deliveries: DataFrame) -> tuple[DataFrame, DataFrame]:
    base = deliveries.filter("NOT is_super_over")
    first = base.filter("innings_no = 1").groupBy("match_id").agg(F.sum("runs_total").alias("first_innings_runs"))
    chasing = base.filter("innings_no = 2").groupBy("match_id").agg(F.first("batting_team").alias("chasing_team"))
    decided = (matches.filter("result_type IN ('win', 'tie')")
               .join(first, "match_id").join(chasing, "match_id"))
    venues = (decided.groupBy("venue", "gender").agg(
        F.count("*").alias("matches"),
        F.round(F.avg("first_innings_runs"), 1).alias("avg_first_innings"),
        F.max("first_innings_runs").alias("highest_first_innings"),
        F.round(100 * F.avg((F.col("winner") == F.col("chasing_team")).cast("double")), 1).alias("chase_win_pct"),
        F.round(100 * F.avg((F.col("winner") == F.col("toss_winner")).cast("double")), 1).alias("toss_winner_win_pct"),
        F.round(100 * F.avg((F.col("toss_decision") == "field").cast("double")), 1).alias("chose_to_field_pct"),
    ).filter("matches >= 10"))
    seasons = decided.groupBy("event_name", "gender", "season").agg(
        F.count("*").alias("matches"),
        F.round(F.avg("first_innings_runs"), 1).alias("avg_first_innings"),
        F.round(100 * F.avg((F.col("winner") == F.col("chasing_team")).cast("double")), 1).alias("chase_win_pct"))
    return venues, seasons


def phase_stats(deliveries: DataFrame) -> tuple[DataFrame, DataFrame]:
    d = deliveries.filter("NOT is_super_over")
    boundary, dot = F.col("is_four") | F.col("is_six"), (F.col("runs_batter") == 0) & F.col("is_faced")
    counts = {"runs": F.col("runs_batter"), "balls": F.col("is_faced").cast("int"), "dismissals": F.lit(0),
              "boundaries": boundary.cast("int"), "dots": dot.cast("int")}
    at_bat = d.select(F.col("batter_id").alias("player_id"), F.col("batter").alias("player_name"), "gender", "phase",
                      "match_date", *[c.alias(name) for name, c in counts.items()])
    # counted on its own, because a batter can be run out at the other end
    out = d.select(F.col("player_out_id").alias("player_id"), F.col("player_out").alias("player_name"), "gender",
                   "phase", "match_date", *[F.lit(int(name == "dismissals")).alias(name) for name in counts])
    batting = (at_bat.unionByName(out).filter(F.col("player_id").isNotNull())
               .groupBy("player_id", "gender", "phase").agg(
                   F.max_by("player_name", "match_date").alias("player_name"), *[F.sum(c).alias(c) for c in counts])
               .withColumn("strike_rate", F.round(F.try_divide(F.col("runs") * 100.0, F.col("balls")), 1))
               .withColumn("boundary_pct", F.round(F.try_divide(F.col("boundaries") * 100.0, F.col("balls")), 1))
               .withColumn("dot_pct", F.round(F.try_divide(F.col("dots") * 100.0, F.col("balls")), 1)))
    bowling = (d.filter(F.col("bowler_id").isNotNull())
               .groupBy(F.col("bowler_id").alias("player_id"), "gender", "phase").agg(
                   F.max_by("bowler", "match_date").alias("player_name"),
                   F.sum("runs_conceded").alias("runs_conceded"),
                   F.sum(F.col("is_legal").cast("int")).alias("balls"),
                   F.sum(F.col("bowler_wicket").cast("int")).alias("wickets"),
                   F.sum(((F.col("runs_total") == 0) & F.col("is_legal")).cast("int")).alias("dots"))
               .withColumn("economy", F.round(F.try_divide(F.col("runs_conceded") * 6.0, F.col("balls")), 2))
               .withColumn("dot_pct", F.round(F.try_divide(F.col("dots") * 100.0, F.col("balls")), 1)))
    return batting, bowling


def run(spark: SparkSession) -> dict:
    cfg = get_settings()
    types = cfg["model"]["match_types"]
    matches = (name_seasons(spark.read.format("delta").load(cfg.table("silver", "matches")))
               .filter(F.col("match_type").isin(types)))
    deliveries = (spark.read.format("delta").load(cfg.table("silver", "deliveries"))
                  .filter(F.col("match_type").isin(types)))
    venues, seasons = venue_stats(matches, deliveries)
    batting, bowling = phase_stats(deliveries)
    outputs = {
        "team_standings": team_standings(matches, deliveries),
        "venue_stats": venues,
        "season_scoring": seasons,
        "batting_phase_stats": batting,
        "bowling_phase_stats": bowling,
    }
    counts = {}
    for name, df in outputs.items():
        path = cfg.table("gold", name)
        df.write.format("delta").mode("overwrite").option("overwriteSchema", "true").save(path)
        counts[name] = spark.read.format("delta").load(path).count()
    log.info("Marts written: %s", counts)
    return counts


if __name__ == "__main__":
    from cricklake.spark import get_spark

    run(get_spark("marts"))
