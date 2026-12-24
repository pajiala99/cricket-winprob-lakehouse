"""Draw one real match's win probability, ball by ball, for the README. Reads gold.win_probability; needs no Spark.

    uv pip install -e ".[charts]"
    CRICKLAKE_CONFIG=conf/real.yaml python tools/match_chart.py 1496938 --out docs/asia-cup-final

Writes <out>-light.png and <out>-dark.png. --card also draws a bigger-lettered version for share images.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pyarrow.dataset as ds
from deltalake import DeltaTable

from cricklake.config import get_settings

TITLES = {"1496938": "India's chance of winning the 2025 Asia Cup final, ball by ball"}
# (innings, legal balls bowled, label, where its text sits: overs, percent, side); the percentage comes from the data
MOMENTS = {"1496938": [(1, 102, "Kuldeep Yadav takes\nthree in one over", 16.4, 74, "right"),
                       (2, 24, "India\n20/3", 3.4, 21, "right"),
                       (2, 84, "83/4, 64 needed\noff 36 balls", 19.9, 8, "right"),
                       (2, 116, "Tilak Varma's six\nin the last over", 16.6, 88, "right")]}
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e7e7e7", "mid": "#b5b5b5", "line": "#257de0"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#303030", "mid": "#5c5c5c", "line": "#338ced"},
    "card": {"surface": "#181516", "ink": "#f3ede6", "muted": "#a39991", "grid": "#2e292b", "mid": "#5f5759", "line": "#e0353f"},
}
SECOND = 22.5   # where the chase starts on the x axis, in overs


def load(match_id: str):
    table = DeltaTable(get_settings().table("gold", "win_probability")).to_pyarrow_dataset()
    balls = table.to_table(filter=ds.field("match_id") == match_id).to_pandas()
    if balls.empty:
        raise SystemExit(f"match {match_id} is not in this lakehouse")
    balls = balls.sort_values(["innings_no", "delivery_no"])
    chasing = balls.loc[balls.innings_no == 2, "batting_team"].iloc[0]
    ours = balls.batting_team == chasing
    balls["p"] = 100 * balls.win_prob.where(ours, 1 - balls.win_prob)
    balls["p_before"] = 100 * balls.wp_before.where(ours, 1 - balls.wp_before)
    return balls


def draw(match_id: str, balls, theme: str, path: Path) -> None:
    t, card = THEMES[theme], theme == "card"
    plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    size = 17 if card else 11.5
    fig, ax = plt.subplots(figsize=(8.86, 6.4) if card else (10, 4.9), dpi=140 if card else 170, facecolor=t["surface"])
    ax.set_facecolor(t["surface"])
    for y in (0, 25, 75, 100):
        ax.axhline(y, color=t["grid"], lw=0.8, zorder=1)
    ax.axhline(50, color=t["mid"], lw=0.9, zorder=1)
    for innings, start in ((1, 0.0), (2, SECOND)):
        inn = balls[balls.innings_no == innings]
        x = [start, *(start + inn.legal_balls / 6)]
        ax.plot(x, [inn.p_before.iloc[0], *inn.p], color=t["line"], lw=3 if card else 2, solid_joinstyle="round", zorder=3)
        last = inn.iloc[-1]
        score = f"{last.cum_runs} all out" if last.cum_wickets >= 10 else f"{last.cum_runs}/{last.cum_wickets}"
        ax.text(start + 10, 106, f"{last.batting_team} bat: {score}", ha="center", va="bottom", color=t["ink"],
                fontsize=size)
    ax.axvline(SECOND - 1.25, ymax=0.965, color=t["grid"], lw=0.8)
    for innings, legal, label, x, y, side in MOMENTS.get(match_id, []):
        if card and "20/3" in label:       # no room for it at this size
            continue
        start = SECOND if innings == 2 else 0
        ball = balls[(balls.innings_no == innings) & (balls.legal_balls == legal)].iloc[-1]
        ax.plot([start + legal / 6], [ball.p], "o", ms=11 if card else 8, color=t["line"], mec=t["surface"], mew=1.5, zorder=4)
        ax.text(start + x, y, f"{label}: {ball.p:.0f}%", ha=side, va="center", color=t["ink"], fontsize=size * 0.93,
                linespacing=1.25, zorder=2, bbox={"fc": t["surface"], "ec": "none", "pad": 1.5})
    ax.set_xlim(-0.4, SECOND + 20.4)
    ax.set_ylim(-2, 104)
    overs = [0, 5, 10, 15, 20]
    ax.set_xticks([*overs, *(SECOND + o for o in overs)], [*map(str, overs), *map(str, overs)])
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(length=0, colors=t["muted"], labelsize=size * 0.93, pad=6)
    ax.set_xlabel("Overs", color=t["muted"], fontsize=size * 0.93, labelpad=6)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(TITLES.get(match_id, "Win probability after every ball"), loc="left", color=t["ink"],
                 fontsize=16 if card else 14.5, fontweight="bold", pad=46 if card else 34)
    fig.savefig(path, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("match_id")
    ap.add_argument("--out", type=Path, required=True, help="path without the -light.png / -dark.png ending")
    ap.add_argument("--card", type=Path, help="also draw the share-image version to this file")
    args = ap.parse_args()
    balls = load(args.match_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for theme in ("light", "dark"):
        draw(args.match_id, balls, theme, args.out.with_name(f"{args.out.name}-{theme}.png"))
    if args.card:
        draw(args.match_id, balls, "card", args.card)


if __name__ == "__main__":
    main()
