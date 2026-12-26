# Cricket Win-Probability Lakehouse

**Who is winning this T20 match after every ball, and which player changed that?** A Spark and Delta Lake pipeline
that answers both from two million real deliveries.

[![ci](https://github.com/pajiala99/cricket-winprob-lakehouse/actions/workflows/ci.yml/badge.svg)](https://github.com/pajiala99/cricket-winprob-lakehouse/actions/workflows/ci.yml)

**[Try it in your browser](https://pajiala99.github.io/#demo-cricket):** set the overs left, the wickets in hand and the
runs needed, and see what the model makes of the chase.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/asia-cup-final-dark.png">
  <img alt="Line chart of India's chance of winning the 2025 Asia Cup final after every ball. Pakistan make 146 all out after Kuldeep Yadav takes three wickets in one over. India slip to 20/3 and a 30% chance, are down to 20% with 64 needed off 36 balls, and reach 97% with Tilak Varma's six in the last over." src="docs/asia-cup-final-light.png">
</picture>

The model had never seen this match, or any other from 2025 onwards.

`PySpark 4.2` · `Delta Lake 4.4` · `Structured Streaming` · `XGBoost` · `Airflow 3` · `Streamlit` · `pytest` · `GitHub Actions`

## What it does

- **Cleans up the data.** 8,852 men's and women's matches arrive as nested JSON and leave as 2,026,949 rows, one per
  ball. New files and corrected ones are merged in without duplicates, and 19 checks run before the numbers are trusted.
- **Estimates the chance of winning** after every ball, with a model trained on matches up to 2023.
- **Credits the players.** In the final above, Shivam Dube's six in the 16th over took India from 46% to 69%. That is 23
  points to him and 23 against the bowler. Added up over a season, this is called Win Probability Added.
- **Scores live matches.** Spark picks up one event per ball, keeps each match's running score, and uses the same feature
  code and the same model as the main pipeline.
- **Shows it all** in a dashboard: matches, players, leagues, the model's report card and every data check.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/dashboard-dark.png">
  <img alt="The dashboard's Match centre page: Royal Challengers Bengaluru's chance of winning, ball by ball, in their two-run win over Chennai Super Kings on 3 May 2025, with the three biggest moves numbered on the line." src="docs/dashboard-light.png">
</picture>

## How good is the model?

It was trained on matches up to 2023, and every choice about it was made on 2024. These are its results on 347,072 balls
from 2025 and 2026.

| On matches it had never seen | The model (XGBoost) | Logistic regression |
|---|---|---|
| Right winner called | **75.5%** | 74.9% |
| Error in the percentages (calibration) | **0.7 points** | 0.9 points |
| AUC | **0.848** | 0.842 |
| Brier skill score | **36.5%** | 35.2% |
| Log loss | **0.470** | 0.479 |

So when it says 70%, about 70% of those sides go on to win. It calls the right winner 61% of the time in the first five
overs of a match, and 91% in the last five overs of a chase.

## How it works

```mermaid
flowchart TB
  subgraph clean ["Clean the data"]
    direction LR
    SRC["Match files<br/>real or<br/>simulated"] --> B[("<b>Bronze</b><br/>as they<br/>arrived")] -->|MERGE| S[("<b>Silver</b><br/>one row<br/>per ball")] --> DQ{{"Data checks:<br/>an error<br/>stops the run"}}
  end
  subgraph learn ["Learn, then score every ball"]
    direction LR
    F[("<b>Gold</b><br/>state of play<br/>after each ball")] --> T["XGBoost<br/>on Spark"] --> W[("<b>Gold</b><br/>chance of winning,<br/>player impact")]
  end
  subgraph live ["Follow a live match"]
    direction LR
    E["Live feed<br/>one event<br/>per ball"] --> L["Live scorer<br/>same features,<br/>same model"] --> LW[("<b>Gold</b><br/>live chance<br/>of winning")]
  end
  clean --> learn
  learn -->|"the model"| live
  learn --> D["<b>Dashboard</b>"]
  live --> D
  style clean fill:transparent,stroke:#8b949e
  style learn fill:transparent,stroke:#8b949e
  style live fill:transparent,stroke:#8b949e
```

| Step | What happens |
|---|---|
| **Pack** | Match files are bundled about 400 at a time, because thousands of tiny files are slow to read. A manifest skips files already loaded, and broken ones are set aside. |
| **Bronze** | Structured Streaming adds the raw matches exactly once. The same job does the first big load and each day's new files. |
| **Silver** | Each match becomes one row per ball. Each ground gets one name, whatever its sponsor that year, and a corrected match replaces its old balls in one atomic `MERGE`. |
| **Gold** | Running scores, the last 30 balls, the ground's usual score (from earlier matches only), then the chance of winning, player impact, points tables and scoring trends. |
| **Checks** | 19 rules, from "runs off the bat plus extras equals the total" to "the last ball gives the official margin". Every result is stored. |

The whole build takes about two and a half minutes on a laptop, for real or simulated data.

## Does "impact" find the better players?

For real players nobody knows the right answer. So the project can also play its own league: 6,900 simulated matches in the
same file format, where every player has a hidden skill. This is how well each measure ranks players by that skill, where 1
would be perfect and 0 is no better than chance.

| Ranking | By impact per ball | By the usual figures |
|---|---|---|
| Batters | **0.37** | 0.27 by strike rate |
| Bowlers | 0.46 | 0.14 by economy, **0.69** by wickets per ball |
| Batters under pressure | 0.45 | |
| Bowlers under pressure | 0.51 | |

Impact beats strike rate and economy because it knows the situation: a strike rate depends on when a batter comes in, and an
economy rate on which overs a bowler is given. Wickets per ball still ranks bowlers best, so impact adds to the usual
figures and doesn't replace them.

## Mistakes it made, and what fixed them

The overall scores looked fine each time. Following single matches ball by ball, and comparing with the record books, is
what gave these away.

**A four that hurt.** Rajasthan were chasing 189 against Delhi on 16 April 2025. A four cut their chance from 63% to 13%, and
the next ball, with no run, put them back on 67%. Spark's own boosted trees give the first tree full weight and shrink only
the later ones, so that one tree's cut-off points became cliffs. XGBoost shrinks every tree. It is also told which way each
number may push: more runs never hurt, more wickets lost never help. Those two balls now read 58% to 66%, then 61%.

| On the same unseen matches, when it was fixed | Before (Spark MLlib) | After (XGBoost) |
|---|---|---|
| Fours and sixes in a chase that cost the batting side 5 points or more | 586 of 20,578 | **0** |
| Balls with no run that moved a chase 10 points or more, five overs or more from the end | 4.7%, by up to 59 points | **0.1%**, by up to 13 |
| Chases exactly on the required rate, which won 63.7% of the time: average forecast | 62.1% | **64.0%** |
| Error in the percentages (calibration) | 1.3 points | **0.6 points** |
| AUC | 0.843 | **0.848** |
| Training time | 73 s | **11 s** |

**Hurt, but counted as out.** Every check passed, and still the figures were not the official ones. So all 8,852 scorecards
were recounted separately, and 18 seasons of IPL points tables were set against the published ones, such as
[2016's](https://en.wikipedia.org/wiki/2016_Indian_Premier_League). Batters who retired hurt had been counted as
out: in that same Rajasthan chase, the model took Sanju Samson's injury for a second wicket. No-balls were missing from the
balls a batter faced, byes were held against the bowler, and the IPL of 2010, filed under 2009/10, shared a table with the
one of 2009. One of the 19 checks now compares the score at the last ball with the official margin.

| | Before | Now |
|---|---|---|
| Virat Kohli, IPL 2016 (official: 973 runs off 640 balls) | 973 off 637 | **973 off 640** |
| Jasprit Bumrah's economy, IPL 2024 (official: 6.48) | 6.58 | **6.48** |
| Net run rates that agree with the published IPL tables | 102 of 140 | **155 of 156**, and the last has the other sign |
| Matches whose last ball gives the official result and margin | 8,248 of 8,374 | **8,383 of 8,390** |

The other seven contradict themselves in the source files.

**A blank that looked like a number.** "How far ahead of the required rate" means nothing in a first innings, so those balls
were given 0. That is also the value for a chase exactly on the rate. The model mixed the two up, and a chase dipped right
where it was on course. Such numbers are now left blank, which XGBoost can read.

**Every ball deleted.** A corrected match should replace its old balls. In the first test it left none. The batch was cached,
but Spark drops a cache when the table behind it changes. It read the batch again, found nothing new, and deleted the rest.
The batch is now frozen first, and the match row is written last, so a crash half-way can be repeated safely.

**Same data, different model.** Training samples rows partition by partition, so the same balls in another file order gave
another model. They are now put in a fixed order first, and a test trains on shuffled data and expects identical trees.

**One ground, five names.** Sponsors change and suburbs come and go, so the records split the Wanderers, Chepauk, Mohali
and 54 other grounds over several names. "National Stadium" was the opposite: Karachi and Bermuda in one. Both spoil the
usual score that the model leans on. A short list of names, [`conf/names.yaml`](conf/names.yaml), now settles it.

**What else real matches broke.** The checks blocked eight chases that had "overshot" their target: rain had ended them,
and Cricsheet records the score that was needed at that moment. They flagged 1,459 duplicate player records, because 66
internationals have no series name. And about 3,000 matches sat in subfolders that a simpler loader would have skipped
without a word.

## Run it

You need Python 3.11, Java 17 and [uv](https://github.com/astral-sh/uv).

```bash
make setup
make pipeline      # simulate a league, then build everything
make dashboard     # http://localhost:8501
```

With real matches, fetched from a public mirror of Cricsheet (slow the first time, because the mirror limits downloads):

```bash
make real-download
make real-pipeline
make real-dashboard
```

To watch a match being scored, open the dashboard's **Live match** page and start these in two terminals:

```bash
make real-live-score   # Spark scores the new balls every 4 seconds or so
make real-live-feed    # replays the 2025 Asia Cup final, two balls a second
```

A replay uses each ground's usual score as it stands today, so its percentages differ a little from the stored ones. Without
`real-`, the same two commands play a new simulated match.

| Also | |
|---|---|
| `make incremental` | Loads the next day's files: 109 new matches and 96 corrected ones in 84 seconds, with no ball lost or doubled |
| `make airflow-setup airflow-test` | Runs the daily Airflow job once, start to finish |
| `make test lint` | 33 tests and the linter |

## Details

<details>
<summary><b>Model card</b></summary>

| The model | In short |
|---|---|
| **Predicts** | The chance that the batting side wins, after every ball of a 20-over match, men's or women's |
| **Model** | XGBoost on Spark: 200 trees of depth 4, learning rate 0.1. 13 of the 16 inputs can only push the forecast one way. Chosen over logistic regression on log loss |
| **Trained on** | 1,335,996 balls, February 2005 to December 2023 |
| **Chosen on** | 282,753 balls from 2024 |
| **Tested on** | 347,072 balls, January 2025 to April 2026 |
| **Left out** | Balls after the result was settled, and 297 matches decided by the rain rule or awarded, because the target on record was not known while they were played |
| **Inputs, always** | Innings, score, wickets, balls bowled and left, runs and wickets in the last 30 balls, a run rate steadied for the first overs, the ground's usual score, women's match or not |
| **First innings only** | Runs ahead of the ground's usual pace |
| **Chase only** | Target, runs needed, required rate, runs ahead of the target's pace, target against the ground's usual score |

On the simulated league the two models are level: the trees won on the season used for choosing, and logistic regression was
slightly better on the unseen ones (log loss 0.547 against 0.550).

The browser demo has inputs that sliders can't set, such as the score so far. `python -m cricklake.ml.export_grid` fills them
with the median of real chases at the same over with the same wickets down, and marks states that fewer than 25 real chases
came near.

</details>

<details>
<summary><b>Tests</b></summary>

| File | What it guards |
|---|---|
| `test_train.py` | Shuffled data gives identical trees; every input only pushes its own way; training saves a model that can score |
| `test_features_parity.py` | Live scoring and the main pipeline compute the same inputs for every ball of a match |
| `test_silver.py` | Every ball is kept, runs, balls and wickets are counted as a scorer would, a ground has one name, and a corrected match replaces its balls in one step |
| `test_marts.py` | Points tables, season names and players' figures follow the official way of counting |
| `test_quality.py` | An error stops the run, a warning doesn't, and live state survives being saved and read back |
| `test_pack.py` | Files are loaded once, broken ones are set aside, corrected ones come through again |
| `test_dashboard.py` | Every page opens on a small lakehouse, on a tied match, and on an empty one |
| `test_simulator.py`, `test_config.py` | Skill changes results, matches add up, the same seed gives the same league; settings load |

</details>

<details>
<summary><b>Files</b></summary>

```
conf/                     settings: pipeline.yaml, real.yaml for real matches, names.yaml for one name per ground
src/cricklake/
  ingest/                 simulator, download, packing
  pipelines/              bronze, silver, features, marts, impact
  ml/                     train, validate_wpa (impact against hidden skill), export_grid (the browser demo)
  streaming/              live_feed, state (running score per match), live_scoring
  quality/checks.py       the data checks
  orchestrate.py          runs the steps in order, with retries and a report
orchestration/airflow/    a daily load and a weekly retrain
dashboard/                Streamlit; reads the Delta tables without Spark
tools/match_chart.py      draws the chart at the top
tests/
```

</details>

## Limits

- It knows the state of the match, not the teams: no line-ups, form or toss.
- Trees predict in steps, so in a close finish a single six can still move it by 20 points or more.
- Impact has only been checked on the simulated league, which is plausible T20 cricket but not tuned to a real one.
- Matches decided by the rain rule are scored with the target recorded afterwards, so trust their percentages less.
- Cricsheet [leaves out](https://cricsheet.org/withheld-matches) the matches of Afghanistan's men, so World Cup tables miss
  those games.
- Spark runs on one machine here. The live feed is a folder of files, where a real one would use Kafka. Airflow has only been
  run one job at a time, not as a long-running service.

Match data: [Cricsheet](https://cricsheet.org). Check its licence before passing the data on.

**Hardik Pajiala** · [Portfolio](https://pajiala99.github.io) · [LinkedIn](https://linkedin.com/in/hardik-pajiala) · [GitHub](https://github.com/pajiala99)
