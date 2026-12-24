"""The model: how good it is on seasons it has never seen, what it looks at, and where it goes wrong."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import ui

NAMES = {"xgboost": "Boosted trees (XGBoost)", "logistic_regression": "Logistic regression"}
FEATURES = {
    "innings_no": "Innings", "legal_balls": "Balls bowled", "balls_remaining": "Balls left", "cum_runs": "Runs scored",
    "cum_wickets": "Wickets lost", "runs_last_30": "Runs in the last five overs", "wickets_last_30": "Wickets in the last five overs",
    "smoothed_run_rate": "Run rate, steadied early on", "venue_par": "Usual score at the ground", "is_female": "Women's match",
    "par_pace_gap": "Ahead of the usual score", "target": "Target", "runs_needed": "Runs needed",
    "required_rate": "Required rate", "pace_gap": "Ahead of the target's pace", "target_gap": "Target against usual score"}

ui.head("The model", "How well it does on seasons it never saw in training, and where it goes wrong.")
report = ui.read_json(ui.CFG.models / "model_card.json")
if not report:
    st.info("No model has been trained yet. Run `make pipeline` first.")
    st.stop()

best, splits = report["champion"], report["splits"]
test = report["metrics"][best]["test"]
ui.facts("scores", [
    ("Right winner called", f"{test['accuracy']:.0%}", "Counting every ball of the unseen matches, from the first over to the last"),
    ("Error in the percentages", f"{100 * test['ece']:.1f} points",
     "Calibration error: when it says 70%, how far from 70% of those sides go on to win"),
    ("AUC", f"{test['auc']:.3f}", "0.5 is guessing and 1.0 is perfect"),
    ("Better than a coin toss by", f"{test['brier_skill_score']:.0%}",
     "Brier skill score: how much smaller its squared error is than always saying 50%"),
])
st.markdown(f":gray[{NAMES.get(best, best)}, trained on {splits['train']['rows']:,} balls up to {ui.day(splits['train']['to'])}, "
            f"chosen on {splits['valid']['rows']:,} balls up to {ui.day(splits['valid']['to'])}, and tested on "
            f"{splits['test']['rows']:,} balls played after that.]")

left, right = st.columns(2)
with left, ui.card("calibration", "Can the percentages be trusted?",
                   "Each dot groups balls with a similar forecast. On the thin line, forecast and result agree."):
    bins = pd.DataFrame(test["calibration"])
    fig = go.Figure(ui.line(100 * bins.mean_predicted, 100 * bins.observed_win_rate, showlegend=False, customdata=bins.n,
                            hovertemplate="Forecast %{x:.0f}%, won %{y:.0f}%<br>%{customdata:,} balls<extra></extra>"))
    fig = ui.lay_out(fig, height=360, x_title="Forecast", y_title="Actually won")
    fig.add_shape(type="line", x0=0, y0=0, x1=100, y1=100, layer="below", line=dict(width=1, color=ui.FAINT))
    fig.update_xaxes(ticksuffix="%", range=[-3, 102])
    fig.update_yaxes(ticksuffix="%", range=[-3, 102])
    ui.show(fig)
with right, ui.card("features", "What it looks at", "Share of the model's decisions, ten most used."):
    used = pd.DataFrame(report["feature_importance"]).nlargest(10, "importance")
    ui.show(ui.bars(100 * used.importance, used.feature.map(FEATURES).fillna(used.feature), "{:.0f}%"))

with ui.card("progress", "It gets surer as the match goes on", "Right winner called, by stage of the innings."):
    stages, fig = pd.DataFrame(report["test_by_match_progress"]), go.Figure()
    for innings, part in stages.groupby("innings_no"):
        fig.add_trace(ui.line("Overs " + part.overs.str.replace("-", " to "), 100 * part.accuracy,
                              name={1: "First innings", 2: "Second innings"}[innings],
                              hovertemplate="%{x}: %{y:.0f}%<extra></extra>"))
    fig = ui.lay_out(fig, height=300)
    fig.update_yaxes(range=[50, 100], ticksuffix="%")
    ui.show(fig)

moves = report.get("odd_moves", {}).get("test")
if moves:
    with ui.card("moves", "Moves that make no sense",
                 "A four should never hurt the side that hit it, and a ball with no run early in an innings should not "
                 "swing a match. Overall scores hide such mistakes, so they are counted separately."):
        ui.show_table(pd.DataFrame([
            {"Innings": name, "Fours and sixes": 100 * moves[key]["boundaries_that_cost"],
             "Wickets": 100 * moves[key]["wickets_that_gained"], "Quiet": 100 * moves[key]["quiet_balls_that_jumped"]}
            for key, name in (("first_innings", "First"), ("chase", "Second"))]),
            {"Fours and sixes": ui.number("Fours and sixes that cost 5 points", 2, "%%"),
             "Wickets": ui.number("Wickets that gained 5 points", 2, "%%"),
             "Quiet": ui.number("Quiet balls that moved 10 points", 2, "%%")})

with ui.card("compare", "Models compared", "Chosen by log loss on the validation seasons. Lower is better for log loss, Brier and error."):
    ui.show_table(pd.DataFrame([
        {"Model": NAMES.get(name, name), "Matches": {"valid": "Validation seasons", "test": "Unseen seasons"}[split],
         **{k: m[split][k] for k in ("log_loss", "brier", "auc", "accuracy", "ece")}, "seconds": m["train_seconds"]}
        for name, m in report["metrics"].items() for split in ("valid", "test")]).assign(
            accuracy=lambda d: 100 * d.accuracy, ece=lambda d: 100 * d.ece),
        {"log_loss": ui.number("Log loss", 3), "brier": ui.number("Brier", 3), "auc": ui.number("AUC", 3),
         "accuracy": ui.number("Right winner", 1, "%%"), "ece": ui.number("Error", 1, " points"),
         "seconds": ui.number("Training time", 0, " s")})
