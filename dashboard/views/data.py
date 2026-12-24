"""Data checks and runs: what was checked, what was set aside, and how long each step took."""

import json

import pandas as pd
import streamlit as st
import ui

ui.head("Data checks and runs", "What was checked before the numbers were trusted, and how long each step took.")
checks = ui.table("quality", "dq_results")
latest = checks if checks.empty else \
    checks[checks.run_id.isin(checks.sort_values("checked_at").groupby("suite").run_id.last())]
aside = ui.table("silver", "quarantine")
runs = [json.loads(p.read_text()) for p in sorted(ui.CFG.runs.glob("*.json"), reverse=True)]

passed = f"{int(latest.passed.sum())} of {len(latest)}" if len(latest) else "None yet"
took = runs[0].get("total_seconds") if runs else None
ui.facts("runs", [
    ("Checks passed", passed, "From the latest run of each group of checks"),
    ("Records set aside", f"{len(aside):,}", "Kept out of the tables, with the reason, instead of being dropped silently"),
    ("Latest run", f"{took / 60:.1f} minutes" if took and took >= 90 else f"{took:.0f} seconds" if took else "None yet",
     f"{runs[0]['mode'].capitalize()} run" if runs else None),
])

if len(latest):
    words = [ui.STATUS["pass" if ok else "fail" if severity == "error" else "warn"][0]
             for ok, severity in zip(latest.passed, latest.severity, strict=True)]
    with ui.card("checks", "Checks", "An error stops the pipeline. A warning is recorded and the run carries on."):
        ui.show_table(ui.tint_status(pd.DataFrame({
            "Result": words, "Check": latest.check_name.str.replace("_", " ").str.capitalize(), "Table": latest.table_name,
            "If it fails": latest.severity.map({"error": "Stops the run", "warn": "Warns"}),
            "Rows failing": latest.failing_rows, "Rows checked": latest.total_rows,
            "Allowed": [f"{100 * t:g}%" if t else "None" for t in latest.tolerance]})),
            {"Rows failing": st.column_config.NumberColumn(format="localized"),
             "Rows checked": st.column_config.NumberColumn(format="localized"),
             "Allowed": st.column_config.TextColumn(help="The share of rows that may fail before the check does")})
if len(aside):
    with ui.card("aside", "Records set aside"):
        ui.show_table(aside.groupby("reason").size().rename("Records").reset_index(),
                      {"reason": st.column_config.TextColumn("Reason", width="large")})

if runs:
    steps = pd.DataFrame([t for t in runs[0]["tasks"] if t.get("seconds") is not None])
    if len(steps):
        with ui.card("steps", "Where the time goes", f"Seconds per step in the latest run, {runs[0]['run_id']}."):
            ui.show(ui.bars(steps.seconds, steps.name, "{:.1f}"))
    with ui.card("history", "All runs"):
        ui.show_table(pd.DataFrame([
            {"Run": r["run_id"], "Kind": r["mode"].capitalize(), "Result": r["status"].capitalize(),
             "Seconds": r.get("total_seconds"), "Steps": len(r["tasks"])} for r in runs]))
