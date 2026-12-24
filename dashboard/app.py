"""Streamlit dashboard for the cricket win-probability lakehouse. This file is the frame: sidebar, theme and pages.

    streamlit run dashboard/app.py
"""

import streamlit as st
import ui

st.set_page_config(page_title="Cricket win probability", page_icon=":material/show_chart:", layout="wide")

match = st.Page("views/match.py", title="Match centre", icon=":material/show_chart:", url_path="match", default=True)
live = st.Page("views/live.py", title="Live match", icon=":material/sensors:", url_path="live")
players = st.Page("views/players.py", title="Player impact", icon=":material/person:", url_path="players")
league = st.Page("views/league.py", title="Leagues and venues", icon=":material/trophy:", url_path="leagues")
model = st.Page("views/model.py", title="The model", icon=":material/insights:", url_path="model")
data = st.Page("views/data.py", title="Data checks and runs", icon=":material/fact_check:", url_path="data")

groups = {"Matches": [match, live], "Players and leagues": [players, league], "Behind it": [model, data]}
page = st.navigation(groups, position="hidden")
ui.style()
ui.sidebar(groups, page, demo_url="https://pajiala99.github.io/#demo-cricket")
page.run()
