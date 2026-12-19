"""Entry point: ``python -m streamlit run dashboard/app.py``."""

import streamlit as st

from dashboard import views

st.set_page_config("Bearing monitor", ":material/monitor_heart:", layout="wide")
page = st.navigation(
    [
        st.Page(
            views.status, title="Machine status", icon=":material/monitor_heart:", default=True
        ),
        st.Page(views.explorer, title="Signal explorer", icon=":material/graphic_eq:"),
        st.Page(views.live, title="Live monitoring", icon=":material/timeline:"),
        st.Page(views.report, title="Model report", icon=":material/assessment:"),
        st.Page(views.about, title="About", icon=":material/info:"),
    ]
)
views.choose_signal()
page.run()
