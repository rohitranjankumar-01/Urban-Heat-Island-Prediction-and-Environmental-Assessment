"""Main entrypoint for Urban Heat Island Prediction & Environmental Assessment."""

from __future__ import annotations

import streamlit as st

from uhi_state import get_data, get_trained_artifacts

st.set_page_config(
    page_title="Urban Heat Island Prediction & Environmental Assessment",
    page_icon=":material/thermostat:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Warm up cached dataset and models on initial app load
df = get_data()
artifacts = get_trained_artifacts()

pages = [
    st.Page(
        "app_pages/overview.py",
        title="Overview & Model Benchmark",
        icon=":material/analytics:",
        default=True,
        help="Executive summary, feature architecture, and side-by-side benchmark of all 5 regression models.",
    ),
    st.Page(
        "app_pages/inspector.py",
        title="Model Inspector & Diagnostics",
        icon=":material/troubleshoot:",
        help="Inspect tuned hyperparameters, residual diagnostics, overfitting tradeoffs, and feature importances.",
    ),
    st.Page(
        "app_pages/dashboard.py",
        title="Environmental Data Explorer (EDA)",
        icon=":material/public:",
        help="Filter the 50-city environmental dataset and track heat mortality equity & surveillance gaps.",
    ),
    st.Page(
        "app_pages/simulator.py",
        title="Live UHI Predictor & Policy Simulator",
        icon=":material/tune:",
        help="Enter custom values or load a city baseline to predict LST anomalies and simulate greening policies.",
    ),
]

current_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    st.space("small")
    with st.container(border=True):
        st.markdown("**Global Dataset Status**")
        st.badge("550 Global Records | 2015–2025 | 5 Models", icon=":material/database:", color="orange")
        st.caption(
            f"{df['city'].nunique()} global cities • {df['climate_zone'].nunique()} Köppen-Geiger zones • "
            f"Best Test R²: {artifacts['metrics_df'].iloc[0]['R² Score']:.4f}"
        )

st.title(current_page.title, icon=current_page.icon)
current_page.run()
