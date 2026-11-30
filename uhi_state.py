"""Shared cached data/model loaders and UI helpers for the UHI Streamlit app."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from uhi_model import CLIMATE_ZONE_INFO, get_equity_analysis, load_dataset, train_all_models


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_dataset()


@st.cache_resource(show_spinner="Training & tuning 5 regression models (5-fold CV)...")
def get_trained_artifacts():
    df = get_data()
    return train_all_models(df)


@st.cache_data(show_spinner=False)
def get_equity():
    return get_equity_analysis(get_data())


def format_climate_label(code: str) -> str:
    name, _ = CLIMATE_ZONE_INFO.get(code, ("Unknown", ""))
    return f"{code} — {name}"


def classify_heat_severity(lst_c: float) -> tuple[str, str]:
    """Return human-readable severity tier and native Streamlit badge color."""
    if lst_c < 2.5:
        return "Moderate UHI Intensity", "green"
    if lst_c < 3.2:
        return "Elevated UHI Intensity", "yellow"
    if lst_c < 3.8:
        return "Severe UHI Intensity", "orange"
    return "Extreme UHI Intensity", "red"
