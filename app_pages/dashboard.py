"""Page 3: Environmental Data Explorer (EDA) & Equity Tracker."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from uhi_state import format_climate_label, get_data, get_equity

df = get_data()
equity = get_equity()

st.caption(
    "Explore environmental drivers, multi-year city trends, and heat mortality equity "
    "across 50 global cities (2015–2025)."
)

# ---------------------------------------------------------------------------
# Filter Toolbar Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    f1, f2, f3, f4 = st.columns([1.15, 1.05, 1.05, 0.95], gap="medium")
    with f1:
        all_zones = sorted(df["climate_zone"].unique().tolist())
        selected_zones = st.multiselect(
            "Köppen-Geiger climate zones",
            options=all_zones,
            default=[],
            placeholder="All 15 zones",
            format_func=format_climate_label,
        )
    with f2:
        all_countries = sorted(df["country"].unique().tolist())
        selected_countries = st.multiselect(
            "Countries",
            options=all_countries,
            default=[],
            placeholder="All countries",
        )
    with f3:
        city_pool = (
            df[df["country"].isin(selected_countries)]["city"].unique()
            if selected_countries
            else df["city"].unique()
        )
        selected_cities = st.multiselect(
            "Cities",
            options=sorted(city_pool.tolist()),
            default=[],
            placeholder="All matching cities",
        )
    with f4:
        year_range = st.slider(
            "Year range",
            min_value=int(df["year"].min()),
            max_value=int(df["year"].max()),
            value=(2015, 2025),
        )

filtered_df = df[(df["year"] >= year_range[0]) & (df["year"] <= year_range[1])]
if selected_zones:
    filtered_df = filtered_df[filtered_df["climate_zone"].isin(selected_zones)]
if selected_countries:
    filtered_df = filtered_df[filtered_df["country"].isin(selected_countries)]
if selected_cities:
    filtered_df = filtered_df[filtered_df["city"].isin(selected_cities)]

# ---------------------------------------------------------------------------
# Filtered KPI Grid & Charts
# ---------------------------------------------------------------------------
if filtered_df.empty:
    st.warning("No records match the current filter combination. Clear one or more filters to view charts.")
else:
    with st.grid(4, gap="medium"):
        st.metric("Filtered records", f"{len(filtered_df):,}", f"of {len(df):,} total", border=True, height="stretch")
        st.metric("Cities shown", f"{filtered_df['city'].nunique()}", f"{filtered_df['climate_zone'].nunique()} climate zones", border=True, height="stretch")
        st.metric("Mean LST anomaly", f"{filtered_df['lst_anomaly_c'].mean():.3f} °C", f"Max: {filtered_df['lst_anomaly_c'].max():.3f} °C", border=True, height="stretch")
        st.metric("Mean tree canopy", f"{filtered_df['tree_canopy_pct'].mean():.1f}%", f"Impervious: {filtered_df['impervious_pct'].mean():.1f}%", border=True, height="stretch")

    eda_grid = st.grid(2, gap="medium", border=True)
    with eda_grid.cell():
        fig_imp_lst = px.scatter(
            filtered_df,
            x="impervious_pct",
            y="lst_anomaly_c",
            color="climate_zone",
            hover_data=["city", "country", "year", "tree_canopy_pct", "ndvi_mean"],
            title="Impervious surface cover (%) vs. LST anomaly (°C)",
            labels={
                "impervious_pct": "Impervious surface (%)",
                "lst_anomaly_c": "LST anomaly (°C)",
                "climate_zone": "Climate zone",
            },
            opacity=0.82,
        )
        fig_imp_lst.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_imp_lst, width="stretch")

    with eda_grid.cell():
        mort_df = filtered_df.dropna(subset=["heat_mortality_per_100k"])
        if mort_df.empty:
            st.info("Selected filter contains no cities with reported heat mortality records.")
        else:
            corr_val = equity["mortality_correlations"].get("tree_canopy_pct", float("nan"))
            fig_ej = px.scatter(
                mort_df,
                x="tree_canopy_pct",
                y="heat_mortality_per_100k",
                color="climate_zone",
                size="impervious_pct",
                hover_data=["city", "country", "year", "lst_anomaly_c"],
                title=f"Environmental justice tracker: tree canopy vs. heat mortality (r = {corr_val:+.4f})",
                labels={
                    "tree_canopy_pct": "Tree canopy cover (%)",
                    "heat_mortality_per_100k": "Heat mortality (per 100k)",
                    "climate_zone": "Climate zone",
                },
                opacity=0.82,
            )
            fig_ej.update_layout(height=400, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_ej, width="stretch")

    st.warning(
        "All **33 missing values** in `heat_mortality_per_100k` across 2015–2025 occur exclusively in "
        "**Lagos (Nigeria)**, **Kinshasa (DRC)**, and **Luanda (Angola)**. "
        "Even though these equatorial megacities face severe heat stress, absent epidemiological surveillance "
        "can cause automated policy models to misallocate adaptation funding unless reporting bias is explicitly corrected.",
        title="Global South Epidemiological Surveillance Gap",
        icon=":material/warning:",
    )

    with st.expander("View filtered dataset records", icon=":material/table_view:"):
        st.dataframe(filtered_df, width="stretch", hide_index=True)
