"""Page 3: Interactive Dashboard & Live UHI Simulator."""

from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from uhi_model import CLIMATE_ZONE_INFO, MODEL_NAMES, predict_uhi
from uhi_state import (
    classify_heat_severity,
    format_climate_label,
    get_data,
    get_equity,
    get_trained_artifacts,
)

df = get_data()
artifacts = get_trained_artifacts()
equity = get_equity()

models = artifacts["models"]
preprocessor = artifacts["preprocessor"]

st.caption(
    "Explore environmental drivers and heat mortality equity across 50 cities (2015–2025), "
    "then simulate urban greening policy impacts in real time."
)

# ===========================================================================
# TOP SECTION: Environmental Data Explorer (with Filters)
# ===========================================================================
st.header("Environmental data explorer", divider="gray")

f1, f2, f3 = st.columns([1.1, 1.2, 1.0])
with f1:
    all_zones = sorted(df["climate_zone"].unique().tolist())
    selected_zones = st.multiselect(
        "Köppen-Geiger climate zones",
        options=all_zones,
        default=[],
        placeholder="All 15 climate zones",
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
    city_pool = (
        df[df["country"].isin(selected_countries)]["city"].unique()
        if selected_countries
        else df["city"].unique()
    )
    selected_cities = st.multiselect(
        "Cities (optional filter)",
        options=sorted(city_pool.tolist()),
        default=[],
        placeholder="All matching cities",
    )
with f3:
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

st.caption(
    f"Showing **{len(filtered_df):,}** records across **{filtered_df['city'].nunique()}** cities "
    f"and **{filtered_df['climate_zone'].nunique()}** climate zones."
)

if filtered_df.empty:
    st.warning("No records match the current filter combination. Clear one or more filters to view charts.")
else:
    v1, v2 = st.columns(2, gap="large")
    with v1:
        with st.container(border=True):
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

    with v2:
        with st.container(border=True):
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

# ===========================================================================
# BOTTOM SECTION: Live UHI Simulator ("What-If" Policy Tool)
# ===========================================================================
st.header("Live UHI simulator ('What-If' policy tool)", divider="gray")

sim_top1, sim_top2 = st.columns([1.2, 1.0])
with sim_top1:
    sim_model_name = st.selectbox(
        "Prediction model",
        options=MODEL_NAMES,
        index=0,
        filter_mode=None,
        key="sim_model_select",
    )
with sim_top2:
    preset_city = st.selectbox(
        "Initialize sliders from city baseline (2025)",
        options=["Custom Scenario"] + sorted(df["city"].unique().tolist()),
        index=0,
        key="sim_preset_city",
    )

preset_row = None
if preset_city != "Custom Scenario":
    preset_row = df[df["city"] == preset_city].sort_values("year").iloc[-1]

default_ndvi = float(preset_row["ndvi_mean"]) if preset_row is not None else float(df["ndvi_mean"].mean())
default_imp = int(round(preset_row["impervious_pct"])) if preset_row is not None else int(round(df["impervious_pct"].mean()))
default_tree = int(round(preset_row["tree_canopy_pct"])) if preset_row is not None else int(round(df["tree_canopy_pct"].mean()))
default_pop = int(round(preset_row["pop_density_km2"])) if preset_row is not None else int(round(df["pop_density_km2"].mean()))
default_cz_idx = (
    all_zones.index(preset_row["climate_zone"])
    if preset_row is not None and preset_row["climate_zone"] in all_zones
    else all_zones.index("Cfa")
)

sim_left, sim_right = st.columns([1.0, 1.2], gap="large")

with sim_left:
    with st.container(border=True):
        st.subheader("Scenario inputs")
        ndvi_val = st.slider(
            "Mean vegetation index (`ndvi_mean`)",
            min_value=0.02,
            max_value=0.40,
            value=round(default_ndvi, 3),
            step=0.005,
            format="%.3f",
        )
        imp_val = st.slider(
            "Impervious concrete/asphalt (`impervious_pct`, %)",
            min_value=20,
            max_value=95,
            value=default_imp,
            step=1,
        )
        tree_val = st.slider(
            "Tree canopy cover (`tree_canopy_pct`, %)",
            min_value=1,
            max_value=50,
            value=default_tree,
            step=1,
        )
        pop_val = st.slider(
            "Population density (`pop_density_km2`, people/km²)",
            min_value=500,
            max_value=75000,
            value=default_pop,
            step=250,
        )
        cz_val = st.selectbox(
            "Köppen-Geiger climate zone (`climate_zone`)",
            options=all_zones,
            index=default_cz_idx,
            format_func=format_climate_label,
            filter_mode=None,
        )
        cz_name, cz_desc = CLIMATE_ZONE_INFO.get(cz_val, ("Unknown", ""))
        st.caption(f"**{cz_name}**: {cz_desc}")

active_model = models[sim_model_name]
pred_lst, cooling_ratio = predict_uhi(
    active_model, preprocessor, ndvi_val, imp_val, tree_val, pop_val, cz_val
)
severity_label, badge_color = classify_heat_severity(pred_lst)

with sim_right:
    with st.container(border=True):
        st.subheader("Live policy impact output")
        p1, p2 = st.columns(2)
        p1.metric(
            "Predicted LST anomaly",
            f"{pred_lst:.3f} °C",
            delta=f"{pred_lst - float(df['lst_anomaly_c'].mean()):+.3f} °C vs global mean",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        p2.metric(
            "Cooling deficit ratio",
            f"{cooling_ratio:.2f}",
            delta=f"{cooling_ratio - float(df['cooling_deficit_ratio'].mean()):+.2f} vs global mean",
            delta_color="inverse",
            border=True,
            height="stretch",
        )
        st.badge(severity_label, icon=":material/thermostat:", color=badge_color)

        if preset_row is not None:
            obs_lst = float(preset_row["lst_anomaly_c"])
            st.caption(
                f"Observed {preset_row['city']} ({int(preset_row['year'])}): **{obs_lst:.3f} °C** • "
                f"Model residual: **{pred_lst - obs_lst:+.3f} °C**"
            )

        st.divider()
        st.markdown("**Greening simulation ('What-If' tree canopy policy)**")
        canopy_boost = st.slider(
            "Tree canopy policy target (+% points)",
            min_value=5,
            max_value=25,
            value=10,
            step=1,
            help="Defaults to +10% tree canopy expansion to benchmark urban cooling impact.",
        )
        sim_tree = min(tree_val + canopy_boost, 60)
        sim_ndvi = min(ndvi_val + 0.004 * canopy_boost, 0.50)
        green_lst, green_ratio = predict_uhi(
            active_model, preprocessor, sim_ndvi, imp_val, sim_tree, pop_val, cz_val
        )
        temp_drop = pred_lst - green_lst

        g1, g2, g3 = st.columns(3)
        g1.metric("Baseline LST", f"{pred_lst:.3f} °C", border=True, height="stretch")
        g2.metric(
            f"+{canopy_boost}% canopy LST",
            f"{green_lst:.3f} °C",
            delta=f"{-temp_drop:+.3f} °C",
            delta_color="normal" if temp_drop >= 0 else "inverse",
            border=True,
            height="stretch",
        )
        g3.metric(
            "New deficit ratio",
            f"{green_ratio:.2f}",
            delta=f"{green_ratio - cooling_ratio:+.2f}",
            delta_color="inverse",
            border=True,
            height="stretch",
        )

        # Canopy response curve
        canopy_grid = np.arange(2, 48, 2)
        curve_lst = [
            predict_uhi(active_model, preprocessor, ndvi_val, imp_val, float(c), pop_val, cz_val)[0]
            for c in canopy_grid
        ]
        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Scatter(
                x=canopy_grid,
                y=curve_lst,
                mode="lines+markers",
                name="Predicted LST",
                line=dict(color="#2A9D8F", width=3),
            )
        )
        fig_curve.add_vline(
            x=tree_val, line_dash="dash", line_color="#64748B", annotation_text="Current"
        )
        fig_curve.add_vline(
            x=sim_tree, line_dash="dot", line_color="#D95D39", annotation_text=f"+{canopy_boost}%"
        )
        fig_curve.update_layout(
            title="Predicted LST anomaly across tree canopy levels",
            xaxis_title="Tree canopy cover (%)",
            yaxis_title="Predicted LST anomaly (°C)",
            height=265,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_curve, width="stretch")
