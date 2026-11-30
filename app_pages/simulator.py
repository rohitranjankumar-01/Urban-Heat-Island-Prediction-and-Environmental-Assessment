"""Page 4: Live UHI Predictor & 'What-If' Policy Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from uhi_model import CLIMATE_ZONE_INFO, MODEL_NAMES, predict_uhi
from uhi_state import (
    classify_heat_severity,
    format_climate_label,
    get_data,
    get_trained_artifacts,
)

df = get_data()
artifacts = get_trained_artifacts()

models = artifacts["models"]
preprocessor = artifacts["preprocessor"]
all_zones = sorted(df["climate_zone"].unique().tolist())
all_cities = sorted(df["city"].unique().tolist())

st.caption(
    "Enter exact custom environmental values or load a city baseline to predict Land Surface Temperature "
    "anomalies (°C) and simulate urban greening & de-paving policies."
)

# ---------------------------------------------------------------------------
# Session state initialization for synchronized custom inputs & city presets
# ---------------------------------------------------------------------------
if "sim_ndvi" not in st.session_state:
    st.session_state["sim_ndvi"] = round(float(df["ndvi_mean"].mean()), 3)
if "sim_imp" not in st.session_state:
    st.session_state["sim_imp"] = round(float(df["impervious_pct"].mean()), 1)
if "sim_tree" not in st.session_state:
    st.session_state["sim_tree"] = round(float(df["tree_canopy_pct"].mean()), 1)
if "sim_pop" not in st.session_state:
    st.session_state["sim_pop"] = int(round(df["pop_density_km2"].mean()))
if "sim_cz" not in st.session_state:
    st.session_state["sim_cz"] = "Cfa" if "Cfa" in all_zones else all_zones[0]
if "sim_preset_obs" not in st.session_state:
    st.session_state["sim_preset_obs"] = None


def _apply_city_preset() -> None:
    choice = st.session_state.get("sim_preset_selector", "Custom (Manual Entry)")
    if choice == "Custom (Manual Entry)":
        st.session_state["sim_preset_obs"] = None
        return
    row = df[df["city"] == choice].sort_values("year").iloc[-1]
    st.session_state["sim_ndvi"] = round(float(row["ndvi_mean"]), 4)
    st.session_state["sim_imp"] = round(float(row["impervious_pct"]), 1)
    st.session_state["sim_tree"] = round(float(row["tree_canopy_pct"]), 1)
    st.session_state["sim_pop"] = int(round(row["pop_density_km2"]))
    st.session_state["sim_cz"] = str(row["climate_zone"])
    st.session_state["sim_preset_obs"] = {
        "city": str(row["city"]),
        "country": str(row["country"]),
        "year": int(row["year"]),
        "lst_anomaly_c": float(row["lst_anomaly_c"]),
    }


def _reset_to_global_mean() -> None:
    st.session_state["sim_preset_selector"] = "Custom (Manual Entry)"
    st.session_state["sim_preset_obs"] = None
    st.session_state["sim_ndvi"] = round(float(df["ndvi_mean"].mean()), 3)
    st.session_state["sim_imp"] = round(float(df["impervious_pct"].mean()), 1)
    st.session_state["sim_tree"] = round(float(df["tree_canopy_pct"].mean()), 1)
    st.session_state["sim_pop"] = int(round(df["pop_density_km2"].mean()))
    st.session_state["sim_cz"] = "Cfa" if "Cfa" in all_zones else all_zones[0]


# ---------------------------------------------------------------------------
# Top Controls Toolbar Card
# ---------------------------------------------------------------------------
with st.container(border=True):
    c_top1, c_top2, c_top3 = st.columns([1.3, 1.2, 0.5], gap="medium", vertical_alignment="bottom")
    with c_top1:
        sim_model_name = st.selectbox(
            "Prediction model",
            options=MODEL_NAMES,
            index=0,
            filter_mode=None,
            key="sim_model_select",
        )
    with c_top2:
        st.selectbox(
            "Load city baseline (2025) or enter custom values",
            options=["Custom (Manual Entry)"] + all_cities,
            index=0,
            key="sim_preset_selector",
            on_change=_apply_city_preset,
            help="Select a city to pre-fill its latest values, then customize any field freely.",
        )
    with c_top3:
        st.button(
            "Reset mean",
            icon=":material/restart_alt:",
            on_click=_reset_to_global_mean,
            width="stretch",
        )

# ---------------------------------------------------------------------------
# Main Two-Column Workspace Grid
# ---------------------------------------------------------------------------
sim_left, sim_right = st.columns([1.0, 1.3], gap="medium")

with sim_left:
    with st.container(border=True, height="stretch"):
        st.subheader("Custom scenario inputs", icon=":material/edit_note:")
        input_mode = st.segmented_control(
            "Input mode",
            options=["Exact Numeric Input", "Interactive Sliders"],
            default="Exact Numeric Input",
            help="Type exact custom numbers or drag sliders for rapid exploration.",
        )
        if input_mode is None:
            input_mode = "Exact Numeric Input"

        if input_mode == "Exact Numeric Input":
            with st.grid(2, gap="small"):
                ndvi_val = st.number_input(
                    "Vegetation (`ndvi_mean`)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state["sim_ndvi"]),
                    step=0.005,
                    format="%.4f",
                )
                imp_val = st.number_input(
                    "Impervious (`impervious_pct`, %)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(st.session_state["sim_imp"]),
                    step=0.5,
                    format="%.1f",
                )
                tree_val = st.number_input(
                    "Tree canopy (`tree_canopy_pct`, %)",
                    min_value=1.0,
                    max_value=100.0,
                    value=max(float(st.session_state["sim_tree"]), 1.0),
                    step=0.5,
                    format="%.1f",
                )
                pop_val = st.number_input(
                    "Pop. density (`/km²`)",
                    min_value=0,
                    max_value=200000,
                    value=int(st.session_state["sim_pop"]),
                    step=100,
                )
        else:
            ndvi_val = st.slider(
                "Mean vegetation index (`ndvi_mean`)",
                min_value=0.00,
                max_value=0.60,
                value=min(max(float(st.session_state["sim_ndvi"]), 0.0), 0.60),
                step=0.005,
                format="%.3f",
            )
            imp_val = st.slider(
                "Impervious concrete/asphalt (`impervious_pct`, %)",
                min_value=0.0,
                max_value=100.0,
                value=min(max(float(st.session_state["sim_imp"]), 0.0), 100.0),
                step=1.0,
            )
            tree_val = st.slider(
                "Tree canopy cover (`tree_canopy_pct`, %)",
                min_value=1.0,
                max_value=80.0,
                value=min(max(float(st.session_state["sim_tree"]), 1.0), 80.0),
                step=1.0,
            )
            pop_val = st.slider(
                "Population density (`pop_density_km2`, people/km²)",
                min_value=100,
                max_value=80000,
                value=min(max(int(st.session_state["sim_pop"]), 100), 80000),
                step=250,
            )

        st.session_state["sim_ndvi"] = float(ndvi_val)
        st.session_state["sim_imp"] = float(imp_val)
        st.session_state["sim_tree"] = float(tree_val)
        st.session_state["sim_pop"] = int(pop_val)

        cz_idx = all_zones.index(st.session_state["sim_cz"]) if st.session_state["sim_cz"] in all_zones else 0
        cz_val = st.selectbox(
            "Köppen-Geiger climate zone (`climate_zone`)",
            options=all_zones,
            index=cz_idx,
            format_func=format_climate_label,
            filter_mode=None,
        )
        st.session_state["sim_cz"] = cz_val
        cz_name, cz_desc = CLIMATE_ZONE_INFO.get(cz_val, ("Unknown", ""))
        st.caption(f"**{cz_name}**: {cz_desc}")

active_model = models[sim_model_name]
pred_lst, cooling_ratio = predict_uhi(
    active_model, preprocessor, ndvi_val, imp_val, tree_val, pop_val, cz_val
)
severity_label, badge_color = classify_heat_severity(pred_lst)

with sim_right:
    with st.container(border=True, height="stretch"):
        st.subheader("Live prediction & policy simulator", icon=":material/eco:")

        with st.grid(2, gap="medium"):
            st.metric(
                "Predicted LST anomaly",
                f"{pred_lst:.3f} °C",
                delta=f"{pred_lst - float(df['lst_anomaly_c'].mean()):+.3f} °C vs global mean",
                delta_color="inverse",
                border=True,
                height="stretch",
            )
            st.metric(
                "Cooling deficit ratio",
                f"{cooling_ratio:.2f}",
                delta=f"{cooling_ratio - float(df['cooling_deficit_ratio'].mean()):+.2f} vs global mean",
                delta_color="inverse",
                border=True,
                height="stretch",
            )

        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(severity_label, icon=":material/thermostat:", color=badge_color)
            obs_info = st.session_state.get("sim_preset_obs")
            if obs_info is not None:
                obs_lst = obs_info["lst_anomaly_c"]
                st.caption(
                    f"Observed {obs_info['city']} ({obs_info['year']}): **{obs_lst:.3f} °C** "
                    f"(Diff: **{pred_lst - obs_lst:+.3f} °C**)"
                )

        st.markdown("**'What-If' greening & cool-pavement intervention**")
        pol1, pol2 = st.columns(2, gap="medium")
        with pol1:
            canopy_boost = st.slider(
                "Increase tree canopy (+% points)",
                min_value=0,
                max_value=30,
                value=10,
                step=1,
                help="Defaults to +10% tree canopy expansion to benchmark urban cooling impact.",
            )
        with pol2:
            imp_reduction = st.slider(
                "Reduce impervious concrete (-% points)",
                min_value=0,
                max_value=30,
                value=0,
                step=1,
                help="Simulate replacing concrete/asphalt with permeable or vegetated surfaces.",
            )

        sim_tree = min(float(tree_val) + canopy_boost, 100.0)
        sim_imp = max(float(imp_val) - imp_reduction, 0.0)
        sim_ndvi = min(float(ndvi_val) + 0.004 * canopy_boost, 1.0)
        green_lst, green_ratio = predict_uhi(
            active_model, preprocessor, sim_ndvi, sim_imp, sim_tree, pop_val, cz_val
        )
        temp_drop = pred_lst - green_lst

        with st.grid(3, gap="medium"):
            st.metric("Baseline LST", f"{pred_lst:.3f} °C", border=True, height="stretch")
            st.metric(
                f"Post-policy (+{canopy_boost}%)",
                f"{green_lst:.3f} °C",
                delta=f"{-temp_drop:+.3f} °C",
                delta_color="normal" if temp_drop >= 0 else "inverse",
                border=True,
                height="stretch",
            )
            st.metric(
                "New deficit ratio",
                f"{green_ratio:.2f}",
                delta=f"{green_ratio - cooling_ratio:+.2f}",
                delta_color="inverse",
                border=True,
                height="stretch",
            )

        canopy_grid = np.arange(2, 48, 2)
        curve_lst = [
            predict_uhi(active_model, preprocessor, ndvi_val, sim_imp, float(c), pop_val, cz_val)[0]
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
            x=min(float(tree_val), 48.0),
            line_dash="dash",
            line_color="#64748B",
            annotation_text="Current",
        )
        fig_curve.add_vline(
            x=min(sim_tree, 48.0),
            line_dash="dot",
            line_color="#D95D39",
            annotation_text=f"+{canopy_boost}%",
        )
        fig_curve.update_layout(
            title="Predicted LST anomaly across tree canopy levels",
            xaxis_title="Tree canopy cover (%)",
            yaxis_title="Predicted LST anomaly (°C)",
            height=265,
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_curve, width="stretch")

# ---------------------------------------------------------------------------
# Cross-Model Prediction Comparison on Current Custom Input
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("All 5 models on your current custom scenario", icon=":material/compare_arrows:")
    cross_records = []
    for m_name, m_obj in models.items():
        m_pred, _ = predict_uhi(m_obj, preprocessor, ndvi_val, imp_val, tree_val, pop_val, cz_val)
        cross_records.append(
            {
                "Model": m_name,
                "Predicted LST (°C)": round(m_pred, 4),
                "Active": "Selected" if m_name == sim_model_name else "Other",
            }
        )
    cross_df = pd.DataFrame(cross_records)
    fig_cross = px.bar(
        cross_df,
        x="Predicted LST (°C)",
        y="Model",
        orientation="h",
        color="Active",
        color_discrete_map={"Selected": "#D95D39", "Other": "#64748B"},
        text="Predicted LST (°C)",
    )
    fig_cross.update_traces(texttemplate="%{text:.3f} °C", textposition="outside")
    fig_cross.update_layout(
        height=250,
        showlegend=False,
        margin=dict(l=10, r=40, t=10, b=10),
        xaxis_range=[0, max(float(cross_df["Predicted LST (°C)"].max()) * 1.2, 4.5)],
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig_cross, width="stretch")
