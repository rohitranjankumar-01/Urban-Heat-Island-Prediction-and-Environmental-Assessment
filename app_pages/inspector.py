"""Page 2: Model Inspector & Diagnostics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from uhi_model import MODEL_NAMES
from uhi_state import get_trained_artifacts

artifacts = get_trained_artifacts()
metrics_df = artifacts["metrics_df"]
predictions = artifacts["predictions"]
best_params = artifacts["best_params"]
y_test = artifacts["y_test"]

st.caption(
    "Inspect tuned hyperparameters, residual error distributions, bias-variance tradeoffs, "
    "and feature importances for each regression architecture."
)

selected_model = st.selectbox(
    "Select regression model to inspect",
    options=MODEL_NAMES,
    index=0,
    filter_mode=None,
    key="inspector_model_select",
)

model_row = metrics_df[metrics_df["Model Architecture"] == selected_model].iloc[0]
y_pred = predictions[selected_model]
residuals = y_test - y_pred

# ---------------------------------------------------------------------------
# Dynamic Metric Cards & Optimal Hyperparameters
# ---------------------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
m1.metric("Test R² score", f"{model_row['R² Score']:.4f}", border=True, height="stretch")
m2.metric("Test MAE", f"{model_row['MAE (°C)']:.4f} °C", border=True, height="stretch")
m3.metric("Test MSE", f"{model_row['MSE (°C²)']:.4f} °C²", border=True, height="stretch")
m4.metric("Test RMSE", f"{model_row['RMSE (°C)']:.4f} °C", border=True, height="stretch")

with st.container(border=True):
    st.subheader("Optimal GridSearchCV hyperparameters")
    hp_col1, hp_col2 = st.columns([1, 1.3], gap="large")
    params_dict = best_params[selected_model]
    with hp_col1:
        st.json(params_dict)
    with hp_col2:
        hp_table = pd.DataFrame(
            [{"Hyperparameter": k, "Selected Value": str(v)} for k, v in params_dict.items()]
        )
        st.dataframe(hp_table, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Model-Specific Visual Diagnostics
# ---------------------------------------------------------------------------
diag_c1, diag_c2 = st.columns(2, gap="large")

with diag_c1:
    with st.container(border=True):
        min_v, max_v = float(y_test.min()), float(y_test.max())
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=y_test,
                y=y_pred,
                mode="markers",
                name="Test Observations",
                marker=dict(
                    color="#2A9D8F",
                    size=8,
                    opacity=0.82,
                    line=dict(width=1, color="#1E293B"),
                ),
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal fit (y = x)",
                line=dict(color="#D95D39", dash="dash", width=2),
            )
        )
        fig_avp.update_layout(
            title="Actual vs. predicted LST anomaly (°C)",
            xaxis_title="Ground truth LST anomaly (°C)",
            yaxis_title="Predicted LST anomaly (°C)",
            height=380,
            margin=dict(l=10, r=10, t=45, b=10),
        )
        st.plotly_chart(fig_avp, width="stretch")

with diag_c2:
    with st.container(border=True):
        fig_res = px.histogram(
            x=residuals,
            nbins=20,
            color_discrete_sequence=["#264653"],
            title=f"Residual error distribution (mean = {residuals.mean():+.4f} °C)",
            labels={"x": "Prediction residual (actual - predicted, °C)"},
        )
        fig_res.add_vline(
            x=0,
            line_dash="dash",
            line_color="#D95D39",
            line_width=2,
            annotation_text="Zero error (0 °C)",
        )
        fig_res.update_layout(
            height=380,
            margin=dict(l=10, r=10, t=45, b=10),
            yaxis_title="Frequency",
            showlegend=False,
        )
        st.plotly_chart(fig_res, width="stretch")

# ---------------------------------------------------------------------------
# Conditional Model-Specific Deep Dive
# ---------------------------------------------------------------------------
if "Decision Tree" in selected_model:
    with st.container(border=True):
        st.subheader("Decision Tree bias-variance & pruning analysis")
        dt_df = artifacts["dt_overfit_df"]
        dt_melted = dt_df.melt(
            id_vars=["Model", "Diagnosis"],
            value_vars=["Train R²", "Test R²"],
            var_name="Split",
            value_name="R²",
        )
        c_dt1, c_dt2 = st.columns([1.15, 1], gap="large")
        with c_dt1:
            fig_dt = px.bar(
                dt_melted,
                x="Model",
                y="R²",
                color="Split",
                barmode="group",
                text="R²",
                color_discrete_map={"Train R²": "#E76F51", "Test R²": "#2A9D8F"},
                title="Untuned vs. Tuned Train / Test R² (Overfitting Gap)",
            )
            fig_dt.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig_dt.update_layout(
                height=340,
                yaxis_range=[0, 1.15],
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_dt, width="stretch")
        with c_dt2:
            st.dataframe(dt_df, width="stretch", hide_index=True)
            st.info(
                "An unconstrained Decision Tree memorizes training noise (high Train R², lower Test R²). "
                "Pre-pruning via GridSearchCV closes the generalization gap and lifts Test R².",
                title="Why tuning mattered",
            )

elif "Random Forest" in selected_model or "Gradient Boosting" in selected_model:
    with st.container(border=True):
        is_rf = "Random Forest" in selected_model
        imp_series = artifacts["rf_importances"] if is_rf else artifacts["gb_importances"]
        imp_label = "Random Forest (Gini)" if is_rf else "Gradient Boosting (Deviance)"
        st.subheader(f"Top feature importances — {imp_label}")

        top_n = st.slider("Number of top features to display", 5, min(15, len(imp_series)), 10)
        top_df = imp_series.head(top_n).reset_index()
        top_df.columns = ["Feature", "Relative Importance"]

        fig_imp = px.bar(
            top_df,
            x="Relative Importance",
            y="Feature",
            orientation="h",
            color="Relative Importance",
            color_continuous_scale="Magma",
            text="Relative Importance",
            title=f"Top {top_n} Predictors ({imp_label})",
        )
        fig_imp.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig_imp.update_layout(
            height=380,
            margin=dict(l=10, r=35, t=45, b=10),
            coloraxis_showscale=False,
            xaxis_range=[0, float(top_df["Relative Importance"].max()) * 1.2],
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_imp, width="stretch")
else:
    st.info(
        "Tip: Select **Decision Tree Regressor** to inspect the Train/Test overfitting pruning chart, "
        "or **Random Forest / Gradient Boosting** to inspect tree-based feature importances.",
        icon=":material/lightbulb:",
    )
