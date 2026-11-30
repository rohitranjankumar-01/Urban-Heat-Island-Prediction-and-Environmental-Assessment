"""Page 1: Project Overview & Model Benchmark."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from uhi_model import CLIMATE_ZONE_INFO
from uhi_state import get_data, get_trained_artifacts

df = get_data()
artifacts = get_trained_artifacts()
metrics_df = artifacts["metrics_df"]

best_row = metrics_df.iloc[0]
best_r2 = float(best_row["R² Score"])
best_rmse = float(best_row["RMSE (°C)"])

st.caption(
    "Predicting Land Surface Temperature (LST) anomalies across 50 global cities (2015–2025) "
    "using satellite land-cover indices, urban morphology, and Köppen-Geiger climate classifications."
)

# ---------------------------------------------------------------------------
# Header KPI Grid (4 uniform tiles)
# ---------------------------------------------------------------------------
with st.grid(4, gap="medium"):
    st.metric(
        "Dataset scope",
        f"{len(df):,} observations",
        f"{df['city'].nunique()} cities • {df['year'].min()}–{df['year'].max()}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Best model",
        "SVR (RBF Kernel)",
        "5-fold GridSearchCV",
        border=True,
        height="stretch",
    )
    st.metric(
        "Peak accuracy (R²)",
        f"{best_r2:.4f}",
        f"{best_r2 * 100:.2f}% variance explained",
        border=True,
        height="stretch",
    )
    st.metric(
        "Lowest error (RMSE)",
        f"{best_rmse:.4f} °C",
        f"MAE: {best_row['MAE (°C)']:.4f} °C",
        border=True,
        height="stretch",
    )

# ---------------------------------------------------------------------------
# Project Architecture & Feature Summary
# ---------------------------------------------------------------------------
with st.expander("Project architecture & engineered feature summary", icon=":material/architecture:"):
    arch_grid = st.grid(2, gap="medium", border=True)
    with arch_grid.cell():
        st.markdown(
            """
            **Satellite & Land-Cover Predictors**
            - `ndvi_mean` — Mean Normalized Difference Vegetation Index (`0–1` scale) measuring urban greenery health.
            - `impervious_pct` — Percentage of concrete and asphalt surfaces (`#1` physical heat driver, ~30.7% RF importance).
            - `tree_canopy_pct` — Percentage of urban area shaded by tree canopy.

            **Custom Engineered Feature**
            - `cooling_deficit_ratio = impervious_pct / (tree_canopy_pct + 1e-4)` — Captures non-linear thermal imbalance between heat-absorbing surfaces and vegetative cooling.
            """
        )
    with arch_grid.cell():
        st.markdown(
            f"""
            **Socio-Environmental Variables & Pipeline**
            - `pop_density_km2` — Population density (persons/km²) reflecting anthropogenic heat concentration (~21.1% RF importance).
            - `climate_zone` — {len(CLIMATE_ZONE_INFO)} Köppen-Geiger climate regimes encoded via `OneHotEncoder(drop="first")`.
            - **Preprocessing & Split**: 80/20 train-test split (`440` train / `110` test, `random_state=42`) with `ColumnTransformer` (`StandardScaler` on numeric features fitted on train only to prevent leakage).
            - **Model Selection**: 5-fold cross-validation (`GridSearchCV`, `scoring="r2"`) across 5 regression architectures.
            """
        )

# ---------------------------------------------------------------------------
# 3-Panel Model Comparison Grid (R², RMSE, MSE)
# ---------------------------------------------------------------------------
st.subheader("Model performance comparison (test set, N = 110)", icon=":material/bar_chart:")

short_names = {
    "Support Vector Regressor (SVR - RBF Kernel)": "SVR (RBF)",
    "Random Forest Regressor (Bagging Ensemble)": "Random Forest",
    "Gradient Boosting Regressor (Boosting Ensemble)": "Gradient Boosting",
    "Decision Tree Regressor (Tuned vs. Untuned)": "Decision Tree",
    "Multiple Linear Regression (Baseline)": "Linear Regression",
}
model_colors = {
    "SVR (RBF)": "#2A9D8F",
    "Random Forest": "#264653",
    "Gradient Boosting": "#E9C46A",
    "Decision Tree": "#F4A261",
    "Linear Regression": "#D95D39",
}

plot_df = metrics_df.copy()
plot_df["Model"] = plot_df["Model Architecture"].map(lambda x: short_names.get(x, x))
colors = [model_colors.get(m, "#64748B") for m in plot_df["Model"]]
models_x = plot_df["Model"].tolist()

metric_specs = [
    ("R² Score", "R² Score (Higher is Better)", 1.08),
    ("RMSE (°C)", "RMSE in °C (Lower is Better)", float(plot_df["RMSE (°C)"].max()) * 1.24),
    ("MSE (°C²)", "MSE in °C² (Lower is Better)", float(plot_df["MSE (°C²)"].max()) * 1.24),
]

chart_grid = st.grid(3, gap="medium", border=True)
for metric_col, panel_title, y_max in metric_specs:
    with chart_grid.cell():
        vals = plot_df[metric_col].tolist()
        fig = go.Figure(
            go.Bar(
                x=models_x,
                y=vals,
                marker_color=colors,
                text=[f"{v:.4f}" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{metric_col}: %{{y:.4f}}<extra></extra>",
            )
        )
        fig.update_layout(
            title=dict(text=panel_title, font=dict(size=14)),
            height=340,
            margin=dict(l=10, r=10, t=42, b=15),
            yaxis=dict(range=[0, y_max]),
            xaxis=dict(tickangle=-25),
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------------------
# Master Evaluation Summary Table
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Master evaluation summary", icon=":material/table_chart:")
    st.caption("Click any column header to sort models by accuracy or error metric.")
    st.dataframe(
        metrics_df,
        width="stretch",
        hide_index=True,
        column_config={
            "R² Score": st.column_config.NumberColumn("R² Score", format="%.4f"),
            "MAE (°C)": st.column_config.NumberColumn("MAE (°C)", format="%.4f"),
            "MSE (°C²)": st.column_config.NumberColumn("MSE (°C²)", format="%.4f"),
            "RMSE (°C)": st.column_config.NumberColumn("RMSE (°C)", format="%.4f"),
        },
    )
