"""Page 1: Project Overview & Model Benchmark."""

from __future__ import annotations

from plotly.subplots import make_subplots
import plotly.graph_objects as go
import streamlit as st

from uhi_model import CLIMATE_ZONE_INFO
from uhi_state import get_data, get_trained_artifacts

df = get_data()
artifacts = get_trained_artifacts()
metrics_df = artifacts["metrics_df"]

best_row = metrics_df.iloc[0]
best_model_short = best_row["Model Architecture"].split(" (")[0]
best_r2 = float(best_row["R² Score"])
best_rmse = float(best_row["RMSE (°C)"])

st.caption(
    "Predicting Land Surface Temperature (LST) anomalies across 50 global cities (2015–2025) "
    "using satellite land-cover indices, urban morphology, and Köppen-Geiger climate classifications."
)

# ---------------------------------------------------------------------------
# Header KPI Cards
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    "Dataset scope",
    f"{len(df):,} observations",
    f"{df['city'].nunique()} cities • {df['year'].min()}–{df['year'].max()}",
    border=True,
    height="stretch",
)
k2.metric(
    "Best model",
    "SVR (RBF Kernel)",
    "5-fold GridSearchCV",
    border=True,
    height="stretch",
)
k3.metric(
    "Peak accuracy (R²)",
    f"{best_r2:.4f}",
    f"{best_r2 * 100:.2f}% variance explained",
    border=True,
    height="stretch",
)
k4.metric(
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
    c_arch1, c_arch2 = st.columns(2, gap="large")
    with c_arch1:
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
    with c_arch2:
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
# Interactive Model Comparison Chart + Master Dataframe
# ---------------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Model performance comparison (test set, N = 110)")

    # Short display labels and consistent model colors across all 3 metric panels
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

    metric_specs = [
        ("R² Score", "R² Score (Higher is Better)", 1.05),
        ("RMSE (°C)", "RMSE in °C (Lower is Better)", float(plot_df["RMSE (°C)"].max()) * 1.22),
        ("MSE (°C²)", "MSE in °C² (Lower is Better)", float(plot_df["MSE (°C²)"].max()) * 1.22),
    ]

    fig_compare = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[spec[1] for spec in metric_specs],
        horizontal_spacing=0.08,
    )

    for col_idx, (metric_col, _, y_max) in enumerate(metric_specs, start=1):
        colors = [model_colors.get(m, "#64748B") for m in plot_df["Model"]]
        vals = plot_df[metric_col].tolist()
        models_x = plot_df["Model"].tolist()
        fig_compare.add_trace(
            go.Bar(
                x=models_x,
                y=vals,
                marker_color=colors,
                text=[f"{v:.4f}" for v in vals],
                textposition="outside",
                showlegend=False,
                hovertemplate=f"<b>%{{x}}</b><br>{metric_col}: %{{y:.4f}}<extra></extra>",
            ),
            row=1,
            col=col_idx,
        )
        fig_compare.update_yaxes(range=[0, y_max], row=1, col=col_idx)
        fig_compare.update_xaxes(tickangle=-25, row=1, col=col_idx)

    fig_compare.update_layout(
        height=410,
        margin=dict(l=10, r=10, t=55, b=25),
    )
    st.plotly_chart(fig_compare, width="stretch")

    st.markdown("**Master evaluation summary** (click any column header to sort)")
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
