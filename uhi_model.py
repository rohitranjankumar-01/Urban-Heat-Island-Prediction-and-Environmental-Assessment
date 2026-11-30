"""ML pipeline and data utilities for Urban Heat Island Prediction & Environmental Assessment."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

DATA_FILE = Path(__file__).resolve().parent / "global_urban_heat_island_2015_2025.csv"
CACHE_FILE = Path(__file__).resolve().parent / ".model_cache.joblib"

NUMERIC_FEATURES = [
    "ndvi_mean",
    "impervious_pct",
    "tree_canopy_pct",
    "pop_density_km2",
    "cooling_deficit_ratio",
]
CATEGORICAL_FEATURES = ["climate_zone"]
TARGET_COL = "lst_anomaly_c"

MODEL_NAMES = [
    "Support Vector Regressor (SVR - RBF Kernel)",
    "Random Forest Regressor (Bagging Ensemble)",
    "Gradient Boosting Regressor (Boosting Ensemble)",
    "Decision Tree Regressor (Tuned vs. Untuned)",
    "Multiple Linear Regression (Baseline)",
]

CLIMATE_ZONE_INFO: dict[str, tuple[str, str]] = {
    "Af": ("Tropical Rainforest", "Constantly warm, humid, abundant year-round rainfall"),
    "Aw": ("Tropical Savanna", "High temperatures year-round with a pronounced dry winter"),
    "BWh": ("Hot Desert", "Arid climate with extreme heat and very low precipitation"),
    "BWn": ("Mild Coastal Desert", "Arid coastal climate moderated by marine fog"),
    "BSh": ("Hot Semi-Arid (Steppe)", "Dry grasslands with hot regimes and water deficit"),
    "BSk": ("Cold Semi-Arid (Steppe)", "Dry grasslands with cooler seasonal temperatures"),
    "Csa": ("Hot-Summer Mediterranean", "Hot dry summers and mild wet winters"),
    "Csb": ("Warm-Summer Mediterranean", "Warm dry summers and mild wet winters"),
    "Cfa": ("Humid Subtropical", "Mild winters and uniform year-round precipitation"),
    "Cfb": ("Oceanic / Marine West Coast", "Mild summers and winters with consistent rainfall"),
    "Cwa": ("Monsoon Humid Subtropical", "Wet hot summers and mild dry winters"),
    "Cwb": ("Subtropical Highland", "Moderate highland temperatures with wet summers and dry winters"),
    "Dfa": ("Hot-Summer Humid Continental", "Freezing snowy winters and hot wet summers"),
    "Dfb": ("Warm-Summer Humid Continental", "Freezing snowy winters and warm wet summers"),
    "Dwa": ("Monsoon Humid Continental", "Severe dry winters and hot wet monsoon summers"),
}


def compute_cooling_deficit_ratio(impervious_pct: float, tree_canopy_pct: float) -> float:
    """Compute engineered ratio of impervious concrete cover to tree canopy cover."""
    return float(impervious_pct) / (float(tree_canopy_pct) + 1e-4)


def load_dataset(csv_path: Path | str = DATA_FILE) -> pd.DataFrame:
    """Load the UHI dataset and engineer cooling_deficit_ratio."""
    df = pd.read_csv(csv_path)
    df["cooling_deficit_ratio"] = df["impervious_pct"] / (df["tree_canopy_pct"] + 1e-4)
    return df


def _evaluate_regression(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "R² Score": round(float(r2_score(y_true, y_pred)), 4),
        "MAE (°C)": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "MSE (°C²)": round(mse, 4),
        "RMSE (°C)": round(float(np.sqrt(mse)), 4),
    }


def train_all_models(df: pd.DataFrame, use_cache: bool = True) -> dict[str, Any]:
    """Reproduce the notebook preprocessing, GridSearchCV tuning, and evaluation across all 5 models."""
    data_mtime = DATA_FILE.stat().st_mtime if DATA_FILE.exists() else None
    if use_cache and CACHE_FILE.exists():
        try:
            cached = joblib.load(CACHE_FILE)
            if (
                cached.get("data_mtime") == data_mtime
                and cached.get("sklearn_version") == sklearn.__version__
            ):
                return cached["artifacts"]
        except Exception:
            pass

    # Only use multiprocessing in the main thread to avoid Windows worker-thread deadlocks
    cv_jobs = -1 if threading.current_thread() is threading.main_thread() else 1

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # 1. Multiple Linear Regression (Baseline)
    linear_model = LinearRegression()
    linear_model.fit(X_train_processed, y_train)
    y_pred_linear = linear_model.predict(X_test_processed)

    # 2. Decision Tree (Untuned vs. Tuned via 5-fold GridSearchCV)
    dt_default = DecisionTreeRegressor(random_state=42)
    dt_default.fit(X_train_processed, y_train)
    y_train_pred_dt_def = dt_default.predict(X_train_processed)
    y_test_pred_dt_def = dt_default.predict(X_test_processed)

    dt_cv = GridSearchCV(
        estimator=DecisionTreeRegressor(random_state=42),
        param_grid={
            "max_depth": [3, 5, 8, 10, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        },
        cv=5,
        scoring="r2",
        n_jobs=cv_jobs,
    )
    dt_cv.fit(X_train_processed, y_train)
    best_dt = dt_cv.best_estimator_
    y_train_pred_dt_tuned = best_dt.predict(X_train_processed)
    y_pred_dt = best_dt.predict(X_test_processed)

    dt_overfit_df = pd.DataFrame(
        [
            {
                "Model": "Untuned Decision Tree",
                "Train R²": round(float(r2_score(y_train, y_train_pred_dt_def)), 4),
                "Test R²": round(float(r2_score(y_test, y_test_pred_dt_def)), 4),
                "Test MAE (°C)": round(float(mean_absolute_error(y_test, y_test_pred_dt_def)), 4),
                "Test RMSE (°C)": round(float(np.sqrt(mean_squared_error(y_test, y_test_pred_dt_def))), 4),
                "Diagnosis": "Overfitting (High Variance)",
            },
            {
                "Model": "Tuned Decision Tree (GridSearchCV)",
                "Train R²": round(float(r2_score(y_train, y_train_pred_dt_tuned)), 4),
                "Test R²": round(float(r2_score(y_test, y_pred_dt)), 4),
                "Test MAE (°C)": round(float(mean_absolute_error(y_test, y_pred_dt)), 4),
                "Test RMSE (°C)": round(float(np.sqrt(mean_squared_error(y_test, y_pred_dt))), 4),
                "Diagnosis": "Well-Regularized / Pruned",
            },
        ]
    )

    # 3. Random Forest Regressor (Bagging)
    rf_cv = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid={
            "n_estimators": [50, 100, 200],
            "max_depth": [5, 10, None],
            "min_samples_split": [2, 5],
        },
        cv=5,
        scoring="r2",
        n_jobs=cv_jobs,
    )
    rf_cv.fit(X_train_processed, y_train)
    best_rf = rf_cv.best_estimator_
    y_pred_rf = best_rf.predict(X_test_processed)

    # 4. Gradient Boosting Regressor (Boosting)
    gb_cv = GridSearchCV(
        estimator=GradientBoostingRegressor(random_state=42),
        param_grid={
            "n_estimators": [50, 100, 150],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 4],
            "subsample": [0.8, 1.0],
        },
        cv=5,
        scoring="r2",
        n_jobs=cv_jobs,
    )
    gb_cv.fit(X_train_processed, y_train)
    best_gb = gb_cv.best_estimator_
    y_pred_gb = best_gb.predict(X_test_processed)

    # 5. Support Vector Regressor (SVR - RBF Kernel)
    svr_cv = GridSearchCV(
        estimator=SVR(kernel="rbf"),
        param_grid={
            "C": [1, 10, 50],
            "gamma": ["scale", 0.01, 0.1],
            "epsilon": [0.01, 0.05, 0.1],
        },
        cv=5,
        scoring="r2",
        n_jobs=cv_jobs,
    )
    svr_cv.fit(X_train_processed, y_train)
    best_svr = svr_cv.best_estimator_
    y_pred_svr = best_svr.predict(X_test_processed)

    models = {
        MODEL_NAMES[0]: best_svr,
        MODEL_NAMES[1]: best_rf,
        MODEL_NAMES[2]: best_gb,
        MODEL_NAMES[3]: best_dt,
        MODEL_NAMES[4]: linear_model,
    }
    predictions = {
        MODEL_NAMES[0]: y_pred_svr,
        MODEL_NAMES[1]: y_pred_rf,
        MODEL_NAMES[2]: y_pred_gb,
        MODEL_NAMES[3]: y_pred_dt,
        MODEL_NAMES[4]: y_pred_linear,
    }
    best_params = {
        MODEL_NAMES[0]: svr_cv.best_params_,
        MODEL_NAMES[1]: rf_cv.best_params_,
        MODEL_NAMES[2]: gb_cv.best_params_,
        MODEL_NAMES[3]: dt_cv.best_params_,
        MODEL_NAMES[4]: {"fit_intercept": True},
    }

    records = []
    for name, y_pred in predictions.items():
        metrics = _evaluate_regression(y_test, y_pred)
        records.append({"Model Architecture": name, **metrics})

    metrics_df = (
        pd.DataFrame(records)
        .sort_values(by="R² Score", ascending=False)
        .reset_index(drop=True)
    )

    ohe_names = preprocessor.named_transformers_["cat"].get_feature_names_out(
        CATEGORICAL_FEATURES
    ).tolist()
    all_feature_names = NUMERIC_FEATURES + ohe_names
    rf_importances = pd.Series(
        best_rf.feature_importances_, index=all_feature_names
    ).sort_values(ascending=False)
    gb_importances = pd.Series(
        best_gb.feature_importances_, index=all_feature_names
    ).sort_values(ascending=False)

    artifacts = {
        "preprocessor": preprocessor,
        "models": models,
        "predictions": predictions,
        "best_params": best_params,
        "metrics_df": metrics_df,
        "dt_overfit_df": dt_overfit_df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "rf_importances": rf_importances,
        "gb_importances": gb_importances,
        "all_feature_names": all_feature_names,
    }
    if use_cache:
        try:
            joblib.dump(
                {
                    "data_mtime": data_mtime,
                    "sklearn_version": sklearn.__version__,
                    "artifacts": artifacts,
                },
                CACHE_FILE,
                compress=3,
            )
        except Exception:
            pass
    return artifacts


def predict_uhi(
    model: Any,
    preprocessor: ColumnTransformer,
    ndvi_mean: float,
    impervious_pct: float,
    tree_canopy_pct: float,
    pop_density_km2: float,
    climate_zone: str,
) -> tuple[float, float]:
    """Predict LST anomaly (°C) for a single urban configuration."""
    ratio = compute_cooling_deficit_ratio(impervious_pct, tree_canopy_pct)
    input_df = pd.DataFrame(
        [
            {
                "ndvi_mean": float(ndvi_mean),
                "impervious_pct": float(impervious_pct),
                "tree_canopy_pct": float(tree_canopy_pct),
                "pop_density_km2": float(pop_density_km2),
                "cooling_deficit_ratio": ratio,
                "climate_zone": climate_zone,
            }
        ]
    )
    processed = preprocessor.transform(input_df)
    prediction = float(model.predict(processed)[0])
    return prediction, ratio


def get_equity_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute surveillance gap statistics and mortality correlations."""
    missing_df = (
        df[df["heat_mortality_per_100k"].isnull()][["city", "country", "climate_zone"]]
        .value_counts()
        .reset_index(name="Missing Years")
    )
    equity_cols = [
        "heat_mortality_per_100k",
        "tree_canopy_pct",
        "impervious_pct",
        "pop_density_km2",
        "lst_anomaly_c",
        "ndvi_mean",
    ]
    corr_series = (
        df[equity_cols]
        .corr()["heat_mortality_per_100k"]
        .drop("heat_mortality_per_100k")
        .sort_values()
        .round(4)
    )
    return {
        "missing_cities_df": missing_df,
        "mortality_correlations": corr_series,
    }
