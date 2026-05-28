"""
03 — Train Delivery Risk Prediction Model

Trains an XGBoost regressor to predict total delivery time (days) from
order characteristics available at purchase time.  The model enables
forward-looking risk assessment for the optimiser: each policy modifies
the predicted delivery time, and the optimiser checks whether the
modified time fits within SLA.

Inputs
------
data/processed/features_engineered.csv   (from 01 + 02)

Outputs
-------
models/risk_model.pkl          (trained XGBoost model)
models/risk_metrics.json       (performance metrics + feature importance)

Execution order: 3 of 8 (requires both 01 and 02)
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from _pipeline_utils import (
    MissingInputError,
    add_common_args,
    configure_logging,
    load_csv,
    log_level_from_args,
    save_json,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class Paths:
    input: Path = Path("./data/processed/features_engineered.csv")
    model: Path = Path("./models/risk_model.pkl")
    metrics: Path = Path("./models/risk_metrics.json")


# Structural features (always present after step 01).
STRUCTURAL_FEATURES: list[str] = [
    "distance_km",
    "product_weight_g",
    "route_frequency",
    "corridor_mean_weekly_volume",
]

# Weather features (present after step 01b).
WEATHER_FEATURES: list[str] = [
    "rainfall_day_of_mm",
    "rainfall_3day_mm",
    "rainfall_7day_mm",
    "max_wind_day_of_ms",
    "mean_temp_day_of_c",
    "mean_humidity_day_of_pct",
]

FEATURE_COLUMNS: list[str] = STRUCTURAL_FEATURES + WEATHER_FEATURES
NULLABLE_FEATURES: frozenset[str] = frozenset(WEATHER_FEATURES)
TARGET_COLUMN = "total_delivery_time_days"

MODEL_PARAMS: dict = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.1,
    "min_child_weight": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "verbosity": 0,
    "tree_method": "hist",
    "objective": "reg:squarederror",
}

TEST_SIZE = 0.2
RANDOM_STATE = 42


# ============================================================
# Core routine
# ============================================================

def train_risk_model(
    input_path: str | Path,
    model_path: str | Path,
    metrics_path: str | Path,
) -> tuple:
    """Train an XGBoost regressor to predict delivery time.

    Returns
    -------
    (model, metrics_dict)

    Raises
    ------
    MissingInputError
        If input data or required columns are missing.
    ImportError
        If xgboost is not installed.
    """
    logger.info("=" * 72)
    logger.info("03 — TRAIN DELIVERY RISK MODEL")
    logger.info("=" * 72)

    # ── Load ──────────────────────────────────────────────────
    df = load_csv(input_path, logger=logger)

    required = FEATURE_COLUMNS + [TARGET_COLUMN, "order_status"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        # Check specifically for weather features
        missing_weather = [c for c in WEATHER_FEATURES if c not in df.columns]
        if missing_weather:
            raise MissingInputError(
                f"Weather feature columns not found: {missing_weather}. "
                "Run 02_weather_data_integration.py before this script."
            )
        raise MissingInputError(f"Missing columns: {missing}")

    # ── Filter to valid training samples ─────────────────────
    valid_mask = (
        (df["order_status"] == "delivered")
        & df[TARGET_COLUMN].notna()
        & (df[TARGET_COLUMN] > 0)
        & (df[TARGET_COLUMN] < 60)
        & df["distance_km"].notna()
        & (df["distance_km"] > 0)
        & df["product_weight_g"].notna()
        & (df["product_weight_g"] > 0)
    )
    df_train = df[valid_mask].copy()
    logger.info("Valid training samples: %s / %s", f"{len(df_train):,}", f"{len(df):,}")

    # Drop rows missing structural features; keep weather NaNs (XGBoost-native)
    required_non_null = [f for f in FEATURE_COLUMNS if f not in NULLABLE_FEATURES]
    df_train = df_train.dropna(subset=required_non_null + [TARGET_COLUMN])

    X = df_train[FEATURE_COLUMNS].copy()
    y = df_train[TARGET_COLUMN].copy()

    for col in NULLABLE_FEATURES:
        if col in X.columns:
            logger.info("  %s: %.1f%% non-null", col, X[col].notna().mean() * 100)

    logger.info("Target stats — mean %.1f, median %.1f, std %.1f", y.mean(), y.median(), y.std())

    # ── Split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    logger.info("Train %s / Test %s", f"{len(X_train):,}", f"{len(X_test):,}")

    # ── Train ────────────────────────────────────────────────
    from xgboost import XGBRegressor

    model = XGBRegressor(**MODEL_PARAMS)
    model.fit(X_train, y_train)
    logger.info("XGBoost training complete (%d trees, depth %d)", MODEL_PARAMS["n_estimators"], MODEL_PARAMS["max_depth"])

    # ── Evaluate ─────────────────────────────────────────────
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_mae = mean_absolute_error(y_train, y_train_pred)
    train_rmse = float(np.sqrt(mean_squared_error(y_train, y_train_pred)))
    train_r2 = r2_score(y_train, y_train_pred)

    test_mae = mean_absolute_error(y_test, y_test_pred)
    test_rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    test_r2 = r2_score(y_test, y_test_pred)

    logger.info("Train — MAE %.2f, RMSE %.2f, R² %.3f", train_mae, train_rmse, train_r2)
    logger.info("Test  — MAE %.2f, RMSE %.2f, R² %.3f", test_mae, test_rmse, test_r2)

    r2_gap = train_r2 - test_r2
    if r2_gap > 0.10:
        logger.warning("R² gap %.3f suggests overfitting — consider reducing depth/trees", r2_gap)

    # Feature importance
    importance = pd.DataFrame({
        "feature": FEATURE_COLUMNS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    for _, row in importance.iterrows():
        logger.info("  %-35s %.3f", row["feature"], row["importance"])

    # Residuals
    residuals = y_test - y_test_pred
    logger.info("Residuals — mean %.2f, within ±3d %.1f%%, ±5d %.1f%%",
                residuals.mean(),
                (residuals.abs() <= 3).mean() * 100,
                (residuals.abs() <= 5).mean() * 100)

    # ── Save ─────────────────────────────────────────────────
    model_out = Path(model_path)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)
    logger.info("Model saved: %s", model_out)

    from datetime import datetime

    metrics: dict = {
        "model_type": "XGBRegressor",
        "features": FEATURE_COLUMNS,
        "target": TARGET_COLUMN,
        "training_date": datetime.now().isoformat(),
        "model_params": MODEL_PARAMS,
        "n_samples_train": int(len(X_train)),
        "n_samples_test": int(len(X_test)),
        "target_mean": float(y.mean()),
        "target_median": float(y.median()),
        "target_std": float(y.std()),
        "train_mae": float(train_mae),
        "train_rmse": float(train_rmse),
        "train_r2": float(train_r2),
        "test_mae": float(test_mae),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "r2_gap": float(r2_gap),
        "residual_mean": float(residuals.mean()),
        "residual_std": float(residuals.std()),
        "pct_within_3_days": float((residuals.abs() <= 3).mean()),
        "pct_within_5_days": float((residuals.abs() <= 5).mean()),
        "pct_within_7_days": float((residuals.abs() <= 7).mean()),
        "feature_importance": importance.to_dict("records"),
    }
    save_json(metrics, metrics_path, logger=logger)

    logger.info("Risk model training complete — test MAE %.2f days", test_mae)
    return model, metrics


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="03 — Train delivery risk prediction model")
    defaults = Paths()
    p.add_argument("--input", default=str(defaults.input))
    p.add_argument("--model-output", default=str(defaults.model))
    p.add_argument("--metrics-output", default=str(defaults.metrics))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    train_risk_model(args.input, args.model_output, args.metrics_output)


if __name__ == "__main__":
    main()
