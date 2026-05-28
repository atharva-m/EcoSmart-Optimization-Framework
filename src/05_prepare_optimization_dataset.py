"""
05 — Prepare Optimization-Ready Dataset

Merges risk-model predictions with calibrated policy parameters to
produce the final dataset consumed by the optimiser.  Each order gets
9 policy-variant columns (cost/risk/CO₂ × standard/economy/express)
plus an ``economy_eligible`` flag.

Inputs
------
data/processed/features_engineered.csv                (from 01)
models/risk_model.pkl                                 (from 03)
data/processed/config_policy_factors.json             (from 04)
data/processed/corridor_cost_multipliers.csv          (from 04)
data/processed/corridor_express_risk_multipliers.csv  (from 04)

Outputs
-------
data/processed/new_olist_optimization_ready.csv

Execution order: 5 of 8
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from _pipeline_utils import (
    add_common_args,
    configure_logging,
    load_csv,
    load_json,
    log_level_from_args,
    save_csv,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class Paths:
    features: Path = Path("./data/processed/features_engineered.csv")
    risk_model: Path = Path("./models/risk_model.pkl")
    policy_config: Path = Path("./data/processed/config_policy_factors.json")
    corridor_cost_mults: Path = Path("./data/processed/corridor_cost_multipliers.csv")
    corridor_risk_mults: Path = Path("./data/processed/corridor_express_risk_multipliers.csv")
    output: Path = Path("./data/processed/new_olist_optimization_ready.csv")


STRUCTURAL_FEATURES = ["distance_km", "product_weight_g", "route_frequency", "corridor_mean_weekly_volume"]

POLICY_COLS = [
    "cost_standard", "cost_economy", "cost_express",
    "risk_standard", "risk_economy", "risk_express",
    "co2_standard", "co2_economy", "co2_express",
]

OUTPUT_COLUMNS = [
    "order_id",
    "customer_state", "seller_state", "corridor", "distance_km",
    "product_weight_g",
    *POLICY_COLS,
    "sla_window_days", "economy_eligible",
    "economy_cost_multiplier", "express_risk_multiplier",
    "corridor_mean_weekly_volume", "available_batch_window",
    "is_intrastate", "total_delivery_time_days",
]


# ============================================================
# Risk prediction
# ============================================================

def _predict_risk(
    df: pd.DataFrame,
    risk_model: object | None,
    risk_features: list[str],
) -> pd.DataFrame:
    """Add ``risk_standard`` to *df* using the trained model (or fallback)."""
    if risk_model is None:
        df["risk_standard"] = df["total_delivery_time_days"]
        logger.warning("No risk model — using actual delivery days as fallback")
        return df

    missing_struct = [c for c in STRUCTURAL_FEATURES if c not in df.columns]
    if missing_struct:
        df["risk_standard"] = df["total_delivery_time_days"]
        logger.warning("Missing structural features %s — using fallback", missing_struct)
        return df

    # Ensure all model-expected columns exist (add weather as NaN if absent)
    for col in risk_features:
        if col not in df.columns:
            df[col] = np.nan
            logger.info("Weather column '%s' absent — added as NaN", col)

    X = df[risk_features].copy()

    # Fill structural NaNs with median; leave weather NaNs for XGBoost
    for col in STRUCTURAL_FEATURES:
        n_null = X[col].isna().sum()
        if n_null > 0:
            X[col] = X[col].fillna(X[col].median())
            logger.debug("Filled %d NaNs in %s", n_null, col)

    df["risk_standard"] = np.clip(risk_model.predict(X), 1.0, None)  # type: ignore[union-attr]
    logger.info("ML risk predictions — mean %.1f d, median %.1f d",
                df["risk_standard"].mean(), df["risk_standard"].median())
    return df


def _get_risk_features(model: object) -> list[str]:
    """Extract the feature-name list from a trained sklearn/XGBoost model."""
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if hasattr(model, "get_booster"):
        names = model.get_booster().feature_names  # type: ignore[union-attr]
        if names:
            return list(names)
    logger.warning("Could not read feature names from model — using structural only")
    return list(STRUCTURAL_FEATURES)


# ============================================================
# Corridor multiplier loading
# ============================================================

def _load_corridor_cost_multipliers(
    path: str | Path,
    fallback: float,
    df: pd.DataFrame,
) -> pd.Series:
    """Load per-corridor Economy cost multipliers; fall back to flat scalar."""
    try:
        corr = pd.read_csv(path)
        lookup = corr.set_index("corridor")["cost_multiplier"].to_dict()
        result = df["corridor"].map(lookup).fillna(1.0)
        logger.info("Per-corridor Economy cost multipliers loaded (%d corridors)", len(lookup))
        logger.info("  Range: %.3f – %.3f, weighted mean: %.3f",
                     result.min(), result.max(), result.mean())
        return result
    except FileNotFoundError:
        logger.warning("Corridor cost multipliers not found at %s — using flat %.3f", path, fallback)
        return pd.Series(fallback, index=df.index)


def _load_corridor_risk_multipliers(
    path: str | Path,
    fallback: float,
    df: pd.DataFrame,
) -> pd.Series:
    """Load per-corridor Express risk multipliers; fall back to flat scalar."""
    try:
        corr = pd.read_csv(path)
        lookup = corr.set_index("corridor")["express_risk_multiplier"].to_dict()
        result = df["corridor"].map(lookup).fillna(fallback)
        logger.info("Per-corridor Express risk multipliers loaded (%d corridors)", len(lookup))
        logger.info("  Range: %.3f – %.3f, weighted mean: %.3f",
                     result.min(), result.max(), result.mean())
        return result
    except FileNotFoundError:
        logger.warning("Corridor risk multipliers not found at %s — using flat %.3f", path, fallback)
        return pd.Series(fallback, index=df.index)


# ============================================================
# Quality checks
# ============================================================

def _run_quality_checks(df: pd.DataFrame, dwell_days: int) -> int:
    """Log warnings for data-quality issues and return the issue count."""
    issues = 0
    for col in POLICY_COLS:
        neg = (df[col] < 0).sum()
        nul = df[col].isna().sum()
        if neg:
            logger.warning("%s has %d negative values", col, neg)
            issues += 1
        if nul:
            logger.warning("%s has %d null values", col, nul)
            issues += 1

    if not (df["cost_economy"] <= df["cost_standard"]).all():
        issues += 1
        logger.warning("Economy costlier than Standard for %d orders",
                        (df["cost_economy"] > df["cost_standard"]).sum())
    if not (df["cost_express"] > df["cost_standard"]).all():
        issues += 1
    if not ((df["risk_express"] <= df["risk_standard"]).all()
            and (df["risk_economy"] >= df["risk_standard"]).all()):
        issues += 1
        logger.warning("Risk ordering violated for some orders")

    bad_elig = ((df["available_batch_window"] < dwell_days) & df["economy_eligible"]).sum()
    if bad_elig:
        issues += 1
        logger.warning("%d orders with low slack but economy_eligible=True", bad_elig)

    if issues == 0:
        logger.info("All quality checks passed")
    else:
        logger.warning("%d quality issue(s) — review warnings above", issues)
    return issues


# ============================================================
# Public API
# ============================================================

def prepare_optimization_dataset(
    features_path: str | Path,
    risk_model_path: str | Path,
    policy_config_path: str | Path,
    corridor_cost_path: str | Path,
    corridor_risk_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    """Build the optimiser-ready dataset.

    Returns the output DataFrame.
    """
    logger.info("=" * 72)
    logger.info("05 — PREPARE OPTIMIZATION-READY DATASET")
    logger.info("=" * 72)

    # ── Load inputs ──────────────────────────────────────────
    df = load_csv(
        features_path,
        parse_dates=[
            "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        logger=logger,
    )

    risk_model = None
    risk_features: list[str] = []
    try:
        risk_model = joblib.load(risk_model_path)
        risk_features = _get_risk_features(risk_model)
        logger.info("Risk model loaded (%d features)", len(risk_features))
    except FileNotFoundError:
        logger.warning("Risk model not found at %s — will use fallback", risk_model_path)

    config = load_json(policy_config_path)
    eco = config["economy"]
    exp = config["express"]

    # ── Filter valid orders ──────────────────────────────────
    valid = (
        (df["order_status"] == "delivered")
        & df["distance_km"].between(0, 5000, inclusive="neither")
        & (df["freight_value"] > 0)
        & (df["product_weight_g"] > 0)
        & df["sla_window_days"].between(0, 60, inclusive="neither")
    )
    df = df[valid].copy()
    logger.info("Valid orders: %s", f"{len(df):,}")

    # ── Risk (Standard) ──────────────────────────────────────
    df = _predict_risk(df, risk_model, risk_features)

    # ── Cost columns ─────────────────────────────────────────
    df["cost_standard"] = df["freight_value"]

    df["economy_cost_multiplier"] = _load_corridor_cost_multipliers(
        corridor_cost_path, eco["cost_multiplier"], df,
    )
    df["cost_economy"] = df["cost_standard"] * df["economy_cost_multiplier"]
    df["cost_express"] = df["cost_standard"] * exp["cost_multiplier"]

    # ── Risk columns ─────────────────────────────────────────
    dwell_days: int = eco["risk_additive_days"]
    df["risk_economy"] = df["risk_standard"] + dwell_days

    # Per-corridor Express risk multiplier (distance-band calibrated)
    fallback_risk = exp.get("risk_multiplier_weighted_avg", 0.40)
    df["express_risk_multiplier"] = _load_corridor_risk_multipliers(
        corridor_risk_path, fallback_risk, df,
    )
    df["risk_express"] = (df["risk_standard"] * df["express_risk_multiplier"]).clip(lower=1.0)

    logger.info("  risk_standard:  mean=%.1fd", df["risk_standard"].mean())
    logger.info("  risk_economy:   mean=%.1fd (+%dd dwell)", df["risk_economy"].mean(), dwell_days)
    logger.info("  risk_express:   mean=%.1fd (per-corridor, weighted avg %.3f×)",
                df["risk_express"].mean(), df["express_risk_multiplier"].mean())

    # ── CO₂ columns ──────────────────────────────────────────
    ef = config["emissions"]["emission_factor_kg_co2e_per_tonne_km"]
    df["co2_standard"] = (df["product_weight_g"] / 1e6) * df["distance_km"] * ef
    df["co2_economy"] = df["co2_standard"] * eco["emissions_multiplier"]
    df["co2_express"] = df["co2_standard"] * exp["emissions_multiplier"]

    # ── Eligibility ──────────────────────────────────────────
    corridor_thr: int = eco["corridor_volume_threshold_default"]
    df["economy_eligible"] = (
        (df["available_batch_window"] >= dwell_days)
        & (df["corridor_mean_weekly_volume"] >= corridor_thr)
    )
    logger.info("Economy-eligible: %s (%.1f%%)",
                f"{df['economy_eligible'].sum():,}", df["economy_eligible"].mean() * 100)

    # ── Quality checks ───────────────────────────────────────
    _run_quality_checks(df, dwell_days)

    # ── Save ─────────────────────────────────────────────────
    out_cols = [c for c in OUTPUT_COLUMNS if c in df.columns]
    df_out = df[out_cols].copy()
    save_csv(df_out, output_path, logger=logger)

    logger.info("Optimisation dataset ready — %s orders, %d columns",
                f"{len(df_out):,}", len(out_cols))
    return df_out


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="05 — Prepare optimisation-ready dataset")
    defaults = Paths()
    p.add_argument("--features", default=str(defaults.features))
    p.add_argument("--risk-model", default=str(defaults.risk_model))
    p.add_argument("--policy-config", default=str(defaults.policy_config))
    p.add_argument("--corridor-cost-mults", default=str(defaults.corridor_cost_mults))
    p.add_argument("--corridor-risk-mults", default=str(defaults.corridor_risk_mults))
    p.add_argument("--output", default=str(defaults.output))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    prepare_optimization_dataset(
        args.features, args.risk_model, args.policy_config,
        args.corridor_cost_mults, args.corridor_risk_mults, args.output,
    )


if __name__ == "__main__":
    main()