"""
04 — Calibrate Policy Parameters

Derives all policy multipliers, thresholds, and eligibility rules from
the engineered Olist data.  No hardcoded assumptions — every parameter
is either computed empirically or documented with its literature source.

Produces a single JSON config consumed by scripts 05 and 06.

Inputs
------
data/processed/features_engineered.csv   (from 01)

Outputs
-------
data/processed/config_policy_factors.json
data/processed/corridor_cost_multipliers.csv
data/processed/corridor_express_risk_multipliers.csv

Execution order: 4 of 8 (independent of 03)
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.linalg import lstsq

from _pipeline_utils import (
    add_common_args,
    configure_logging,
    filter_delivered,
    load_csv,
    log_level_from_args,
    save_csv,
    save_json,
    validate_columns,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

# GHG emission factor — UK Government GHG Conversion Factors 2023
# Source: DEFRA, "Freighting goods" sheet, HGV all diesel, average laden
ROAD_HGV_KG_CO2E_PER_TONNE_KM = 0.09696

# Fraction of fixed freight cost shareable through consolidation.
# Empirically derived: β₀ is ~92% per-parcel (non-shareable).  The
# observed ~4.3% multi-item freight saving comes from variable-rate
# volume discounts, not fixed-cost sharing.  This value is calibrated
# so that the existing cost formula reproduces the empirical saving.
# Source: SHAREABLE_FRACTION deep-dive (unified_eda.ipynb, Analysis 6.3b)
SHAREABLE_FRACTION = 0.13

# Distance bands for Express risk-multiplier calibration.
EXPRESS_DISTANCE_BANDS: list[tuple[float, float, str]] = [
    (0, 150, "<150km"),
    (150, 300, "150-300km"),
    (300, 500, "300-500km"),
    (500, 800, "500-800km"),
    (800, 1200, "800-1.2kkm"),
    (1200, 2000, "1.2k-2kkm"),
    (2000, 5000, "2k+km"),
]


@dataclass(frozen=True)
class Paths:
    input: Path = Path("./data/processed/features_engineered.csv")
    output_config: Path = Path("./data/processed/config_policy_factors.json")
    output_corridor_cost: Path = Path("./data/processed/corridor_cost_multipliers.csv")
    output_corridor_risk: Path = Path("./data/processed/corridor_express_risk_multipliers.csv")


REQUIRED_COLUMNS: list[str] = [
    "distance_km", "freight_value", "product_weight_g",
    "total_delivery_time_days", "carrier_pickup_delay_days",
    "transit_time_days", "delivery_punctuality_days",
    "available_batch_window", "corridor", "corridor_mean_weekly_volume",
    "seller_state", "customer_state", "order_purchase_timestamp",
]


# ============================================================
# Calibration functions
# ============================================================

def calibrate_freight_regression(delivered: pd.DataFrame) -> dict[str, Any]:
    """Decompose freight into fixed + variable components via OLS.

    Model:  freight = β₀ + β₁·distance + β₂·weight + β₃·distance·weight
    """
    logger.info("  [Freight Regression]")

    valid = delivered[
        (delivered["distance_km"].between(0, 5000, inclusive="neither"))
        & (delivered["freight_value"].between(0, 300, inclusive="neither"))
        & (delivered["product_weight_g"] > 0)
    ].copy()
    valid["weight_kg"] = valid["product_weight_g"] / 1000

    X = np.column_stack([
        np.ones(len(valid)),
        valid["distance_km"].values,
        valid["weight_kg"].values,
        valid["distance_km"].values * valid["weight_kg"].values,
    ])
    y = valid["freight_value"].values

    coeffs, _, _, _ = lstsq(X, y, rcond=None)
    y_pred = X @ coeffs
    r2 = 1.0 - np.sum((y - y_pred) ** 2) / np.sum((y - y.mean()) ** 2)

    med_dist = float(valid["distance_km"].median())
    med_weight = float(valid["weight_kg"].median())
    fixed = float(coeffs[0])
    variable = float(coeffs[1] * med_dist + coeffs[2] * med_weight + coeffs[3] * med_dist * med_weight)
    total = fixed + variable
    fixed_pct = fixed / total

    logger.info("    β₀=R$%.2f  β₁=R$%.4f/km  β₂=R$%.2f/kg  R²=%.3f  fixed_share=%.0f%%",
                fixed, coeffs[1], coeffs[2], r2, fixed_pct * 100)

    return {
        "beta0_fixed": round(fixed, 4),
        "beta1_per_km": round(float(coeffs[1]), 6),
        "beta2_per_kg": round(float(coeffs[2]), 4),
        "beta3_interaction": round(float(coeffs[3]), 8),
        "r_squared": round(float(r2), 4),
        "median_distance_km": round(med_dist, 1),
        "median_weight_kg": round(med_weight, 2),
        "fixed_cost_at_median": round(fixed, 2),
        "variable_cost_at_median": round(variable, 2),
        "fixed_cost_fraction": round(fixed_pct, 4),
        "n_samples": int(len(valid)),
    }


def calibrate_express_policy(
    delivered: pd.DataFrame,
    corridor_risk_out_path: Path,
) -> dict[str, Any]:
    """Profile the top-25% fastest deliveries to derive Express multipliers.

    Computes a per-corridor risk multiplier by mapping each corridor's
    median distance to a distance-band curve calibrated from the empirical
    Express vs Standard delivery-time ratio.
    """
    logger.info("  [Express Policy Calibration]")

    valid = delivered[
        (delivered["total_delivery_time_days"].between(0, 60, inclusive="neither"))
        & (delivered["distance_km"] > 0)
    ].copy()
    valid["delivery_speed"] = valid["distance_km"] / valid["total_delivery_time_days"]

    speed_p75 = float(valid["delivery_speed"].quantile(0.75))
    valid["is_express"] = valid["delivery_speed"] >= speed_p75

    express = valid[valid["is_express"]]
    standard = valid[~valid["is_express"]]
    cost_ratio = float(express["freight_value"].median() / standard["freight_value"].median())

    # ── Per-distance-band risk multipliers ───────────────────
    logger.info("    Per-distance-band risk multipliers:")
    band_rows: list[dict[str, Any]] = []

    for lo, hi, label in EXPRESS_DISTANCE_BANDS:
        band = valid[(valid["distance_km"] >= lo) & (valid["distance_km"] < hi)]
        b_exp = band[band["is_express"]]
        b_std = band[~band["is_express"]]

        if len(b_std) >= 50 and len(b_exp) >= 20:
            mult = float(b_exp["total_delivery_time_days"].median()
                         / b_std["total_delivery_time_days"].median())
        else:
            mult = np.nan

        band_rows.append({
            "dist_lo": lo, "dist_hi": hi, "label": label,
            "risk_multiplier": round(mult, 4) if not np.isnan(mult) else np.nan,
            "n_standard": int(len(b_std)), "n_express": int(len(b_exp)),
        })
        if not np.isnan(mult):
            logger.info("      %s: %.3f× (n_std=%d, n_exp=%d)",
                        label, mult, len(b_std), len(b_exp))

    band_df = pd.DataFrame(band_rows)
    band_df["risk_multiplier"] = (
        band_df["risk_multiplier"].ffill().bfill()
    )

    # ── Map each corridor to its distance band ───────────────
    corridor_med_dist = (
        valid.groupby("corridor")["distance_km"]
        .median()
        .reset_index()
        .rename(columns={"distance_km": "median_distance_km"})
    )

    def _dist_to_mult(dist: float) -> float:
        for _, row in band_df.iterrows():
            if row["dist_lo"] <= dist < row["dist_hi"]:
                return float(row["risk_multiplier"])
        return float(band_df.iloc[-1]["risk_multiplier"])

    corridor_med_dist["express_risk_multiplier"] = (
        corridor_med_dist["median_distance_km"].apply(_dist_to_mult)
    )
    save_csv(corridor_med_dist, corridor_risk_out_path, logger=logger)

    # ── Weighted-average for config summary ──────────────────
    corridor_counts = valid["corridor"].value_counts().to_dict()
    corridor_med_dist["_n"] = corridor_med_dist["corridor"].map(corridor_counts).fillna(0)
    weighted_avg_risk = float(np.average(
        corridor_med_dist["express_risk_multiplier"],
        weights=corridor_med_dist["_n"],
    ))
    logger.info("    Weighted-avg Express risk multiplier: %.3f×", weighted_avg_risk)

    # ── Distance-controlled cost validation (200–500 km) ─────
    mid = valid[valid["distance_km"].between(200, 500)]
    mid_e, mid_s = mid[mid["is_express"]], mid[~mid["is_express"]]

    return {
        "speed_threshold_km_per_day": round(speed_p75, 1),
        "n_express_orders": int(len(express)),
        "n_standard_orders": int(len(standard)),
        "cost_multiplier": round(cost_ratio, 2),
        "risk_multiplier_weighted_avg": round(weighted_avg_risk, 3),
        "risk_multiplier_source": "Per-corridor, distance-band calibrated from P75 speed split",
        "risk_multiplier_by_band": band_df.to_dict("records"),
        "risk_multipliers_path": str(corridor_risk_out_path),
        "emissions_multiplier": 1.20,
        "raw_cost_ratio": round(cost_ratio, 4),
        "controlled_pickup_ratio": round(float(
            mid_e["carrier_pickup_delay_days"].median()
            / mid_s["carrier_pickup_delay_days"].median()
        ), 4),
        "controlled_transit_ratio": round(float(
            mid_e["transit_time_days"].median()
            / mid_s["transit_time_days"].median()
        ), 4),
        "controlled_cost_ratio": round(float(
            mid_e["freight_value"].median()
            / mid_s["freight_value"].median()
        ), 4),
        "controlled_band_km": "200-500",
        "controlled_band_n": int(len(mid)),
        "emissions_source": "Literature estimate: priority dispatch, lower utilization",
    }


def _empirical_cost_multiplier(mean_weekly: float) -> float:
    """Map corridor weekly volume to empirical Economy cost multiplier.

    Derived from deep-dive Analysis 1: consolidation savings are INVERSELY
    correlated with corridor volume.  Sparse long-haul corridors have the
    highest absolute freight and the most room for volume discounts.

    The original model assumed the opposite (denser = bigger saving).
    Source: unified_eda.ipynb, corridor-volume consolidation curve.
    """
    if mean_weekly >= 100:
        return 0.986   # 1.4% saving
    if mean_weekly >= 50:
        return 0.922   # 7.8% saving
    if mean_weekly >= 10:
        return 0.955   # 4.5% saving
    if mean_weekly >= 5:
        return 0.938   # 6.2% saving
    return 0.894       # 10.6% saving


def calibrate_economy_policy(
    delivered: pd.DataFrame,
    freight_regression: dict[str, Any],
    corridor_out_path: Path,
) -> dict[str, Any]:
    """Derive Economy multipliers from empirical consolidation analysis."""
    logger.info("  [Economy Policy Calibration]")

    dc = delivered.copy()
    dc["purchase_week"] = dc["order_purchase_timestamp"].dt.to_period("W")

    corridor_weekly = dc.groupby(["corridor", "purchase_week"]).size().reset_index(name="weekly_orders")
    corridor_stats = corridor_weekly.groupby("corridor")["weekly_orders"].agg(
        ["mean", "median", "count"]
    ).sort_values("mean", ascending=False)

    corridor_stats["cost_multiplier"] = corridor_stats["mean"].apply(_empirical_cost_multiplier)

    # Weighted average for config summary
    delivered_mults = delivered["corridor"].map(
        corridor_stats["cost_multiplier"].to_dict()
    ).fillna(1.0)
    weighted_avg_mult = float(delivered_mults.mean())
    logger.info("    Weighted avg Economy cost multiplier: %.3f", weighted_avg_mult)

    # Coverage by threshold
    coverage_table: dict[int, dict] = {}
    for min_vol in (5, 10, 20, 50):
        qualifying = corridor_stats[corridor_stats["mean"] >= min_vol].index
        cov = delivered["corridor"].isin(qualifying).mean()
        coverage_table[min_vol] = {
            "n_corridors": int(len(qualifying)),
            "order_coverage_pct": round(float(cov) * 100, 1),
        }
        logger.info("    Threshold %d/wk: %d corridors, %.1f%% coverage",
                     min_vol, len(qualifying), cov * 100)

    # Batch-window analysis
    batch_window_stats: dict[int, float] = {}
    for dwell in (1, 2, 3, 5):
        pct = float((delivered["available_batch_window"] >= dwell).mean()) * 100
        batch_window_stats[dwell] = round(pct, 1)

    # Per-corridor multiplier table
    corridor_detail = []
    for corridor_name, row in corridor_stats.iterrows():
        corridor_detail.append({
            "corridor": corridor_name,
            "mean_weekly_volume": round(float(row["mean"]), 1),
            "cost_multiplier": round(float(row["cost_multiplier"]), 4),
        })
    corridor_df = pd.DataFrame(corridor_detail)
    save_csv(corridor_df, corridor_out_path, logger=logger)

    eligible = corridor_df[corridor_df["cost_multiplier"] < 1.0]
    logger.info("    Corridors with consolidation benefit: %d / %d",
                len(eligible), len(corridor_df))

    return {
        "cost_multiplier": round(weighted_avg_mult, 3),
        "cost_multiplier_source": "Empirical per-corridor, inverted volume curve",
        "risk_additive_days": 2,
        "emissions_multiplier": 0.70,
        "emissions_source": (
            "Logistics literature: load factor improvement 50%→80%. "
            "Documented assumption — no truck-capacity data for empirical validation."
        ),
        "shareable_fraction": SHAREABLE_FRACTION,
        "shareable_fraction_source": (
            "Empirical: β₀ is ~92% per-parcel. Observed 4.3% multi-item saving "
            "from variable-rate volume discounts. Value calibrated to reproduce "
            "observed saving in cost formula."
        ),
        "weighted_avg_cost_multiplier": round(weighted_avg_mult, 3),
        "fixed_cost_per_order_brl": round(freight_regression["beta0_fixed"], 2),
        "corridor_volume_threshold_default": 10,
        "dwell_days_default": 2,
        "coverage_by_threshold": coverage_table,
        "eligibility_by_dwell_days": batch_window_stats,
        "corridor_multipliers_path": str(corridor_out_path),
    }


def compute_baseline_emissions(delivered: pd.DataFrame) -> dict[str, Any]:
    """Compute baseline per-order CO₂ statistics."""
    logger.info("  [Baseline Emissions]")

    valid = delivered[(delivered["distance_km"] > 0) & (delivered["product_weight_g"] > 0)].copy()
    valid["co2_kg"] = (valid["product_weight_g"] / 1e6) * valid["distance_km"] * ROAD_HGV_KG_CO2E_PER_TONNE_KM

    total = float(valid["co2_kg"].sum())
    sorted_co2 = valid["co2_kg"].sort_values(ascending=False).values
    top10 = float(sorted_co2[: int(len(sorted_co2) * 0.1)].sum() / sorted_co2.sum())
    top20 = float(sorted_co2[: int(len(sorted_co2) * 0.2)].sum() / sorted_co2.sum())

    logger.info("    Total CO₂ %.2f kg, top-10%% orders = %.1f%% of emissions", total, top10 * 100)

    return {
        "emission_factor_kg_co2e_per_tonne_km": ROAD_HGV_KG_CO2E_PER_TONNE_KM,
        "emission_factor_source": "UK Government GHG Conversion Factors 2023, HGV all diesel, average laden",
        "total_baseline_co2_kg": round(total, 2),
        "mean_co2_per_order_kg": round(float(valid["co2_kg"].mean()), 6),
        "median_co2_per_order_kg": round(float(valid["co2_kg"].median()), 6),
        "top_10pct_emission_share": round(top10, 4),
        "top_20pct_emission_share": round(top20, 4),
        "n_orders_with_emissions": int(len(valid)),
    }


# ============================================================
# Public API
# ============================================================

def calibrate_policies(
    input_path: str | Path,
    output_config: str | Path,
    corridor_cost_out: str | Path,
    corridor_risk_out: str | Path,
) -> dict[str, Any]:
    """Run all calibrations and produce the config JSON."""
    logger.info("=" * 72)
    logger.info("04 — CALIBRATE POLICY PARAMETERS")
    logger.info("=" * 72)

    df = load_csv(
        input_path,
        parse_dates=[
            "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        logger=logger,
    )

    delivered = filter_delivered(df)
    validate_columns(delivered, REQUIRED_COLUMNS, context="calibration")
    logger.info("Delivered orders: %s", f"{len(delivered):,}")

    freight_reg = calibrate_freight_regression(delivered)
    express_cfg = calibrate_express_policy(delivered, Path(corridor_risk_out))
    economy_cfg = calibrate_economy_policy(delivered, freight_reg, Path(corridor_cost_out))
    emissions_cfg = compute_baseline_emissions(delivered)

    config: dict[str, Any] = {
        "standard": {
            "name": "Standard",
            "description": "Baseline road delivery as observed in Olist data.",
            "cost_multiplier": 1.00,
            "risk_multiplier": 1.00,
            "risk_additive_days": 0,
            "emissions_multiplier": 1.00,
        },
        "economy": {
            "name": "Economy (Batched Consolidation)",
            "description": (
                "Deliberate dispatch delay for corridor consolidation. "
                "Cost saving from empirical volume discounts (not fixed-cost "
                "sharing — β₀ is 92% per-parcel)."
            ),
            **economy_cfg,
        },
        "express": {
            "name": "Express (Priority Dispatch)",
            "description": (
                "Compressed seller processing + faster transit. "
                "Risk multiplier is per-corridor (distance-band calibrated)."
            ),
            **express_cfg,
        },
        "freight_regression": freight_reg,
        "emissions": emissions_cfg,
        "metadata": {
            "calibration_date": datetime.now().isoformat(),
            "calibration_version": "hybrid_v2_empirical",
            "input_file": str(input_path),
            "n_total_orders": int(len(df)),
            "n_delivered_orders": int(len(delivered)),
            "framework": "Hybrid: Speed Tiers + Dispatch Timing",
        },
    }

    save_json(config, output_config, logger=logger)
    logger.info("Calibration complete")
    return config


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="04 — Calibrate policy parameters")
    defaults = Paths()
    p.add_argument("--input", default=str(defaults.input))
    p.add_argument("--output-config", default=str(defaults.output_config))
    p.add_argument("--output-corridor-cost", default=str(defaults.output_corridor_cost))
    p.add_argument("--output-corridor-risk", default=str(defaults.output_corridor_risk))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    calibrate_policies(
        args.input, args.output_config,
        args.output_corridor_cost, args.output_corridor_risk,
    )


if __name__ == "__main__":
    main()