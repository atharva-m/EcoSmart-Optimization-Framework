"""
01 — Feature Engineering

Takes the raw merged Olist super-dataset (35 columns) and engineers all
features needed by downstream scripts: delivery-timeline decomposition,
SLA slack, corridor identification, and data cleaning.

Inputs
------
data/processed/final_dataset.csv   (35 columns, ~112 650 rows)

Outputs
-------
data/processed/features_engineered.csv

Execution order: 1 of 8
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from _pipeline_utils import (
    add_common_args,
    configure_logging,
    load_csv,
    log_level_from_args,
    save_csv,
    to_days,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

EXPECTED_COLUMNS: list[str] = [
    "order_id", "order_item_id", "product_id", "seller_id",
    "shipping_limit_date", "price", "freight_value", "customer_id",
    "order_status", "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date", "product_category_name",
    "product_name_lenght", "product_description_lenght",
    "product_photos_qty", "product_weight_g", "product_length_cm",
    "product_height_cm", "product_width_cm", "customer_unique_id",
    "customer_zip_code_prefix", "customer_city", "customer_state",
    "seller_zip_code_prefix", "seller_city", "seller_state",
    "product_category_name_english", "cus_lat", "cus_lng",
    "sel_lat", "sel_lng", "distance_km",
]

DATETIME_COLUMNS: list[str] = [
    "order_purchase_timestamp", "order_approved_at",
    "order_delivered_carrier_date", "order_delivered_customer_date",
    "order_estimated_delivery_date", "shipping_limit_date",
]


@dataclass(frozen=True)
class Paths:
    input: Path = Path("./data/processed/final_dataset.csv")
    output: Path = Path("./data/processed/features_engineered.csv")


# ============================================================
# Feature-engineering steps
# ============================================================

def _parse_datetimes(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce date-like columns to ``datetime64``."""
    for col in DATETIME_COLUMNS:
        if col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[col]):
            df[col] = pd.to_datetime(df[col], errors="coerce")

    for col in DATETIME_COLUMNS:
        null_pct = df[col].isna().mean() * 100
        logger.debug("  %s — %.1f%% null", col, null_pct)
    return df


def _clean_quality_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Remove ghost deliveries and nullify impossible timestamps."""
    n_before = len(df)

    # Ghost deliveries: status = 'delivered' but no delivery date
    ghost = (df["order_status"] == "delivered") & df["order_delivered_customer_date"].isna()
    df = df[~ghost].copy()
    logger.info("Removed %d ghost deliveries", ghost.sum())

    # Delivered before carrier handoff → nullify both dates
    bad = df["order_delivered_customer_date"] < df["order_delivered_carrier_date"]
    df.loc[bad, ["order_delivered_customer_date", "order_delivered_carrier_date"]] = pd.NaT
    logger.info("Nullified %d rows with delivery before carrier handoff", bad.sum())

    logger.info("Rows after cleaning: %s (removed %s)", f"{len(df):,}", f"{n_before - len(df):,}")
    return df


def _decompose_delivery_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Add approval, pickup, transit, total delivery, and punctuality columns."""
    df["approval_delay_days"] = to_days(df["order_approved_at"] - df["order_purchase_timestamp"])
    df["carrier_pickup_delay_days"] = to_days(
        df["order_delivered_carrier_date"] - df["order_approved_at"]
    ).clip(lower=0)
    df["transit_time_days"] = to_days(
        df["order_delivered_customer_date"] - df["order_delivered_carrier_date"]
    )
    df["total_delivery_time_days"] = to_days(
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    )
    df["delivery_punctuality_days"] = to_days(
        df["order_delivered_customer_date"] - df["order_estimated_delivery_date"]
    )
    df["is_late"] = df["delivery_punctuality_days"] > 0

    delivered = df[df["order_status"] == "delivered"]
    logger.info(
        "Delivered orders: %s — median total %.1f d, late rate %.1f%%",
        f"{len(delivered):,}",
        delivered["total_delivery_time_days"].median(),
        delivered["is_late"].mean() * 100,
    )
    return df


def _compute_sla_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """SLA window, slack, seller processing, and available batch window."""
    df["sla_window_days"] = to_days(
        df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]
    )
    df["sla_slack_days"] = -df["delivery_punctuality_days"]
    df["seller_processing_days"] = (
        df["approval_delay_days"].clip(lower=0) + df["carrier_pickup_delay_days"]
    )
    df["available_batch_window"] = (
        df["sla_window_days"] - df["seller_processing_days"] - df["transit_time_days"]
    )

    delivered = df[df["order_status"] == "delivered"]
    for threshold in (1, 2, 3, 5, 7):
        pct = (delivered["available_batch_window"] >= threshold).mean() * 100
        logger.debug("  Batch window >= %dd: %.1f%%", threshold, pct)
    return df


def _compute_corridor_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Corridor/route identifiers and weekly-volume statistics."""
    df["corridor"] = df["seller_state"] + "_" + df["customer_state"]
    df["is_intrastate"] = df["seller_state"] == df["customer_state"]
    df["route"] = df["seller_city"] + "_" + df["customer_city"]
    df["route_frequency"] = df["route"].map(df["route"].value_counts())

    delivered = df[df["order_status"] == "delivered"].copy()
    delivered["purchase_week"] = delivered["order_purchase_timestamp"].dt.to_period("W")

    corridor_weekly = (
        delivered.groupby(["corridor", "purchase_week"]).size().reset_index(name="weekly_orders")
    )
    corridor_mean = corridor_weekly.groupby("corridor")["weekly_orders"].mean()
    df["corridor_mean_weekly_volume"] = df["corridor"].map(corridor_mean)

    logger.info(
        "Corridors: %d unique, %d with ≥10 orders/week",
        df["corridor"].nunique(),
        (corridor_mean >= 10).sum(),
    )
    return df


def _compute_product_features(df: pd.DataFrame) -> pd.DataFrame:
    """Volume, value, freight ratio, weight conversions, items-per-order."""
    df["product_volume_cm3"] = df["product_length_cm"] * df["product_width_cm"] * df["product_height_cm"]
    df["item_total_value"] = df["price"] + df["freight_value"]
    df["freight_ratio"] = np.where(df["item_total_value"] > 0, df["freight_value"] / df["item_total_value"], 0)
    df["product_weight_kg"] = df["product_weight_g"] / 1000
    df["items_per_order"] = df.groupby("order_id")["order_item_id"].transform("count")

    median_wt = df["product_weight_g"].median()
    n_filled = df["product_weight_g"].isna().sum()
    df["product_weight_g"] = df["product_weight_g"].fillna(median_wt)
    df["product_weight_kg"] = df["product_weight_kg"].fillna(median_wt / 1000)
    logger.info("Filled %d null weights with median (%.0f g)", n_filled, median_wt)
    return df


def _compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Purchase month, day-of-week, and hour."""
    df["purchase_month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    df["purchase_day_of_week"] = df["order_purchase_timestamp"].dt.day_name()
    df["purchase_hour"] = df["order_purchase_timestamp"].dt.hour
    return df


# ============================================================
# Public API
# ============================================================

def engineer_features(input_path: str | Path, output_path: str | Path) -> pd.DataFrame:
    """Run the full feature-engineering pipeline.

    Parameters
    ----------
    input_path:
        Path to the raw merged Olist dataset.
    output_path:
        Destination for the enriched CSV.

    Returns
    -------
    pd.DataFrame
        The enriched dataset (also written to *output_path*).

    Raises
    ------
    MissingInputError
        If the input file is missing or lacks expected columns.
    """
    logger.info("=" * 72)
    logger.info("01 — FEATURE ENGINEERING")
    logger.info("=" * 72)

    df = load_csv(input_path, required_columns=EXPECTED_COLUMNS, logger=logger)

    df = _parse_datetimes(df)
    df = _clean_quality_issues(df)
    df = _decompose_delivery_timeline(df)
    df = _compute_sla_metrics(df)
    df = _compute_corridor_metadata(df)
    df = _compute_product_features(df)
    df = _compute_temporal_features(df)

    save_csv(df, output_path, logger=logger)
    logger.info("Feature engineering complete — %d new columns", len(df.columns) - len(EXPECTED_COLUMNS))
    return df


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="01 — Feature engineering for policy optimisation",
    )
    parser.add_argument("--input", default=str(Paths.input), help="Raw dataset CSV")
    parser.add_argument("--output", default=str(Paths.output), help="Enriched output CSV")
    add_common_args(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    engineer_features(args.input, args.output)


if __name__ == "__main__":
    main()
