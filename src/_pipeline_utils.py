"""
Shared utilities for the Hybrid A+C Policy Optimization pipeline.

Provides structured logging, common data-loading helpers, validation
routines, and reusable math/interpolation functions so that individual
pipeline scripts stay DRY and consistent.

Imported by every numbered script (01–06b).
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd


# ============================================================
# Logging
# ============================================================

def configure_logging(
    name: str,
    *,
    level: int = logging.INFO,
    fmt: str = "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
) -> logging.Logger:
    """Return a logger with a consistent format across the pipeline.

    Calling this once per script is sufficient; subsequent calls with the
    same *name* return the already-configured logger.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# ============================================================
# Pipeline errors
# ============================================================

class PipelineError(Exception):
    """Base exception for all pipeline failures."""


class MissingInputError(PipelineError):
    """A required input file or column is absent."""


class DataQualityError(PipelineError):
    """Data fails a sanity or quality check."""


# ============================================================
# I/O helpers
# ============================================================

DATETIME_COLUMNS: list[str] = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
    "shipping_limit_date",
]


def load_csv(
    path: str | Path,
    *,
    parse_dates: Sequence[str] | None = None,
    required_columns: Sequence[str] | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Load a CSV with optional datetime parsing and column validation.

    Raises
    ------
    MissingInputError
        If the file does not exist or required columns are absent.
    """
    path = Path(path)
    if not path.exists():
        raise MissingInputError(f"File not found: {path}")

    df = pd.read_csv(path, parse_dates=parse_dates or False)

    if logger:
        logger.info("Loaded %s — %s rows, %d columns", path, f"{len(df):,}", len(df.columns))

    if required_columns:
        missing = [c for c in required_columns if c not in df.columns]
        if missing:
            raise MissingInputError(f"Missing columns in {path}: {missing}")

    return df


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON config file.

    Raises
    ------
    MissingInputError
        If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise MissingInputError(f"Config not found: {path}")
    with open(path) as fh:
        return json.load(fh)


def save_csv(df: pd.DataFrame, path: str | Path, *, logger: logging.Logger | None = None) -> Path:
    """Write *df* to CSV, creating parent directories as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    if logger:
        logger.info("Saved %s — %s rows, %d columns", path, f"{len(df):,}", len(df.columns))
    return path


def save_json(data: dict, path: str | Path, *, logger: logging.Logger | None = None) -> Path:
    """Write *data* to a pretty-printed JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2, default=_to_native)
    if logger:
        logger.info("Saved %s", path)
    return path


# ============================================================
# Type coercion (numpy → native Python for JSON)
# ============================================================

def _to_native(val: Any) -> Any:
    """Convert numpy scalars/arrays to JSON-safe Python types."""
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating,)):
        return float(val)
    if isinstance(val, np.bool_):
        return bool(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    raise TypeError(f"Object of type {type(val).__name__} is not JSON serializable")


# ============================================================
# Validation helpers
# ============================================================

def validate_columns(df: pd.DataFrame, required: Sequence[str], context: str = "") -> None:
    """Raise :class:`MissingInputError` if *df* lacks any *required* column."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise MissingInputError(f"Missing columns{f' ({context})' if context else ''}: {missing}")


def filter_delivered(df: pd.DataFrame) -> pd.DataFrame:
    """Return rows where ``order_status == 'delivered'``."""
    return df[df["order_status"] == "delivered"].copy()


# ============================================================
# Numeric helpers
# ============================================================

def to_days(td: pd.Series) -> pd.Series:
    """Convert a timedelta Series to float days."""
    return td.dt.total_seconds() / 86_400


def haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: np.ndarray | float,
    lon2: np.ndarray | float,
) -> np.ndarray:
    """Vectorised great-circle distance in km."""
    lat1, lon1, lat2, lon2 = (np.radians(x) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 6_371.0 * 2.0 * np.arcsin(np.sqrt(a))


# ============================================================
# Surface interpolation (used by 06 and 06b)
# ============================================================

def build_rbf_surface(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    grid_res: int = 50,
    smoothing: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """RBF interpolation of scattered (x, y, z) onto a regular grid.

    Returns ``(X, Y, Z)`` meshgrid arrays, or *None* if the input range
    is degenerate.
    """
    from scipy.interpolate import RBFInterpolator  # lazy import

    x_range = x.max() - x.min()
    y_range = y.max() - y.min()
    if x_range < 1e-9 or y_range < 1e-9:
        return None

    x_norm = (x - x.min()) / (x_range + 1e-9)
    y_norm = (y - y.min()) / (y_range + 1e-9)
    coords = np.column_stack([x_norm, y_norm])

    rbf = RBFInterpolator(coords, z, kernel="thin_plate_spline", smoothing=smoothing)

    x_grid = np.linspace(x.min(), x.max(), grid_res)
    y_grid = np.linspace(y.min(), y.max(), grid_res)
    X, Y = np.meshgrid(x_grid, y_grid)

    grid_pts = np.column_stack([
        (X.ravel() - x.min()) / (x_range + 1e-9),
        (Y.ravel() - y.min()) / (y_range + 1e-9),
    ])
    Z = rbf(grid_pts).reshape(X.shape)
    return X, Y, Z


# ============================================================
# Policy-aggregate helpers (used by 05, 06)
# ============================================================

_POLICY_COL_MAP: dict[str, dict[str, str]] = {
    "Standard": {"cost": "cost_standard", "risk": "risk_standard", "co2": "co2_standard"},
    "Economy":  {"cost": "cost_economy",  "risk": "risk_economy",  "co2": "co2_economy"},
    "Express":  {"cost": "cost_express",  "risk": "risk_express",  "co2": "co2_express"},
}


def _aggregate_by_policy(sol: pd.DataFrame, metric: str) -> float:
    total = 0.0
    for policy, cols in _POLICY_COL_MAP.items():
        mask = sol["selected_policy"] == policy
        total += sol.loc[mask, cols[metric]].sum()
    return total


def policy_cost(sol: pd.DataFrame) -> float:
    """Total cost respecting per-order policy assignments."""
    return _aggregate_by_policy(sol, "cost")


def policy_risk(sol: pd.DataFrame) -> float:
    """Total risk respecting per-order policy assignments."""
    return _aggregate_by_policy(sol, "risk")


def policy_co2(sol: pd.DataFrame) -> float:
    """Total CO₂ respecting per-order policy assignments."""
    return _aggregate_by_policy(sol, "co2")


# ============================================================
# CLI helper
# ============================================================

def add_common_args(parser: "argparse.ArgumentParser") -> None:  # noqa: F821
    """Add ``--verbose`` / ``--quiet`` flags shared by every script."""
    import argparse  # noqa: F811

    group = parser.add_mutually_exclusive_group()
    group.add_argument("-v", "--verbose", action="store_true", help="DEBUG-level logging")
    group.add_argument("-q", "--quiet", action="store_true", help="WARNING-level logging only")


def log_level_from_args(args: Any) -> int:
    """Map parsed CLI args to a logging level."""
    if getattr(args, "verbose", False):
        return logging.DEBUG
    if getattr(args, "quiet", False):
        return logging.WARNING
    return logging.INFO
