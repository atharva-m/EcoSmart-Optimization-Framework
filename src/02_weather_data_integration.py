"""
02 — Integrate Weather Data into Engineered Features

Matches each order to the nearest INMET weather station (by seller
coordinates) and extracts rainfall and weather features around the
order's purchase date.  These features feed into the risk model (02)
as predictors of delivery delay.

Leakage note
-------------
Weather is anchored to ``order_purchase_timestamp`` (fallback:
``order_approved_at``).

Inputs
------
data/processed/features_engineered.csv   (from 01)
data/raw/weather_stations.csv            (INMET station metadata)
data/raw/weather_20{16,17,18}.csv        (hourly weather)

Outputs
-------
data/processed/features_engineered.csv   (updated in-place)
data/processed/weather_daily.csv         (daily station summaries)
data/processed/station_lookup.csv        (seller → station mapping)

Execution order: 2 of 8
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from _pipeline_utils import (
    MissingInputError,
    add_common_args,
    configure_logging,
    haversine_km,
    load_csv,
    log_level_from_args,
    save_csv,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

WEATHER_COLUMNS_ADDED: list[str] = [
    "nearest_station", "station_distance_km",
    "rainfall_day_of_mm", "rainfall_3day_mm", "rainfall_7day_mm",
    "max_wind_day_of_ms", "mean_temp_day_of_c", "mean_humidity_day_of_pct",
]

WINDOW_3DAY = 3
WINDOW_7DAY = 7


@dataclass(frozen=True)
class Paths:
    features: Path = Path("./data/processed/features_engineered.csv")
    stations: Path = Path("./data/raw/weather_stations.csv")
    weather_dir: Path = Path("./data/raw/")
    weather_files: tuple[str, ...] = ("weather_2016.csv", "weather_2017.csv", "weather_2018.csv")
    output_features: Path = Path("./data/processed/features_engineered.csv")
    output_daily: Path = Path("./data/processed/weather_daily.csv")
    output_stations: Path = Path("./data/processed/station_lookup.csv")


# Stations installed after this date are excluded.
STATION_CUTOFF_DATE = "2016-01-01"

# Brazil bounding box for coordinate validation.
_BRAZIL_LAT = (-34.0, 5.0)
_BRAZIL_LON = (-74.0, -34.0)


# ============================================================
# INMET column normalisation
# ============================================================

_INMET_COL_MAP: dict[str, str] = {
    "DATA (YYYY-MM-DD)": "date",
    "HORA UTC": "hour_utc",
    "ESTACAO": "station_code",
    "PRECIPITAÇÃO TOTAL, HORÁRIO (MM)": "total_precipitation_mm",
    "PRECIPITACAO TOTAL, HORARIO (MM)": "total_precipitation_mm",
    "PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO, HORARIA (MB)": "pressure_station_mb",
    "PRESSÃO ATMOSFERICA MAX.NA HORA ANT. (AUT) (MB)": "pressure_max_mb",
    "PRESSAO ATMOSFERICA MAX.NA HORA ANT. (AUT) (MB)": "pressure_max_mb",
    "PRESSÃO ATMOSFERICA MIN. NA HORA ANT. (AUT) (MB)": "pressure_min_mb",
    "PRESSAO ATMOSFERICA MIN. NA HORA ANT. (AUT) (MB)": "pressure_min_mb",
    "RADIACAO GLOBAL (KJ/M²)": "radiation_kj_m2",
    "RADIACAO GLOBAL (KJ/M2)": "radiation_kj_m2",
    "TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)": "temp_c",
    "TEMPERATURA DO PONTO DE ORVALHO (°C)": "dewpoint_c",
    "TEMPERATURA MÁXIMA NA HORA ANT. (AUT) (°C)": "temp_max_c",
    "TEMPERATURA MAXIMA NA HORA ANT. (AUT) (°C)": "temp_max_c",
    "TEMPERATURA MÍNIMA NA HORA ANT. (AUT) (°C)": "temp_min_c",
    "TEMPERATURA MINIMA NA HORA ANT. (AUT) (°C)": "temp_min_c",
    "TEMPERATURA ORVALHO MAX. NA HORA ANT. (AUT) (°C)": "dewpoint_max_c",
    "TEMPERATURA ORVALHO MIN. NA HORA ANT. (AUT) (°C)": "dewpoint_min_c",
    "UMIDADE REL. MAX. NA HORA ANT. (AUT) (%)": "humidity_max_pct",
    "UMIDADE REL. MIN. NA HORA ANT. (AUT) (%)": "humidity_min_pct",
    "UMIDADE RELATIVA DO AR, HORARIA (%)": "humidity_relative_pct",
    "VENTO, DIREÇÃO HORARIA (GR) (° (GR))": "wind_dir_deg",
    "VENTO, DIRECAO HORARIA (GR) (° (GR))": "wind_dir_deg",
    "VENTO, RAJADA MAXIMA (M/S)": "wind_gust_ms",
    "VENTO, VELOCIDADE HORARIA (M/S)": "wind_speed_ms",
}


def _normalize_column_name(col: str) -> str:
    """Map an INMET header to a clean identifier.

    Uses **exact** equality on the upper-cased header — not substring
    matching — to avoid collisions (e.g. 'ESTACAO' inside a pressure
    column header).
    """
    result = _INMET_COL_MAP.get(col.strip().upper())
    if result:
        return result
    return col.strip().upper().lower().replace(" ", "_").replace(",", "").replace("(", "").replace(")", "")


def _detect_delimiter(filepath: str | Path, encoding: str = "latin-1") -> str:
    with open(filepath, encoding=encoding) as fh:
        first = fh.readline()
    return ";" if first.count(";") > first.count(",") else ","


# ============================================================
# Step 1 — Load and filter weather stations
# ============================================================

def load_stations(path: Path, cutoff_date: str) -> pd.DataFrame:
    """Load INMET station metadata; keep only pre-cutoff Brazilian stations."""
    logger.info("[Step 1] Loading weather stations from %s", path)

    df: pd.DataFrame | None = None
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            delim = _detect_delimiter(path, enc)
            df = pd.read_csv(path, encoding=enc, delimiter=delim)
            break
        except Exception:
            continue
    if df is None:
        raise MissingInputError(f"Could not read station file: {path}")

    # Normalise column names heuristically
    col_map: dict[str, str] = {}
    for col in df.columns:
        upper = col.strip().upper()
        if "LAT" in upper:
            col_map[col] = "latitude"
        elif "LON" in upper:
            col_map[col] = "longitude"
        elif "ALT" in upper:
            col_map[col] = "altitude"
        elif "DAT" in upper or "INSTAL" in upper:
            col_map[col] = "date_installed"
        elif "COD" in upper or upper.strip() == "CODE":
            col_map[col] = "station_code"
        else:
            col_map[col] = col.strip().lower().replace(" ", "_")
    df = df.rename(columns=col_map)

    df["date_installed"] = pd.to_datetime(df["date_installed"], dayfirst=True, errors="coerce")

    for coord_col in ("latitude", "longitude", "altitude"):
        if coord_col in df.columns:
            df[coord_col] = pd.to_numeric(
                df[coord_col].astype(str).str.replace(",", ".", regex=False).str.strip(),
                errors="coerce",
            )

    cutoff = pd.to_datetime(cutoff_date)
    df = df[df["date_installed"] < cutoff].copy()

    valid = (
        df["latitude"].between(*_BRAZIL_LAT)
        & df["longitude"].between(*_BRAZIL_LON)
        & df["latitude"].notna()
        & df["longitude"].notna()
    )
    df = df[valid].copy()
    logger.info("Stations after filtering: %d", len(df))
    return df[["station_code", "latitude", "longitude", "altitude", "date_installed"]]


# ============================================================
# Step 2 — Load and aggregate weather data
# ============================================================

_NUMERIC_WEATHER_COLS = [
    "total_precipitation_mm", "temp_c", "temp_max_c", "temp_min_c",
    "humidity_relative_pct", "humidity_min_pct", "wind_gust_ms",
    "wind_speed_ms", "pressure_station_mb", "dewpoint_c", "radiation_kj_m2",
]


def load_weather_data(weather_dir: Path, weather_files: Sequence[str]) -> pd.DataFrame:
    """Load hourly INMET weather CSVs and aggregate to daily summaries."""
    logger.info("[Step 2] Loading and aggregating weather data")

    all_dfs: list[pd.DataFrame] = []
    for wf in weather_files:
        filepath = weather_dir / wf
        if not filepath.exists():
            logger.warning("  %s not found — skipping", filepath)
            continue

        df: pd.DataFrame | None = None
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                delim = _detect_delimiter(str(filepath), enc)
                df = pd.read_csv(filepath, encoding=enc, delimiter=delim, low_memory=False)
                break
            except Exception:
                continue
        if df is None:
            logger.error("  Failed to read %s", filepath)
            continue

        logger.info("  %s — %s rows", wf, f"{len(df):,}")
        df.columns = [_normalize_column_name(c) for c in df.columns]
        all_dfs.append(df)

    if not all_dfs:
        raise MissingInputError("No weather files could be loaded")

    weather = pd.concat(all_dfs, ignore_index=True)
    logger.info("Combined hourly records: %s", f"{len(weather):,}")

    if "date" not in weather.columns:
        raise MissingInputError(f"No 'date' column after normalisation. Columns: {list(weather.columns)}")
    weather["date"] = pd.to_datetime(weather["date"], dayfirst=True, errors="coerce")

    for col in _NUMERIC_WEATHER_COLS:
        if col in weather.columns:
            if weather[col].dtype == object:
                weather[col] = weather[col].astype(str).str.replace(",", ".", regex=False).str.strip()
            weather[col] = pd.to_numeric(weather[col], errors="coerce")

    if "station_code" not in weather.columns:
        raise MissingInputError("No station_code column in weather data")
    weather["station_code"] = weather["station_code"].astype(str).str.strip()

    # Rename to downstream-expected names
    rename = {}
    if "total_precipitation_mm" in weather.columns and "precipitation_mm" not in weather.columns:
        rename["total_precipitation_mm"] = "precipitation_mm"
    if "humidity_relative_pct" in weather.columns and "humidity_pct" not in weather.columns:
        rename["humidity_relative_pct"] = "humidity_pct"
    if rename:
        weather = weather.rename(columns=rename)

    # Daily aggregation
    agg: dict[str, str] = {}
    _agg_map = {
        "precipitation_mm": "sum", "temp_c": "mean", "temp_max_c": "max",
        "temp_min_c": "min", "humidity_pct": "mean", "wind_gust_ms": "max",
        "wind_speed_ms": "mean",
    }
    for col, func in _agg_map.items():
        if col in weather.columns:
            agg[col] = func
    if not agg:
        raise MissingInputError("No recognisable weather columns to aggregate")

    daily = weather.dropna(subset=["date"]).groupby(["station_code", "date"]).agg(agg).reset_index()
    logger.info("Daily summaries: %s station-days (%s – %s)", f"{len(daily):,}", daily["date"].min(), daily["date"].max())
    return daily


# ============================================================
# Step 3 — Match orders to nearest stations
# ============================================================

def match_orders_to_stations(df: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    """Map each unique seller location to its nearest INMET station."""
    logger.info("[Step 3] Matching sellers to nearest weather stations")

    seller_locs = df.loc[df["sel_lat"].notna() & df["sel_lng"].notna(), ["sel_lat", "sel_lng"]].drop_duplicates()
    logger.info("  Unique seller locations: %s, stations: %d", f"{len(seller_locs):,}", len(stations))

    st_lat = stations["latitude"].values
    st_lon = stations["longitude"].values
    st_codes = stations["station_code"].values

    rows: list[dict] = []
    for _, loc in seller_locs.iterrows():
        dists = haversine_km(loc["sel_lat"], loc["sel_lng"], st_lat, st_lon)
        idx = int(np.argmin(dists))
        rows.append({
            "sel_lat": loc["sel_lat"],
            "sel_lng": loc["sel_lng"],
            "nearest_station": st_codes[idx],
            "station_distance_km": dists[idx],
        })

    mapping = pd.DataFrame(rows)
    logger.info(
        "  Station distance — mean %.1f km, median %.1f km, max %.1f km",
        mapping["station_distance_km"].mean(),
        mapping["station_distance_km"].median(),
        mapping["station_distance_km"].max(),
    )
    far = (mapping["station_distance_km"] > 200).sum()
    if far:
        logger.warning("  %d sellers are >200 km from nearest station", far)
    return mapping


# ============================================================
# Step 4 — Compute weather features per order
# ============================================================

def compute_weather_features(
    df: pd.DataFrame, daily: pd.DataFrame, mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Attach weather features to each order using purchase-date anchoring.

    Idempotent: drops any pre-existing weather columns before re-computing.
    """
    logger.info("[Step 4] Computing weather features per order")

    # Drop prior weather columns for idempotency
    df = df.drop(columns=[c for c in WEATHER_COLUMNS_ADDED if c in df.columns])

    # Merge station mapping
    df = df.merge(mapping, on=["sel_lat", "sel_lng"], how="left")

    # Anchor to purchase date (no leakage)
    df["_weather_date"] = pd.to_datetime(df["order_purchase_timestamp"], errors="coerce")
    fallback = df["_weather_date"].isna()
    if fallback.any() and "order_approved_at" in df.columns:
        df.loc[fallback, "_weather_date"] = pd.to_datetime(df.loc[fallback, "order_approved_at"], errors="coerce")
    df["_weather_date_only"] = df["_weather_date"].dt.normalize()

    # Rolling rainfall windows
    daily_sorted = daily.sort_values(["station_code", "date"]).copy()
    daily_sorted["date"] = pd.to_datetime(daily_sorted["date"])
    if "precipitation_mm" in daily_sorted.columns:
        for window, name in ((WINDOW_3DAY, "rain_3d"), (WINDOW_7DAY, "rain_7d")):
            daily_sorted[name] = daily_sorted.groupby("station_code")["precipitation_mm"].transform(
                lambda s: s.rolling(window, min_periods=1).sum()
            )
    else:
        daily_sorted["rain_3d"] = np.nan
        daily_sorted["rain_7d"] = np.nan

    # Vectorised merge
    lookup_cols = ["station_code", "date"]
    value_cols = [c for c in ("precipitation_mm", "rain_3d", "rain_7d", "wind_gust_ms", "temp_c", "humidity_pct") if c in daily_sorted.columns]
    daily_dedup = daily_sorted[lookup_cols + value_cols].drop_duplicates(subset=lookup_cols)

    keys = df[["nearest_station", "_weather_date_only"]].rename(
        columns={"nearest_station": "station_code", "_weather_date_only": "date"}
    ).reset_index()
    merged = keys.merge(daily_dedup, on=["station_code", "date"], how="left").set_index("index")

    df["rainfall_day_of_mm"] = merged.get("precipitation_mm", np.nan)
    df["rainfall_3day_mm"] = merged.get("rain_3d", np.nan)
    df["rainfall_7day_mm"] = merged.get("rain_7d", np.nan)
    df["max_wind_day_of_ms"] = merged.get("wind_gust_ms", np.nan)
    df["mean_temp_day_of_c"] = merged.get("temp_c", np.nan)
    df["mean_humidity_day_of_pct"] = merged.get("humidity_pct", np.nan)

    for col in WEATHER_COLUMNS_ADDED:
        if col in df.columns:
            pct = df[col].notna().mean() * 100
            logger.info("  %s: %.1f%% coverage", col, pct)

    df = df.drop(columns=["_weather_date", "_weather_date_only"], errors="ignore")
    return df


# ============================================================
# Public API
# ============================================================

def integrate_weather(
    features_path: str | Path,
    stations_path: str | Path,
    weather_dir: str | Path,
    weather_files: Sequence[str],
    *,
    output_features: str | Path,
    output_daily: str | Path,
    output_stations: str | Path,
) -> pd.DataFrame:
    """Full weather-integration pipeline.

    Returns the enriched features DataFrame.
    """
    logger.info("=" * 72)
    logger.info("02 — INTEGRATE WEATHER DATA")
    logger.info("=" * 72)

    df = load_csv(
        features_path,
        parse_dates=[
            "order_purchase_timestamp", "order_approved_at",
            "order_delivered_carrier_date", "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
        logger=logger,
    )

    stations = load_stations(Path(stations_path), STATION_CUTOFF_DATE)
    daily = load_weather_data(Path(weather_dir), weather_files)

    # Cross-reference stations that have both metadata and observations
    common = set(daily["station_code"].unique()) & set(stations["station_code"].unique())
    stations = stations[stations["station_code"].isin(common)]
    daily = daily[daily["station_code"].isin(common)]
    logger.info("Stations with both metadata and weather data: %d", len(common))

    mapping = match_orders_to_stations(df, stations)
    df = compute_weather_features(df, daily, mapping)

    logger.info("[Step 5] Saving outputs")
    save_csv(df, output_features, logger=logger)
    save_csv(daily, output_daily, logger=logger)
    save_csv(mapping, output_stations, logger=logger)

    logger.info("Weather integration complete")
    return df


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="02 — Integrate INMET weather data into features")
    defaults = Paths()
    p.add_argument("--features", default=str(defaults.features))
    p.add_argument("--stations", default=str(defaults.stations))
    p.add_argument("--weather-dir", default=str(defaults.weather_dir))
    p.add_argument("--output-features", default=str(defaults.output_features))
    p.add_argument("--output-daily", default=str(defaults.output_daily))
    p.add_argument("--output-stations", default=str(defaults.output_stations))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    defaults = Paths()
    integrate_weather(
        features_path=args.features,
        stations_path=args.stations,
        weather_dir=args.weather_dir,
        weather_files=defaults.weather_files,
        output_features=args.output_features,
        output_daily=args.output_daily,
        output_stations=args.output_stations,
    )


if __name__ == "__main__":
    main()
