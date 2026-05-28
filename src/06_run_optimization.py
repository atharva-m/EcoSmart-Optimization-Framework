"""
06 — Run Optimization with Sensitivity Analysis

Greedy optimiser assigns one policy (Standard / Economy / Express) to
each order to minimise total cost, subject to risk tolerance (ε) and
carbon-reduction constraints.  Sensitivity analysis sweeps across
constraint values to produce the Pareto surface.

Inputs
------
data/processed/new_olist_optimization_ready.csv   (from 05)
data/processed/config_policy_factors.json         (from 04)

Outputs
-------
results/new_optimization_results.xlsx
    Sheets: Sensitivity, Feasible, Reference_Detail, Config

Execution order: 6 of 8
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _pipeline_utils import (
    add_common_args,
    configure_logging,
    load_csv,
    load_json,
    log_level_from_args,
    policy_co2,
    policy_cost,
    policy_risk,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class Paths:
    data: Path = Path("./data/processed/new_olist_optimization_ready.csv")
    config: Path = Path("./data/processed/config_policy_factors.json")
    output: Path = Path("./results/new_optimization_results.xlsx")


@dataclass(frozen=True)
class SweepConfig:
    """Parameters for the sensitivity sweep."""
    epsilons: tuple[float, ...] = (0.0, 2.0, 5.0, 7.0, 10.0, 20.0, 30.0, 50.0)
    carbon_targets: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    dwell_days: tuple[int, ...] = (1, 2, 3, 4, 5)


REQUIRED_COLUMNS = [
    "cost_standard", "cost_economy", "cost_express",
    "risk_standard", "risk_economy", "risk_express",
    "co2_standard", "co2_economy", "co2_express",
    "economy_eligible", "available_batch_window",
]


# ============================================================
# Greedy optimiser
# ============================================================

def prepare_policy_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute per-order deltas vs Standard for fast greedy selection."""
    data = pd.DataFrame(index=df.index)
    data["cost_standard"] = df["cost_standard"]
    data["risk_standard"] = df["risk_standard"]
    data["co2_standard"] = df["co2_standard"]

    for policy, suffix in (("economy", "economy"), ("express", "express")):
        data[f"dcost_{suffix}"] = df[f"cost_{suffix}"] - df["cost_standard"]
        data[f"drisk_{suffix}"] = df[f"risk_{suffix}"] - df["risk_standard"]
        data[f"dco2_{suffix}"] = df[f"co2_{suffix}"] - df["co2_standard"]
    return data


def solve_fleet_optimization(
    df: pd.DataFrame,
    data: pd.DataFrame,
    *,
    carbon_limit_kg: float | None = None,
    epsilon: float = 0.0,
    economy_eligible: pd.Series | None = None,
) -> pd.DataFrame | None:
    """Two-phase greedy optimiser.

    Phase 1 — Economy assignment (cost-saving, CO₂-reducing):
        Sort eligible orders by raw cost savings (most negative first).
        Every Economy order pays the same risk price (dwell_days), so
        the greedy-optimal criterion for cost minimisation is the
        largest absolute R$ saving.  Accept while risk budget allows.

    Phase 2 — Risk arbitrage (if carbon target not yet met):
        Swap Standard → Express to free risk budget, enabling more
        Economy assignments.  Sorts Economy candidates by CO₂ impact
        (biggest reduction first) and Express candidates by risk
        freed (most first).  Considers net cost of each swap pair.

    Returns a copy of *df* with ``selected_policy`` column, or ``None``
    if the carbon constraint is infeasible.
    """
    n = len(df)

    total_cost = data["cost_standard"].sum()
    total_risk = data["risk_standard"].sum()
    total_co2 = data["co2_standard"].sum()

    risk_limit = total_risk * (1.0 + epsilon / 100.0) if epsilon > 0 else total_risk
    carbon_limit = np.inf if carbon_limit_kg is None else carbon_limit_kg

    eco_mask = economy_eligible.values.astype(bool) if economy_eligible is not None else np.ones(n, dtype=bool)

    # Vectorised arrays
    dcost_eco = data["dcost_economy"].values
    drisk_eco = data["drisk_economy"].values
    dco2_eco = data["dco2_economy"].values
    dcost_exp = data["dcost_express"].values
    drisk_exp = data["drisk_express"].values
    dco2_exp = data["dco2_express"].values

    assignment = np.zeros(n, dtype=np.int8)  # 0=Std, 1=Eco, 2=Exp
    cur_cost, cur_risk, cur_co2 = total_cost, total_risk, total_co2

    # ── Phase 1: Economy ─────────────────────────────────────
    # Sort by raw cost savings (most negative dcost first).
    # Since risk cost is uniform (dwell_days), this is the greedy-
    # optimal order for cost minimisation.
    eco_idx = np.where(eco_mask & (dco2_eco < -1e-9))[0]
    if len(eco_idx) > 0:
        eco_idx = eco_idx[np.argsort(dcost_eco[eco_idx])]

        for i in eco_idx:
            if cur_risk + drisk_eco[i] > risk_limit + 1e-6:
                continue
            assignment[i] = 1
            cur_cost += dcost_eco[i]
            cur_risk += drisk_eco[i]
            cur_co2 += dco2_eco[i]

    # ── Phase 2: Risk arbitrage ──────────────────────────────
    # For each remaining Economy candidate (sorted by CO₂ impact),
    # search the full Express candidate list for a viable swap.
    # The pointer resets per Economy candidate so that Express
    # candidates skipped for one pairing can be reconsidered for
    # the next — fixing a premature-infeasibility bug in the
    # original single-pointer design.
    if carbon_limit < np.inf and cur_co2 > carbon_limit + 1e-3:
        remaining_eco = np.where(eco_mask & (assignment == 0) & (dco2_eco < -1e-9))[0]
        if len(remaining_eco) > 0:
            remaining_eco = remaining_eco[np.argsort(dco2_eco[remaining_eco])]

        # Pre-sort Express candidates by risk freed (most first)
        std_orders = np.where(assignment == 0)[0]
        if len(std_orders) > 0:
            exp_sorted = std_orders[np.argsort(drisk_exp[std_orders])]
        else:
            exp_sorted = np.array([], dtype=int)

        for eco_i in remaining_eco:
            if cur_co2 <= carbon_limit:
                break

            # Search for a viable Express swap partner
            for exp_i in exp_sorted:
                if assignment[exp_i] != 0:
                    continue

                net_risk = drisk_eco[eco_i] + drisk_exp[exp_i]
                if cur_risk + net_risk > risk_limit + 1e-6:
                    continue

                net_co2 = dco2_eco[eco_i] + dco2_exp[exp_i]
                if net_co2 >= 0:
                    continue

                # Execute swap
                assignment[exp_i] = 2
                assignment[eco_i] = 1
                cur_cost += dcost_eco[eco_i] + dcost_exp[exp_i]
                cur_risk += net_risk
                cur_co2 += net_co2
                break

    # Feasibility check
    if carbon_limit < np.inf and cur_co2 > carbon_limit + 1e-3:
        return None

    result = df.copy()
    _map = {0: "Standard", 1: "Economy", 2: "Express"}
    result["selected_policy"] = [_map[a] for a in assignment]
    return result


# ============================================================
# Sensitivity analysis
# ============================================================

def _build_scenario_row(
    sol: pd.DataFrame | None,
    dwell: int,
    eps: float,
    target: float,
    carbon_limit: float | None,
    bau_cost: float,
    bau_risk: float,
    bau_co2: float,
) -> dict[str, Any]:
    """Build a single row for the sensitivity-results table."""
    base: dict[str, Any] = {
        "dwell_days": dwell,
        "epsilon": eps,
        "carbon_target_pct": target,
        "carbon_limit_kg": carbon_limit,
        "baseline_cost": bau_cost,
        "baseline_risk": bau_risk,
        "baseline_co2": bau_co2,
    }
    if sol is None:
        base["status"] = "Infeasible"
        for k in ("total_cost", "total_risk", "total_co2", "cost_change_pct", "co2_change_pct",
                   "standard_count", "economy_count", "express_count"):
            base[k] = np.nan
        return base

    tc, tr, tco2 = policy_cost(sol), policy_risk(sol), policy_co2(sol)
    counts = sol["selected_policy"].value_counts()
    base.update({
        "status": "Feasible",
        "total_cost": tc,
        "total_risk": tr,
        "total_co2": tco2,
        "cost_change_pct": (tc - bau_cost) / bau_cost * 100,
        "co2_change_pct": (tco2 - bau_co2) / bau_co2 * 100,
        "standard_count": int(counts.get("Standard", 0)),
        "economy_count": int(counts.get("Economy", 0)),
        "express_count": int(counts.get("Express", 0)),
    })
    return base


def run_sensitivity_analysis(
    df: pd.DataFrame,
    sweep: SweepConfig,
) -> pd.DataFrame:
    """Sweep ε × carbon-target × dwell-days and return one row per scenario."""
    total = len(sweep.dwell_days) * len(sweep.epsilons) * (1 + len(sweep.carbon_targets))
    logger.info("Sensitivity sweep: %d scenarios", total)
    start = time.monotonic()
    results: list[dict] = []
    completed = 0

    for dwell in sweep.dwell_days:
        df_dw = df.copy()
        df_dw["risk_economy"] = df_dw["risk_standard"] + dwell
        eco_elig = (df_dw["available_batch_window"] >= dwell) & df_dw["economy_eligible"].astype(bool)
        data = prepare_policy_deltas(df_dw)
        bau_cost, bau_risk, bau_co2 = data["cost_standard"].sum(), data["risk_standard"].sum(), data["co2_standard"].sum()

        for eps in sweep.epsilons:
            # BAU (no carbon constraint)
            sol = solve_fleet_optimization(df_dw, data, epsilon=eps, economy_eligible=eco_elig)
            results.append(_build_scenario_row(sol, dwell, eps, 0.0, None, bau_cost, bau_risk, bau_co2))
            completed += 1

            for target in sweep.carbon_targets:
                if target == 0.0:
                    completed += 1
                    continue
                clim = bau_co2 * (1.0 - target)
                sol = solve_fleet_optimization(df_dw, data, carbon_limit_kg=clim, epsilon=eps, economy_eligible=eco_elig)
                results.append(_build_scenario_row(sol, dwell, eps, target, clim, bau_cost, bau_risk, bau_co2))
                completed += 1

            elapsed = time.monotonic() - start
            rate = completed / elapsed if elapsed > 0 else 0
            logger.debug("  [%d/%d] dwell=%dd eps=%.0f (%.1fs)", completed, total, dwell, eps, elapsed)

    logger.info("Completed %d scenarios in %.1fs", len(results), time.monotonic() - start)
    return pd.DataFrame(results)


# ============================================================
# Public API
# ============================================================

def run_optimization(
    data_path: str | Path,
    config_path: str | Path,
    output_path: str | Path,
    sweep: SweepConfig | None = None,
) -> pd.DataFrame:
    """Full optimisation pipeline: load → solve → sweep → save.

    Returns the sensitivity-results DataFrame.
    """
    if sweep is None:
        sweep = SweepConfig()

    logger.info("=" * 72)
    logger.info("06 — RUN OPTIMIZATION")
    logger.info("=" * 72)

    df = load_csv(data_path, required_columns=REQUIRED_COLUMNS, logger=logger)
    config = load_json(config_path)

    # Baseline
    data = prepare_policy_deltas(df)
    eco_elig = df["economy_eligible"].astype(bool)
    bau_cost, bau_co2 = data["cost_standard"].sum(), data["co2_standard"].sum()
    logger.info("Baseline — cost R$%s, CO₂ %.2f kg", f"{bau_cost:,.2f}", bau_co2)

    # Sensitivity sweep
    results_df = run_sensitivity_analysis(df, sweep)
    feasible = results_df[results_df["status"] == "Feasible"]
    logger.info("Feasible: %d / Infeasible: %d", len(feasible), len(results_df) - len(feasible))

    # Reference scenario
    logger.info("Running reference scenario (ε=10, carbon=10%%)")
    ref_carbon = bau_co2 * 0.90
    ref_sol = solve_fleet_optimization(df, data, carbon_limit_kg=ref_carbon, epsilon=10.0, economy_eligible=eco_elig)

    if ref_sol is not None:
        rc, rco2 = policy_cost(ref_sol), policy_co2(ref_sol)
        logger.info("  Reference cost R$%s (%+.1f%%), CO₂ %.2f kg (%+.1f%%)",
                     f"{rc:,.2f}", (rc - bau_cost) / bau_cost * 100,
                     rco2, (rco2 - bau_co2) / bau_co2 * 100)
    else:
        logger.warning("  Reference scenario is INFEASIBLE")

    # ── Save to Excel ────────────────────────────────────────
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        results_df.to_excel(writer, sheet_name="Sensitivity", index=False)
        feasible.to_excel(writer, sheet_name="Feasible", index=False)

        if ref_sol is not None:
            detail_cols = [c for c in [
                "order_id", "corridor", "distance_km", "product_weight_g",
                *REQUIRED_COLUMNS[:9], "economy_eligible", "selected_policy",
            ] if c in ref_sol.columns]
            ref_sol[detail_cols].to_excel(writer, sheet_name="Reference_Detail", index=False)

        cfg_rows = []
        for pol in ("standard", "economy", "express"):
            p = config[pol]
            cfg_rows.append({
                "policy": pol,
                "cost_multiplier": p.get("cost_multiplier", ""),
                "risk_multiplier": p.get("risk_multiplier", ""),
                "risk_additive_days": p.get("risk_additive_days", ""),
                "emissions_multiplier": p.get("emissions_multiplier", ""),
                "description": p.get("description", ""),
            })
        pd.DataFrame(cfg_rows).to_excel(writer, sheet_name="Config", index=False)

    logger.info("Saved %s", out)
    logger.info("Optimisation complete")
    return results_df


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="05 — Run optimisation with sensitivity analysis")
    defaults = Paths()
    p.add_argument("--data", default=str(defaults.data))
    p.add_argument("--config", default=str(defaults.config))
    p.add_argument("--output", default=str(defaults.output))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    run_optimization(args.data, args.config, args.output)


if __name__ == "__main__":
    main()