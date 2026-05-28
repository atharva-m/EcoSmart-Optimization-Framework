"""
07 — Visualize Optimization Results

Produces publication-quality figures from the sensitivity analysis output.
All plots use a dark theme matching the IV-surface aesthetic.

Inputs
------
results/new_optimization_results.xlsx   (from 06)

Outputs
-------
results/figures/
    01_new_pareto_surface_cost.png
    02_new_pareto_surface_policy.png
    03_new_feasibility_heatmap.png
    04_new_policy_mix_evolution.png
    05_new_cost_vs_co2_tradeoff.png
    06_new_dwell_sensitivity.png
    07_new_reference_scenario_breakdown.png

Execution order: 7 of 8
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from _pipeline_utils import (
    MissingInputError,
    add_common_args,
    build_rbf_surface,
    configure_logging,
    log_level_from_args,
)

logger = logging.getLogger(__name__)

# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class Paths:
    input: Path = Path("./results/new_optimization_results.xlsx")
    output_dir: Path = Path("./results/figures")


DEFAULT_DWELL = 2
DPI = 200

# Dark theme
_BG = "#0a0a0f"
_GRID = "#333333"
_TEXT = "#cccccc"
_LABEL = "#888888"

# Policy palette
_C_STD = "#378ADD"
_C_ECO = "#1D9E75"
_C_EXP = "#E24B4A"
_POLICY_COLORS = {"Standard": _C_STD, "Economy": _C_ECO, "Express": _C_EXP}


# ============================================================
# Colormaps
# ============================================================

def _cmap_cost() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("pareto_cost", [
        (0.12, 0.05, 0.22), (0.28, 0.08, 0.38), (0.52, 0.10, 0.45),
        (0.78, 0.18, 0.35), (0.92, 0.35, 0.22), (0.98, 0.58, 0.15),
        (0.99, 0.82, 0.25), (1.00, 0.97, 0.80),
    ], N=256)


def _cmap_policy() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("policy_mix", [
        (0.20, 0.40, 0.85), (0.15, 0.50, 0.70), (0.10, 0.62, 0.46),
        (0.12, 0.75, 0.38), (0.35, 0.85, 0.25),
    ], N=256)


# ============================================================
# Helpers
# ============================================================

def _dark_figure(figsize: tuple[int, int] = (14, 10)) -> plt.Figure:
    return plt.figure(figsize=figsize, facecolor=_BG)


def _style_3d(ax: plt.Axes, xlabel: str, ylabel: str, zlabel: str, title: str) -> None:
    ax.set_facecolor(_BG)
    ax.set_xlabel(f"\n{xlabel}", fontsize=11, color="white", fontweight="medium", labelpad=10)
    ax.set_ylabel(f"\n{ylabel}", fontsize=11, color="white", fontweight="medium", labelpad=10)
    ax.set_zlabel(f"\n{zlabel}", fontsize=11, color="white", fontweight="medium", labelpad=10)
    ax.set_title(f"{title}\n", fontsize=18, color="white", fontweight="bold", pad=15)
    for axis in ("x", "y", "z"):
        ax.tick_params(axis=axis, colors=_LABEL, labelsize=9)
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = False
        pane.set_edgecolor(_GRID)
    ax.grid(True, alpha=0.15, color="#555555")


def _save(fig: plt.Figure, path: str) -> None:
    plt.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor=_BG)
    plt.close(fig)
    logger.info("    Saved %s", path)


# ============================================================
# Individual figures
# ============================================================

def plot_pareto_cost_surface(feasible: pd.DataFrame, out: str) -> None:
    logger.info("  [1/7] Pareto cost surface")
    df = feasible[feasible["dwell_days"] == DEFAULT_DWELL]
    if len(df) < 6:
        logger.warning("    Skipped — not enough points")
        return

    x, y = df["carbon_target_pct"].values * 100, df["epsilon"].values
    z = df["total_cost"].values / 1e6

    fig = _dark_figure()
    ax = fig.add_subplot(111, projection="3d", facecolor=_BG)

    surface = build_rbf_surface(x, y, z, grid_res=40, smoothing=2.0)
    if surface is not None:
        X, Y, Z = surface
        ax.plot_surface(X, Y, Z, cmap=_cmap_cost(), alpha=0.88, rstride=1, cstride=1, antialiased=True, edgecolor="none")
        ax.plot_wireframe(X, Y, Z, rstride=3, cstride=3, color="white", alpha=0.06, linewidth=0.5)

    ax.scatter(x, y, z, c=z, cmap=_cmap_cost(), s=18, alpha=0.9, edgecolors="white", linewidth=0.4, zorder=10)
    _style_3d(ax, "Carbon Reduction Target (%)", "Risk Tolerance (ε)", "Total Cost (R$ M)",
              f"Pareto Cost Surface (dwell={DEFAULT_DWELL}d)")
    ax.zaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"R$ {v:.2f}M"))
    ax.view_init(elev=28, azim=-52)
    _save(fig, f"{out}/01_new_pareto_surface_cost.png")


def plot_pareto_policy_surface(feasible: pd.DataFrame, out: str) -> None:
    logger.info("  [2/7] Pareto policy mix surface")
    df = feasible[feasible["dwell_days"] == DEFAULT_DWELL]
    if len(df) < 6:
        return

    total = df["standard_count"] + df["economy_count"] + df["express_count"]
    x, y = df["carbon_target_pct"].values * 100, df["epsilon"].values
    z = (df["economy_count"] / total).values

    fig = _dark_figure()
    ax = fig.add_subplot(111, projection="3d", facecolor=_BG)

    surface = build_rbf_surface(x, y, z, grid_res=40, smoothing=2.0)
    if surface is not None:
        X, Y, Z = surface
        Z = np.clip(Z, 0, 1)
        ax.plot_surface(X, Y, Z, cmap=_cmap_policy(), alpha=0.88, rstride=1, cstride=1, antialiased=True, edgecolor="none")
        ax.plot_wireframe(X, Y, Z, rstride=3, cstride=3, color="white", alpha=0.06, linewidth=0.5)

    ax.scatter(x, y, z, c=z, cmap=_cmap_policy(), s=18, alpha=0.9, edgecolors="white", linewidth=0.4, zorder=10)
    _style_3d(ax, "Carbon Reduction Target (%)", "Risk Tolerance (ε)", "Economy Fraction",
              f"Policy Mix Surface (dwell={DEFAULT_DWELL}d)")
    ax.zaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.view_init(elev=28, azim=-52)
    _save(fig, f"{out}/02_new_pareto_surface_policy.png")


def plot_feasibility_heatmap(sensitivity: pd.DataFrame, out: str) -> None:
    logger.info("  [3/7] Feasibility heatmaps")
    dwell_values = sorted(sensitivity["dwell_days"].unique())
    subset = sorted({dwell_values[0], DEFAULT_DWELL, dwell_values[-1]} & set(dwell_values))[:3]

    feas_cmap = LinearSegmentedColormap.from_list("feas", [(0.7, 0.15, 0.15), (0.95, 0.85, 0.20), (0.12, 0.75, 0.38)], N=3)
    fig, axes = plt.subplots(1, len(subset), figsize=(6 * len(subset), 6), facecolor=_BG)
    if len(subset) == 1:
        axes = [axes]

    for ax, dwell in zip(axes, subset):
        ax.set_facecolor(_BG)
        sub = sensitivity[sensitivity["dwell_days"] == dwell]
        pivot = sub.pivot_table(index="epsilon", columns="carbon_target_pct", values="status", aggfunc="first")
        numeric = pivot.map(lambda x: 1 if x == "Feasible" else 0).astype(float).sort_index(ascending=False)

        ax.imshow(numeric.values, cmap=feas_cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(numeric.columns)))
        ax.set_xticklabels([f"{c:.0%}" for c in numeric.columns], fontsize=9, color=_TEXT)
        ax.set_yticks(range(len(numeric.index)))
        ax.set_yticklabels([f"{r:.0f}" for r in numeric.index], fontsize=9, color=_TEXT)

        for i in range(numeric.shape[0]):
            for j in range(numeric.shape[1]):
                v = numeric.values[i, j]
                ax.text(j, i, "F" if v == 1 else "X", ha="center", va="center", fontsize=10,
                        fontweight="bold", color="white" if v == 0 else _BG)

        ax.set_xlabel("Carbon Reduction Target", fontsize=10, color="white")
        ax.set_ylabel("Risk Tolerance (ε)", fontsize=10, color="white")
        ax.set_title(f"Dwell = {dwell}d", fontsize=13, color="white", fontweight="bold")

    plt.suptitle("Feasibility Map: F = Feasible, X = Infeasible", fontsize=16, color="white", fontweight="bold", y=1.02)
    _save(fig, f"{out}/03_new_feasibility_heatmap.png")


def plot_policy_mix_evolution(feasible: pd.DataFrame, out: str) -> None:
    logger.info("  [4/7] Policy mix evolution")
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), facecolor=_BG)

    for ax, eps in zip(axes, (5.0, 10.0, 20.0)):
        ax.set_facecolor(_BG)
        sub = feasible[(feasible["dwell_days"] == DEFAULT_DWELL) & (feasible["epsilon"] == eps)].sort_values("carbon_target_pct")
        if len(sub) < 2:
            ax.set_title(f"ε = {eps:.0f} (insufficient data)", color="white")
            continue

        total = sub["standard_count"] + sub["economy_count"] + sub["express_count"]
        x = sub["carbon_target_pct"].values * 100
        eco_pct = (sub["economy_count"] / total * 100).values
        std_pct = (sub["standard_count"] / total * 100).values

        ax.fill_between(x, 0, eco_pct, color=_C_ECO, alpha=0.85, label="Economy")
        ax.fill_between(x, eco_pct, eco_pct + std_pct, color=_C_STD, alpha=0.85, label="Standard")
        ax.fill_between(x, eco_pct + std_pct, 100, color=_C_EXP, alpha=0.85, label="Express")
        ax.set(xlim=(x.min(), x.max()), ylim=(0, 100))
        ax.set_xlabel("Carbon Reduction Target (%)", fontsize=10, color="white")
        ax.set_ylabel("Policy Share (%)", fontsize=10, color="white")
        ax.set_title(f"ε = {eps:.0f}", fontsize=13, color="white", fontweight="bold")
        ax.tick_params(colors=_LABEL)
        ax.legend(loc="upper right", fontsize=8, facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
        ax.grid(True, alpha=0.1, color="#555")

    plt.suptitle(f"Policy Mix Evolution (dwell={DEFAULT_DWELL}d)", fontsize=16, color="white", fontweight="bold", y=1.02)
    _save(fig, f"{out}/04_new_policy_mix_evolution.png")


def plot_cost_co2_tradeoff(feasible: pd.DataFrame, out: str) -> None:
    logger.info("  [5/7] Cost vs CO₂ tradeoff")
    fig, ax = plt.subplots(figsize=(12, 7), facecolor=_BG)
    ax.set_facecolor(_BG)

    sub = feasible[feasible["dwell_days"] == DEFAULT_DWELL]
    sc = ax.scatter(sub["co2_change_pct"], sub["cost_change_pct"], c=sub["epsilon"], cmap="viridis",
                    s=60, alpha=0.85, edgecolors="white", linewidth=0.4)
    ax.axhline(0, color="#555", ls="--", lw=0.8, alpha=0.6)
    ax.axvline(0, color="#555", ls="--", lw=0.8, alpha=0.6)
    ax.text(-14, -11, "WIN-WIN\n(cheaper + greener)", fontsize=10, color=_C_ECO, ha="center", alpha=0.7, fontweight="bold")
    ax.text(5, 1, "LOSE-LOSE", fontsize=10, color=_C_EXP, ha="center", alpha=0.7, fontweight="bold")

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Risk Tolerance (ε)", color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color=_LABEL)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=_LABEL)

    ax.set(xlabel="CO₂ Change (%)", ylabel="Cost Change (%)")
    ax.xaxis.label.set(fontsize=12, color="white")
    ax.yaxis.label.set(fontsize=12, color="white")
    ax.set_title(f"Cost vs. CO₂ Tradeoff (dwell={DEFAULT_DWELL}d)", fontsize=16, color="white", fontweight="bold")
    ax.tick_params(colors=_LABEL)
    ax.grid(True, alpha=0.1, color="#555")
    _save(fig, f"{out}/05_new_cost_vs_co2_tradeoff.png")


def plot_dwell_sensitivity(feasible: pd.DataFrame, out: str) -> None:
    logger.info("  [6/7] Dwell sensitivity")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=_BG)
    for ax in axes:
        ax.set_facecolor(_BG)

    for eps, color in zip((5.0, 10.0, 20.0), ("#EF9F27", _C_ECO, _C_STD)):
        sub = feasible[feasible["epsilon"] == eps]
        if sub.empty:
            continue
        summary = sub.groupby("dwell_days").agg(
            max_co2_reduction=("co2_change_pct", "min"),
            n_feasible=("status", "count"),
        ).reset_index()
        axes[0].plot(summary["dwell_days"], summary["max_co2_reduction"], "o-", color=color, lw=2, ms=6, label=f"ε = {eps:.0f}")
        axes[1].plot(summary["dwell_days"], summary["n_feasible"], "s-", color=color, lw=2, ms=6, label=f"ε = {eps:.0f}")

    for ax, ylabel, title in zip(axes,
                                  ("Max CO₂ Reduction (%)", "Feasible Scenarios"),
                                  ("Max CO₂ Reduction by Dwell", "Feasibility vs Dwell")):
        ax.set_xlabel("Dwell Days", fontsize=11, color="white")
        ax.set_ylabel(ylabel, fontsize=11, color="white")
        ax.set_title(title, fontsize=13, color="white", fontweight="bold")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white")
        ax.tick_params(colors=_LABEL)
        ax.grid(True, alpha=0.1, color="#555")

    plt.suptitle("Dwell Time Sensitivity", fontsize=16, color="white", fontweight="bold", y=1.02)
    _save(fig, f"{out}/06_new_dwell_sensitivity.png")


def plot_reference_breakdown(ref: pd.DataFrame | None, out: str) -> None:
    logger.info("  [7/7] Reference scenario breakdown")
    if ref is None or ref.empty:
        logger.warning("    Skipped — no reference data")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor=_BG)
    for row in axes:
        for ax in row:
            ax.set_facecolor(_BG)

    # 7a — Policy by distance band
    ax = axes[0, 0]
    r = ref.copy()
    r["distance_bin"] = pd.cut(r["distance_km"], bins=[0, 200, 500, 1000, 2000, 5000],
                                labels=["<200", "200-500", "500-1k", "1k-2k", ">2k"])
    cross = pd.crosstab(r["distance_bin"], r["selected_policy"], normalize="index") * 100
    for pol in ("Economy", "Standard", "Express"):
        if pol not in cross.columns:
            cross[pol] = 0.0

    bottom = np.zeros(len(cross))
    for pol in ("Economy", "Standard", "Express"):
        vals = cross[pol].values
        ax.bar(range(len(cross)), vals, bottom=bottom, color=_POLICY_COLORS[pol], label=pol, alpha=0.85)
        bottom += vals
    ax.set_xticks(range(len(cross)))
    ax.set_xticklabels(cross.index, fontsize=9, color=_TEXT)
    ax.set_ylabel("Share (%)", fontsize=10, color="white")
    ax.set_title("Policy by Distance Band", fontsize=12, color="white", fontweight="bold")
    ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white", fontsize=9)
    ax.tick_params(colors=_LABEL)
    ax.set_ylim(0, 100)

    # 7b — Top corridors
    ax = axes[0, 1]
    if "corridor" in r.columns:
        cp = pd.crosstab(r["corridor"], r["selected_policy"])
        cp["total"] = cp.sum(axis=1)
        top = cp.nlargest(12, "total")
        left = np.zeros(len(top))
        for pol in ("Economy", "Standard", "Express"):
            if pol not in top.columns:
                top[pol] = 0
            ax.barh(range(len(top)), top[pol].values, left=left, color=_POLICY_COLORS[pol], alpha=0.85, label=pol)
            left += top[pol].values
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=8, color=_TEXT)
        ax.set_xlabel("Orders", fontsize=10, color="white")
        ax.set_title("Top 12 Corridors", fontsize=12, color="white", fontweight="bold")
        ax.legend(facecolor="#1a1a2e", edgecolor="#444", labelcolor="white", fontsize=8)
        ax.tick_params(colors=_LABEL)

    # 7c — CO₂ baseline vs optimised
    ax = axes[1, 0]
    bl_co2 = r["co2_standard"].sum()
    opt_co2 = sum(
        r.loc[r["selected_policy"] == pol, f"co2_{pol.lower()}"].sum() for pol in ("Standard", "Economy", "Express")
    )
    bars = ax.bar(["Baseline", "Optimised"], [bl_co2, opt_co2], color=[_C_STD, _C_ECO], alpha=0.85, width=0.5)
    ax.bar_label(bars, labels=[f"{bl_co2:.0f} kg", f"{opt_co2:.0f} kg"], fontsize=10, color="white", padding=5)
    red = (1 - opt_co2 / bl_co2) * 100
    ax.set_title(f"CO₂: {red:.1f}% reduction", fontsize=12, color="white", fontweight="bold")
    ax.set_ylabel("CO₂ (kg)", fontsize=10, color="white")
    ax.tick_params(colors=_LABEL)
    ax.grid(True, alpha=0.1, color="#555", axis="y")

    # 7d — Cost baseline vs optimised
    ax = axes[1, 1]
    bl_cost = r["cost_standard"].sum()
    opt_cost = sum(
        r.loc[r["selected_policy"] == pol, f"cost_{pol.lower()}"].sum() for pol in ("Standard", "Economy", "Express")
    )
    bars = ax.bar(["Baseline", "Optimised"], [bl_cost / 1e6, opt_cost / 1e6], color=[_C_STD, _C_ECO], alpha=0.85, width=0.5)
    ax.bar_label(bars, labels=[f"R$ {bl_cost/1e6:.2f}M", f"R$ {opt_cost/1e6:.2f}M"], fontsize=10, color="white", padding=5)
    chg = (opt_cost - bl_cost) / bl_cost * 100
    ax.set_title(f"Cost: {chg:+.1f}%", fontsize=12, color="white", fontweight="bold")
    ax.set_ylabel("Cost (R$ M)", fontsize=10, color="white")
    ax.tick_params(colors=_LABEL)
    ax.grid(True, alpha=0.1, color="#555", axis="y")

    plt.suptitle("Reference Scenario (ε=10, Carbon=10%)", fontsize=16, color="white", fontweight="bold", y=1.02)
    _save(fig, f"{out}/07_new_reference_scenario_breakdown.png")


# ============================================================
# Public API
# ============================================================

def visualize_results(input_path: str | Path, output_dir: str | Path) -> None:
    """Generate all figures from the optimisation results workbook."""
    logger.info("=" * 72)
    logger.info("07 — VISUALIZE RESULTS")
    logger.info("=" * 72)

    ip = Path(input_path)
    if not ip.exists():
        raise MissingInputError(f"{ip} not found — run 06 first")

    sensitivity = pd.read_excel(ip, sheet_name="Sensitivity")
    feasible = pd.read_excel(ip, sheet_name="Feasible")
    logger.info("Sensitivity: %d, Feasible: %d", len(sensitivity), len(feasible))

    try:
        reference = pd.read_excel(ip, sheet_name="Reference_Detail")
        logger.info("Reference detail: %s orders", f"{len(reference):,}")
    except Exception:
        reference = None
        logger.info("Reference detail: not available")

    od = Path(output_dir)
    od.mkdir(parents=True, exist_ok=True)

    plot_pareto_cost_surface(feasible, str(od))
    plot_pareto_policy_surface(feasible, str(od))
    plot_feasibility_heatmap(sensitivity, str(od))
    plot_policy_mix_evolution(feasible, str(od))
    plot_cost_co2_tradeoff(feasible, str(od))
    plot_dwell_sensitivity(feasible, str(od))
    plot_reference_breakdown(reference, str(od))

    n_figs = len(list(od.glob("*.png")))
    logger.info("Visualisation complete — %d figures in %s", n_figs, od)


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="07 — Visualise optimisation results")
    defaults = Paths()
    p.add_argument("--input", default=str(defaults.input))
    p.add_argument("--output-dir", default=str(defaults.output_dir))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    visualize_results(args.input, args.output_dir)


if __name__ == "__main__":
    main()
