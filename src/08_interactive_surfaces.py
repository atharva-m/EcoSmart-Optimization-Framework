"""
08 — Interactive 3D Pareto Surfaces (Plotly)

Generates interactive HTML files for the cost and policy-mix surfaces.
Open in any browser — supports drag rotation, zoom, and hover tooltips.

Inputs
------
results/new_optimization_results.xlsx   (from 06)

Outputs
-------
results/figures/interactive_pareto_cost.html
results/figures/interactive_pareto_policy.html

Execution order: 8 (optional, after 07)
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from _pipeline_utils import (
    MissingInputError,
    add_common_args,
    build_rbf_surface,
    configure_logging,
    log_level_from_args,
)

logger = logging.getLogger(__name__)

# Lazy import — plotly is an optional dependency.
try:
    import plotly.graph_objects as go
except ImportError:
    go = None  # type: ignore[assignment]

# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class Paths:
    input: Path = Path("./results/new_optimization_results.xlsx")
    output_dir: Path = Path("./results/figures")


DEFAULT_DWELL = 2

# Shared dark-theme scene defaults
_SCENE_AXIS = dict(
    tickfont=dict(size=10, color="#aaa"),
    gridcolor="#333",
    zerolinecolor="#555",
    backgroundcolor="#0d0d15",
)

_CAMERA = dict(eye=dict(x=1.8, y=-1.5, z=0.9), up=dict(x=0, y=0, z=1))
_ASPECT = dict(x=1.2, y=1.2, z=0.8)

# Colour scales
_COST_SCALE = [
    [0.00, "#1e0d38"], [0.15, "#47146b"], [0.30, "#851a73"],
    [0.45, "#c72e59"], [0.60, "#eb5938"], [0.75, "#fa9426"],
    [0.90, "#fdd140"], [1.00, "#fff8cc"],
]

_POLICY_SCALE = [
    [0.00, "#3366dd"], [0.25, "#267396"],
    [0.50, "#1a9e75"], [0.75, "#1ec050"],
    [1.00, "#59d940"],
]


# ============================================================
# Figure builders
# ============================================================

def _make_scene(x_title: str, y_title: str, z_title: str, **z_extra: dict) -> dict:
    """Build a Plotly ``scene`` dict with consistent dark styling."""
    def _axis(title: str, **kw: dict) -> dict:
        base = dict(_SCENE_AXIS)
        base["title"] = dict(text=title, font=dict(size=12, color="white"))
        base.update(kw)
        return base

    return dict(
        xaxis=_axis(x_title),
        yaxis=_axis(y_title),
        zaxis=_axis(z_title, **z_extra),
        camera=_CAMERA,
        aspectratio=_ASPECT,
    )


def plot_interactive_cost_surface(feasible: pd.DataFrame, output_dir: str) -> None:
    """Interactive 3D cost surface with Plotly."""
    logger.info("  [1/2] Interactive cost surface")

    df = feasible[feasible["dwell_days"] == DEFAULT_DWELL].copy()
    if len(df) < 6:
        logger.warning("    Skipped — not enough data points")
        return

    x = df["carbon_target_pct"].values * 100
    y = df["epsilon"].values
    z = df["total_cost"].values / 1e6

    surface_data = build_rbf_surface(x, y, z, grid_res=40, smoothing=2.0)
    if surface_data is None:
        logger.warning("    Skipped — surface build failed")
        return
    X, Y, Z = surface_data

    traces = [
        go.Surface(
            x=X[0], y=Y[:, 0], z=Z,
            colorscale=_COST_SCALE, opacity=0.90, showscale=True,
            colorbar=dict(
                title=dict(text="Cost (R$ M)", font=dict(color="white", size=12)),
                tickfont=dict(color="#aaa", size=10), tickformat=".2f", len=0.6, y=0.5,
            ),
            hovertemplate="Carbon Target: %{x:.1f}%<br>ε: %{y:.0f}<br>Cost: R$ %{z:.3f}M<extra></extra>",
        ),
        go.Scatter3d(
            x=x, y=y, z=z, mode="markers",
            marker=dict(size=4, color=z, colorscale="YlOrRd", opacity=0.9, line=dict(width=0.5, color="white")),
            hovertext=[
                f"Carbon: {xi:.0f}%<br>ε: {yi:.0f}<br>Cost: R$ {zi:.3f}M<br>"
                f"Eco: {int(eco):,} | Std: {int(std):,} | Exp: {int(exp):,}"
                for xi, yi, zi, eco, std, exp in zip(
                    x, y, z, df["economy_count"], df["standard_count"], df["express_count"]
                )
            ],
            hoverinfo="text", name="Optimizer solutions",
        ),
    ]

    fig = go.Figure(data=traces, layout=go.Layout(
        title=dict(text=f"Pareto Cost Surface (dwell={DEFAULT_DWELL}d)", font=dict(size=22, color="white"), x=0.5),
        scene=_make_scene("Carbon Reduction Target (%)", "Risk Tolerance (ε)", "Total Cost (R$ M)", tickformat=".2f"),
    ))

    out_path = f"{output_dir}/interactive_pareto_cost.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    logger.info("    Saved %s", out_path)


def plot_interactive_policy_surface(feasible: pd.DataFrame, output_dir: str) -> None:
    """Interactive 3D policy-mix surface with Plotly."""
    logger.info("  [2/2] Interactive policy mix surface")

    df = feasible[feasible["dwell_days"] == DEFAULT_DWELL].copy()
    if len(df) < 6:
        logger.warning("    Skipped — not enough data points")
        return

    total = df["standard_count"] + df["economy_count"] + df["express_count"]
    eco_frac = df["economy_count"] / total
    std_frac = df["standard_count"] / total
    exp_frac = df["express_count"] / total

    x = df["carbon_target_pct"].values * 100
    y = df["epsilon"].values
    z = eco_frac.values

    surface_data = build_rbf_surface(x, y, z, grid_res=40, smoothing=2.0)
    if surface_data is None:
        logger.warning("    Skipped — surface build failed")
        return
    X, Y, Z = surface_data
    Z = np.clip(Z, 0, 1)

    traces = [
        go.Surface(
            x=X[0], y=Y[:, 0], z=Z,
            colorscale=_POLICY_SCALE, opacity=0.90, showscale=True,
            colorbar=dict(
                title=dict(text="Economy %", font=dict(color="white", size=12)),
                tickfont=dict(color="#aaa", size=10), tickformat=".0%", len=0.6, y=0.5,
            ),
            hovertemplate="Carbon Target: %{x:.1f}%<br>ε: %{y:.0f}<br>Economy: %{z:.1%}<extra></extra>",
        ),
        go.Scatter3d(
            x=x, y=y, z=z, mode="markers",
            marker=dict(size=4, color=z, colorscale=[[0, "#3366dd"], [0.5, "#1a9e75"], [1, "#59d940"]],
                        opacity=0.9, line=dict(width=0.5, color="white")),
            hovertext=[
                f"Carbon: {xi:.0f}%<br>ε: {yi:.0f}<br>Economy: {ef:.1%}<br>Standard: {sf:.1%}<br>Express: {xf:.1%}"
                for xi, yi, ef, sf, xf in zip(x, y, eco_frac, std_frac, exp_frac)
            ],
            hoverinfo="text", name="Optimizer solutions",
        ),
    ]

    fig = go.Figure(data=traces, layout=go.Layout(
        title=dict(text=f"Policy Mix: Economy Fraction (dwell={DEFAULT_DWELL}d)", font=dict(size=22, color="white"), x=0.5),
        scene=_make_scene("Carbon Reduction Target (%)", "Risk Tolerance (ε)", "Economy Fraction",
                          tickformat=".0%", range=[0, 1]),
    ))

    out_path = f"{output_dir}/interactive_pareto_policy.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    logger.info("    Saved %s", out_path)


# ============================================================
# Public API
# ============================================================

def generate_interactive_surfaces(input_path: str | Path, output_dir: str | Path) -> None:
    """Generate both interactive Plotly surfaces."""
    if go is None:
        raise ImportError("plotly is required: pip install plotly")

    logger.info("=" * 72)
    logger.info("08 — INTERACTIVE 3D PARETO SURFACES")
    logger.info("=" * 72)

    ip = Path(input_path)
    if not ip.exists():
        raise MissingInputError(f"{ip} not found — run 07 first")

    feasible = pd.read_excel(ip, sheet_name="Feasible")
    logger.info("Feasible scenarios: %d", len(feasible))

    od = Path(output_dir)
    od.mkdir(parents=True, exist_ok=True)

    plot_interactive_cost_surface(feasible, str(od))
    plot_interactive_policy_surface(feasible, str(od))

    logger.info("Interactive surfaces complete")


# ============================================================
# CLI
# ============================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="08 — Interactive 3D Pareto surfaces (Plotly)")
    defaults = Paths()
    p.add_argument("--input", default=str(defaults.input))
    p.add_argument("--output-dir", default=str(defaults.output_dir))
    add_common_args(p)
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    configure_logging(__name__, level=log_level_from_args(args))
    generate_interactive_surfaces(args.input, args.output_dir)


if __name__ == "__main__":
    main()
