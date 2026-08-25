#!/usr/bin/env python3
"""Plot a continuous association with Spearman statistics and uncertainty.

Required YAML: input, x, y, output. Optional: transform_x/transform_y
(none/log2p1/log1p), filters expressed as pandas-query strings, point styling,
axis limits, bootstrap_iterations, and seed.

The command reports Spearman rho, its standard two-sided P value, and a
percentile bootstrap confidence interval obtained by resampling complete rows.
The displayed trend is an HC3 OLS line with a mean-response confidence band;
it is included for visualization and is not substituted for Spearman inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def transform(values: pd.Series, method: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if method == "none": return numeric
    if (numeric.dropna() < 0).any(): raise ValueError(f"{method} requires nonnegative values")
    if method == "log2p1": return np.log2(numeric + 1)
    if method == "log1p": return np.log1p(numeric)
    raise ValueError(f"unknown transformation: {method}")


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "x", "y", "output"], "configuration")
    separator = "\t" if str(config["input"]).lower().endswith((".tsv", ".txt")) else ","
    table = pd.read_csv(config["input"], sep=separator)
    for query in config.get("filters", []):
        table = table.query(str(query)).copy()
    data = pd.DataFrame({
        "x": transform(table[config["x"]], str(config.get("transform_x", "none"))),
        "y": transform(table[config["y"]], str(config.get("transform_y", "none"))),
    }).replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 4: raise ValueError("at least four complete rows are required")
    correlation = spearmanr(data.x, data.y)
    rng = np.random.default_rng(int(config.get("seed", 1)))
    iterations = int(config.get("bootstrap_iterations", 2000))
    bootstrap = np.empty(iterations)
    for index in range(iterations):
        selection = rng.integers(0, len(data), len(data))
        bootstrap[index] = spearmanr(data.x.iloc[selection], data.y.iloc[selection]).statistic
    ci_low, ci_high = np.nanquantile(bootstrap, [0.025, 0.975])

    fit = sm.OLS(data.y, sm.add_constant(data.x)).fit(cov_type="HC3")
    grid = np.linspace(data.x.min(), data.x.max(), 250)
    prediction = fit.get_prediction(sm.add_constant(grid)).summary_frame()
    apply_plot_style(float(config.get("font_size", 8)))
    fig, ax = plt.subplots(figsize=tuple(config.get("figsize", [3.2, 2.8])))
    ax.scatter(data.x, data.y, s=float(config.get("point_size", 9)),
               color=str(config.get("point_color", "#7AA6B1")), alpha=float(config.get("point_alpha", 0.25)),
               linewidths=0)
    ax.plot(grid, prediction["mean"], color=str(config.get("line_color", "#9D3550")), lw=1.4)
    ax.fill_between(grid, prediction["mean_ci_lower"], prediction["mean_ci_upper"],
                    color=str(config.get("line_color", "#9D3550")), alpha=0.18, linewidth=0)
    ax.text(0.03, 0.97, f"Spearman rho = {correlation.statistic:.3f}\n"
            f"95% CI [{ci_low:.3f}, {ci_high:.3f}]\nP = {correlation.pvalue:.2e}\nn = {len(data):,}",
            transform=ax.transAxes, va="top", fontsize=7,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2})
    ax.set_xlabel(str(config.get("xlabel", config["x"])))
    ax.set_ylabel(str(config.get("ylabel", config["y"])))
    ax.set_title(str(config.get("title", "")), fontweight="bold")
    if "x_limits" in config: ax.set_xlim(*map(float, config["x_limits"]))
    if "y_limits" in config: ax.set_ylim(*map(float, config["y_limits"]))
    ax.spines[["top", "right"]].set_visible(False)
    output = ensure_parent(config["output"])
    stats_path = output.with_suffix(".statistics.tsv")
    manifest = output.with_suffix(".manifest.json")
    fig.tight_layout(); fig.savefig(output, dpi=int(config.get("dpi", 600)), bbox_inches="tight"); plt.close(fig)
    pd.DataFrame([{"n": len(data), "spearman_rho": correlation.statistic,
                   "pvalue": correlation.pvalue, "ci_low": ci_low, "ci_high": ci_high,
                   "ols_slope": fit.params["x"], "ols_hc3_pvalue": fit.pvalues["x"]}]).to_csv(
                       stats_path, sep="\t", index=False)
    write_manifest(manifest, command_name="as-plot-association", config=config,
                   inputs=[config["input"]], outputs=[output, stats_path])
    return [output, stats_path, manifest]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["input", "x", "y", "output"], "configuration")
        print_plan("as-plot-association", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
