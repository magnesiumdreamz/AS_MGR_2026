#!/usr/bin/env python3
"""Create publication-ready violin, box, or replicate-level mean/SEM plots.

This is the general distribution-plot command for the toolkit. It accepts tidy
(long-form) data, where every row is one observation, or wide data, where every
selected column is a group. The same command can therefore display genomic
region distributions, qPCR biological replicates, or other numeric assays.

STATISTICAL DESIGN IS EXPLICIT
------------------------------
Comparisons are listed in YAML and each comparison specifies its test:

* wilcoxon: paired Wilcoxon signed-rank test. `pair_id` is required. Rows are
  aligned by identifier before testing. Effect = paired rank-biserial.
* mannwhitney: unpaired Mann-Whitney U test. Effect = unpaired rank-biserial.
* welch: unpaired Welch t test. Effect = standardized mean difference.

P values are adjusted together within the declared comparison family using BH,
Holm, or no correction. Plot-only trimming never changes statistical input.

REQUIRED YAML FIELDS
--------------------
input: CSV or TSV table.
output: PDF, SVG, or PNG path.
group_column and value_column for long data, OR wide_columns for wide data.

COMMON OPTIONAL FIELDS
----------------------
kind: violin, box, or mean_sem. Default: violin.
order: displayed group order.
labels: mapping from stored group values to displayed labels.
colors: mapping from group to edge color; faces are automatically lightened.
pair_id: identifier used only for paired comparisons.
comparisons: list of {first, second, test} mappings.
p_adjust: bh, holm, or none.
plot_filter: {lower_quantile, upper_quantile, remove_exact_zero}; plotting only.
y_limits: [minimum, maximum].

OUTPUTS
-------
The figure, a `*.statistics.tsv` table, and a JSON run manifest.
"""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Any

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest
from .statistics import adjust_pvalues, compare


def lighten(color: str, amount: float = 0.72) -> tuple[float, float, float]:
    """Create a light fill while keeping a darker, recognizable border."""
    red, green, blue = mcolors.to_rgb(color)
    hue, lightness, saturation = colorsys.rgb_to_hls(red, green, blue)
    return colorsys.hls_to_rgb(hue, 1 - amount * (1 - lightness), saturation)


def read_data(config: dict[str, Any]) -> pd.DataFrame:
    """Normalize long or wide input to group, value, and optional pair_id."""
    separator = "\t" if str(config["input"]).lower().endswith((".tsv", ".txt")) else ","
    table = pd.read_csv(config["input"], sep=separator)
    if "wide_columns" in config:
        columns = list(config["wide_columns"])
        missing = [column for column in columns if column not in table]
        if missing:
            raise ValueError(f"wide input is missing columns: {missing}")
        pair_source = config.get("pair_id")
        if pair_source and pair_source not in table:
            raise ValueError(f"pair_id column is absent: {pair_source}")
        normalized = table.melt(
            id_vars=[pair_source] if pair_source else [],
            value_vars=columns,
            var_name="group",
            value_name="value",
        )
        if pair_source:
            normalized = normalized.rename(columns={pair_source: "pair_id"})
    else:
        require_keys(config, ["group_column", "value_column"], "long-form data")
        selected = [config["group_column"], config["value_column"]]
        if config.get("pair_id"):
            selected.append(config["pair_id"])
        missing = [column for column in selected if column not in table]
        if missing:
            raise ValueError(f"input is missing columns: {missing}")
        rename = {config["group_column"]: "group", config["value_column"]: "value"}
        if config.get("pair_id"):
            rename[config["pair_id"]] = "pair_id"
        normalized = table[selected].rename(columns=rename)
    normalized["group"] = normalized["group"].astype(str)
    normalized["value"] = pd.to_numeric(normalized["value"], errors="coerce")
    scale = float(config.get("scale_values_by", 1.0))
    normalized["value"] *= scale
    return normalized


def paired_vectors(data: pd.DataFrame, first: str, second: str) -> tuple[np.ndarray, np.ndarray]:
    """Align two groups by pair_id and reject duplicated identifiers."""
    if "pair_id" not in data:
        raise ValueError("paired Wilcoxon comparison requires pair_id")
    subset = data.loc[data.group.isin([first, second]), ["pair_id", "group", "value"]]
    if subset.duplicated(["pair_id", "group"]).any():
        raise ValueError("pair_id must identify at most one value per group")
    wide = subset.pivot(index="pair_id", columns="group", values="value")
    if first not in wide or second not in wide:
        raise ValueError(f"paired comparison groups are absent: {first}, {second}")
    wide = wide[[first, second]].dropna()
    return wide[first].to_numpy(), wide[second].to_numpy()


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "output"], "configuration")
    data = read_data(config)
    order = [str(value) for value in config.get("order", pd.unique(data.group))]
    absent = [group for group in order if group not in set(data.group)]
    if absent:
        raise ValueError(f"ordered groups are absent from input: {absent}")

    statistic_rows: list[dict[str, Any]] = []
    for comparison in config.get("comparisons", []):
        require_keys(comparison, ["first", "second", "test"], "comparison")
        first, second, test = map(str, [comparison["first"], comparison["second"], comparison["test"]])
        if test == "wilcoxon":
            x, y = paired_vectors(data, first, second)
        else:
            x = data.loc[data.group == first, "value"].to_numpy()
            y = data.loc[data.group == second, "value"].to_numpy()
        statistic_rows.append({"first": first, "second": second, **compare(x, y, test)})
    statistics = pd.DataFrame(statistic_rows)
    if len(statistics):
        statistics["adjusted_pvalue"] = adjust_pvalues(
            statistics["pvalue"], str(config.get("p_adjust", "bh"))
        )

    apply_plot_style(float(config.get("font_size", 8)))
    figsize = tuple(config.get("figsize", [3.2, 3.0]))
    fig, ax = plt.subplots(figsize=figsize)
    rng = np.random.default_rng(int(config.get("seed", 1)))
    edge_colors = config.get("colors", {})
    default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    plot_filter = config.get("plot_filter", {})

    plotted: list[np.ndarray] = []
    for group in order:
        values = data.loc[data.group == group, "value"].dropna().to_numpy()
        display = values.copy()
        if plot_filter.get("remove_exact_zero", False):
            display = display[display != 0]
        if len(display) and ("lower_quantile" in plot_filter or "upper_quantile" in plot_filter):
            lower = float(plot_filter.get("lower_quantile", 0))
            upper = float(plot_filter.get("upper_quantile", 1))
            low_value, high_value = np.quantile(display, [lower, upper])
            display = display[(display >= low_value) & (display <= high_value)]
        plotted.append(display)

    positions = np.arange(len(order))
    kind = str(config.get("kind", "violin"))
    if kind == "violin":
        artists = ax.violinplot(plotted, positions=positions, widths=0.72, showextrema=False)
        for index, body in enumerate(artists["bodies"]):
            edge = edge_colors.get(order[index], default_colors[index % len(default_colors)])
            body.set_facecolor(lighten(edge))
            body.set_edgecolor(edge)
            body.set_linewidth(1.0)
            body.set_alpha(0.90)
    elif kind == "box":
        boxes = ax.boxplot(plotted, positions=positions, widths=0.62, patch_artist=True, showfliers=False)
        for index, box in enumerate(boxes["boxes"]):
            edge = edge_colors.get(order[index], default_colors[index % len(default_colors)])
            box.set_facecolor(lighten(edge))
            box.set_edgecolor(edge)
    elif kind != "mean_sem":
        raise ValueError("kind must be violin, box, or mean_sem")

    jitter = float(config.get("jitter", 0.075))
    for index, display in enumerate(plotted):
        edge = edge_colors.get(order[index], default_colors[index % len(default_colors)])
        x = rng.normal(index, jitter, len(display))
        ax.scatter(x, display, s=float(config.get("point_size", 9)), color=lighten(edge, 0.45),
                   edgecolor=edge, linewidth=0.35, alpha=0.65, zorder=3)
        if len(display):
            center = np.mean(display) if kind == "mean_sem" else np.median(display)
            ax.plot([index - 0.13, index + 0.13], [center, center], color="#222222", lw=1.1, zorder=5)
            if kind == "mean_sem" and len(display) > 1:
                sem = np.std(display, ddof=1) / np.sqrt(len(display))
                ax.errorbar(index, center, yerr=sem, color=edge, capsize=2.5, lw=1.1, zorder=4)

    labels = config.get("labels", {})
    ax.set_xticks(positions, [str(labels.get(group, group)) for group in order])
    ax.set_xlabel(str(config.get("xlabel", "")))
    ax.set_ylabel(str(config.get("ylabel", "Value")))
    ax.set_title(str(config.get("title", "")), fontweight="bold")
    if "y_limits" in config:
        ax.set_ylim(*map(float, config["y_limits"]))
    ax.spines[["top", "right"]].set_visible(False)

    # Significance brackets are derived from the same corrected p values saved
    # to the table. They are annotations, not a separate statistical analysis.
    if len(statistics) and bool(config.get("show_comparisons", True)):
        low, high = ax.get_ylim()
        step = 0.09 * (high - low)
        base = high + 0.04 * (high - low)
        lookup = {group: index for index, group in enumerate(order)}
        for level, row in statistics.iterrows():
            left, right = lookup[row["first"]], lookup[row["second"]]
            y = base + level * step
            ax.plot([left, left, right, right], [y - step * 0.15, y, y, y - step * 0.15], color="#222", lw=0.7)
            q = float(row["adjusted_pvalue"])
            label = f"q={q:.2e}" if config.get("p_adjust", "bh") != "none" else f"P={q:.2e}"
            ax.text((left + right) / 2, y + step * 0.08, label, ha="center", va="bottom", fontsize=6.5)
        ax.set_ylim(low, base + len(statistics) * step + step * 0.35)

    output = ensure_parent(config["output"])
    fig.tight_layout()
    fig.savefig(output, dpi=int(config.get("dpi", 600)), bbox_inches="tight")
    plt.close(fig)
    stats_path = output.with_suffix(".statistics.tsv")
    statistics.to_csv(stats_path, sep="\t", index=False)
    manifest = output.with_suffix(".manifest.json")
    write_manifest(manifest, command_name="as-plot-distributions", config=config,
                   inputs=[config["input"]], outputs=[output, stats_path])
    return [output, stats_path, manifest]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["input", "output"], "configuration")
        print_plan("as-plot-distributions", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
