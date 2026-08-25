#!/usr/bin/env python3
"""Plot aligned genomic heatmaps from one or more toolkit matrix files.

The YAML `assays` list defines each displayed column independently. This allows
different assays or conditions to use different anchors while retaining the
same stable region identifiers and row strata. Rows are never silently sorted.
If `order_by_group_summary` is supplied, entire groups are reordered by a
summary table, but row order within each group remains unchanged.

Required YAML fields: assays, output. Each assay requires matrix, track, label,
colormap, vmin, and vmax. Optional gamma applies a power normalization.
Gamma defaults to 0.18, smoothing to 0.75 bins, and interpolation to bicubic.
Optional summary_strip requires a table with region_id and value columns; the
strip displays one group median and uses its own declared scale and colormap.
Optional adaptive_binning on an assay retains fine central bins while replacing
flank bins with wider-window means. Optional order_groups_by reorders complete
groups by a declared summary value while preserving every row within a group.

Outputs: figure PDF/SVG/PNG, displayed row-order TSV, and JSON manifest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def load_assay(spec: dict[str, Any]) -> dict[str, Any]:
    require_keys(spec, ["matrix", "track", "label", "colormap", "vmin", "vmax"], "assay")
    source = np.load(spec["matrix"], allow_pickle=False)
    names = source["track_names"].astype(str)
    matches = np.flatnonzero(names == str(spec["track"]))
    if len(matches) != 1:
        raise ValueError(f"track must match exactly once in {spec['matrix']}: {spec['track']}")
    values = source["values"][:, matches[0], :]
    # Some assays need high resolution at the reference point but less noisy,
    # wider summaries in the flanks. Values remain on the original x grid so
    # heatmaps align exactly across assays; wider means are repeated across the
    # source bins that contributed to them.
    if spec.get("adaptive_binning"):
        adaptive = spec["adaptive_binning"]
        require_keys(adaptive, ["center_bins", "outer_bin_bp"], "adaptive_binning")
        positions = source["positions_bp"]
        source_bin_bp = float(np.median(np.diff(positions)))
        ratio = float(adaptive["outer_bin_bp"]) / source_bin_bp
        group_size = int(round(ratio))
        if group_size < 1 or not np.isclose(ratio, group_size):
            raise ValueError("outer_bin_bp must be an integer multiple of the source bin size")
        center_bins = int(adaptive["center_bins"])
        left_end = (values.shape[1] - center_bins) // 2
        right_start = left_end + center_bins
        rebinned = values.copy()
        end = left_end
        while end > 0:
            start = max(0, end - group_size)
            rebinned[:, start:end] = np.nanmean(values[:, start:end], axis=1, keepdims=True)
            end = start
        start = right_start
        while start < values.shape[1]:
            end = min(values.shape[1], start + group_size)
            rebinned[:, start:end] = np.nanmean(values[:, start:end], axis=1, keepdims=True)
            start = end
        values = rebinned
    sigma = spec.get("smooth_sigma", 0.75)
    if sigma is not None:
        values = gaussian_filter1d(values, float(sigma), axis=1)
    return {
        "spec": spec,
        "values": values,
        "positions": source["positions_bp"],
        "region_ids": source["region_ids"].astype(str),
        "groups": source["groups"].astype(str),
    }


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["assays", "output"], "configuration")
    assays = [load_assay(spec) for spec in config["assays"]]
    if not assays:
        raise ValueError("assays must not be empty")
    reference_ids = assays[0]["region_ids"]
    reference_groups = assays[0]["groups"]
    for assay in assays[1:]:
        if not np.array_equal(reference_ids, assay["region_ids"]):
            raise ValueError("all matrices must contain identical region IDs in identical order")
        if not np.array_equal(reference_groups, assay["groups"]):
            raise ValueError("all matrices must contain identical group labels")

    group_order = [str(value) for value in config.get("group_order", pd.unique(reference_groups))]
    ordering_input = None
    if config.get("order_groups_by"):
        ordering = config["order_groups_by"]
        require_keys(ordering, ["table", "region_id_column", "value_column"], "order_groups_by")
        separator = "\t" if str(ordering["table"]).lower().endswith((".tsv", ".txt")) else ","
        order_table = pd.read_csv(ordering["table"], sep=separator)
        score = order_table.set_index(ordering["region_id_column"])[ordering["value_column"]].reindex(reference_ids)
        if score.isna().any(): raise ValueError("order_groups_by table does not cover every region_id")
        statistic = str(ordering.get("statistic", "median"))
        if statistic not in {"median", "mean"}: raise ValueError("group-order statistic must be median or mean")
        group_scores = {group: float(getattr(np, "nan" + statistic)(score.to_numpy()[reference_groups == group]))
                        for group in group_order}
        group_order = sorted(group_order, key=group_scores.get,
                             reverse=bool(ordering.get("descending", True)))
        ordering_input = ordering["table"]
    indices = np.concatenate([np.flatnonzero(reference_groups == group) for group in group_order])
    if len(indices) != len(reference_ids):
        raise ValueError("group_order must include every group exactly once")
    labels = config.get("group_labels", {})

    apply_plot_style(float(config.get("font_size", 8)))
    extra = 1 if "summary_strip" in config else 0
    widths = [1] * len(assays) + ([0.18] if extra else [])
    fig, axes = plt.subplots(
        1, len(assays) + extra,
        figsize=tuple(config.get("figsize", [1.35 * len(assays) + 2.0, 5.0])),
        gridspec_kw={"width_ratios": widths, "wspace": 0.12},
        squeeze=False,
    )
    boundaries = np.cumsum([np.sum(reference_groups == group) for group in group_order])
    for column, assay in enumerate(assays):
        ax = axes[0, column]
        spec = assay["spec"]
        gamma = float(spec.get("gamma", 0.18))
        norm = colors.PowerNorm(gamma=gamma, vmin=float(spec["vmin"]), vmax=float(spec["vmax"]), clip=True)
        image = ax.imshow(
            assay["values"][indices], aspect="auto", interpolation=str(spec.get("interpolation", "bicubic")),
            cmap=str(spec["colormap"]), norm=norm, rasterized=True,
            extent=(assay["positions"][0], assay["positions"][-1], len(indices), 0),
        )
        for boundary in boundaries[:-1]:
            ax.axhline(boundary, color="white", linewidth=0.6)
        ax.set_title(str(spec["label"]), fontweight="bold")
        ax.set_xlabel(str(spec.get("xlabel", "Distance (bp)")))
        ax.set_yticks([])
        # Leave enough space between the distance label and color scale.  This
        # matters especially for compact, publication-width heatmaps.
        colorbar = fig.colorbar(image, ax=ax, orientation="horizontal", fraction=0.04, pad=0.13)
        colorbar.set_ticks([float(spec["vmin"]), float(spec["vmax"])])
        if column == 0:
            starts = np.r_[0, boundaries[:-1]]
            centers = (starts + boundaries) / 2
            for center, group, count in zip(centers, group_order, np.diff(np.r_[0, boundaries])):
                ax.text(-0.08, 1 - center / len(indices), f"{labels.get(group, group)}\n(n={count:,})",
                        transform=ax.transAxes, ha="right", va="center", fontsize=6.5)

    inputs = [spec["matrix"] for spec in config["assays"]]
    if ordering_input is not None: inputs.append(ordering_input)
    if "summary_strip" in config:
        strip = config["summary_strip"]
        require_keys(strip, ["table", "region_id_column", "value_column", "vmin", "vmax", "colormap"], "summary_strip")
        separator = "\t" if str(strip["table"]).lower().endswith((".tsv", ".txt")) else ","
        table = pd.read_csv(strip["table"], sep=separator)
        values = table.set_index(strip["region_id_column"])[strip["value_column"]].reindex(reference_ids)
        if values.isna().any():
            raise ValueError("summary strip table does not cover every region_id")
        medians = {group: float(np.median(values.to_numpy()[reference_groups == group])) for group in group_order}
        display = np.concatenate([np.repeat(medians[group], np.sum(reference_groups == group)) for group in group_order])
        ax = axes[0, -1]
        norm = colors.Normalize(vmin=float(strip["vmin"]), vmax=float(strip["vmax"]), clip=True)
        image = ax.imshow(display[:, None], aspect="auto", interpolation="nearest", cmap=strip["colormap"], norm=norm)
        for boundary in boundaries[:-1]:
            ax.axhline(boundary, color="white", linewidth=0.6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(str(strip.get("label", "Summary")), fontsize=7)
        fig.colorbar(image, ax=ax, orientation="vertical", fraction=0.65, pad=0.25)
        inputs.append(strip["table"])

    figure_path = ensure_parent(config["output"])
    order_path = figure_path.with_suffix(".row_order.tsv")
    manifest_path = figure_path.with_suffix(".manifest.json")
    pd.DataFrame({"display_index": np.arange(len(indices)), "region_id": reference_ids[indices],
                  "group": reference_groups[indices]}).to_csv(order_path, sep="\t", index=False)
    fig.suptitle(str(config.get("title", "")), fontweight="bold")
    fig.subplots_adjust(left=float(config.get("left_margin", 0.27)), bottom=0.16, top=0.88, right=0.98)
    fig.savefig(figure_path, dpi=int(config.get("dpi", 600)), bbox_inches="tight")
    plt.close(fig)
    write_manifest(manifest_path, command_name="as-plot-heatmaps", config=config,
                   inputs=inputs, outputs=[figure_path, order_path])
    return [figure_path, order_path, manifest_path]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["assays", "output"], "configuration")
        print_plan("as-plot-heatmaps", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
