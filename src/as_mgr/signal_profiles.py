#!/usr/bin/env python3
"""Plot robust average profiles from a matrix built by this toolkit.

Every row in a genomic matrix is a region, not a biological replicate. This
command therefore treats a profile as a descriptive spatial summary. It offers
transparent choices for reducing domination by a few extreme regions:

* mean: ordinary arithmetic mean;
* median: pointwise median;
* trimmed_mean: remove a declared fraction from both tails at every position;
* winsorized_mean: cap, rather than remove, both tails at every position.

Smoothing is applied only after the regional summary has been calculated.
Nothing in this command performs inferential testing.

Required YAML: matrix, output. Optional: groups, tracks, estimator,
tail_fraction, smoothing {method, window/sigma}, colors, y_limits, labels.
Defaults use a 5% two-sided winsorized mean followed by Gaussian smoothing
with sigma 2 bins.
Outputs: vector/raster figure, pointwise profile TSV, and run manifest.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import trim_mean

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def summarize(values: np.ndarray, estimator: str, tail: float) -> np.ndarray:
    """Reduce region rows to one pointwise profile using the declared method."""
    if estimator == "mean":
        return np.nanmean(values, axis=0)
    if estimator == "median":
        return np.nanmedian(values, axis=0)
    if estimator == "trimmed_mean":
        return np.asarray([trim_mean(column[np.isfinite(column)], tail) for column in values.T])
    if estimator == "winsorized_mean":
        result = []
        for column in values.T:
            finite = column[np.isfinite(column)]
            if not len(finite):
                result.append(np.nan)
                continue
            lower, upper = np.quantile(finite, [tail, 1 - tail])
            result.append(float(np.mean(np.clip(finite, lower, upper))))
        return np.asarray(result)
    raise ValueError("estimator must be mean, median, trimmed_mean, or winsorized_mean")


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["matrix", "output"], "configuration")
    source = np.load(config["matrix"], allow_pickle=False)
    values = source["values"]
    positions = source["positions_bp"]
    track_names = source["track_names"].astype(str)
    groups = source["groups"].astype(str)
    requested_groups = [str(value) for value in config.get("groups", pd.unique(groups))]
    requested_tracks = [str(value) for value in config.get("tracks", track_names)]
    estimator = str(config.get("estimator", "winsorized_mean"))
    tail = float(config.get("tail_fraction", 0.05))
    if not 0 <= tail < 0.5:
        raise ValueError("tail_fraction must be at least 0 and less than 0.5")

    apply_plot_style(float(config.get("font_size", 8)))
    fig, axes = plt.subplots(
        len(requested_groups), 1,
        figsize=tuple(config.get("figsize", [3.6, 2.6 * len(requested_groups)])),
        squeeze=False,
    )
    colors = config.get("colors", {})
    labels = config.get("labels", {})
    rows = []
    for group_index, group in enumerate(requested_groups):
        ax = axes[group_index, 0]
        region_mask = groups == group
        if not region_mask.any():
            raise ValueError(f"requested group is absent: {group}")
        for track_index, track in enumerate(requested_tracks):
            matches = np.flatnonzero(track_names == track)
            if len(matches) != 1:
                raise ValueError(f"track must match exactly once: {track}")
            profile = summarize(values[region_mask, matches[0], :], estimator, tail)
            smoothing = config.get("smoothing", {})
            method = smoothing.get("method", "gaussian")
            if method == "gaussian":
                profile = gaussian_filter1d(profile, float(smoothing.get("sigma", 2)))
            elif method == "moving":
                window = int(smoothing.get("window", 3))
                profile = np.convolve(profile, np.ones(window) / window, mode="same")
            elif method != "none":
                raise ValueError("smoothing method must be none, gaussian, or moving")
            ax.plot(positions, profile, label=str(labels.get(track, track)),
                    color=colors.get(track), linewidth=float(config.get("line_width", 1.4)))
            rows.extend(
                {"group": group, "track": track, "position_bp": x, "profile": y}
                for x, y in zip(positions, profile)
            )
        ax.axvline(0, color="#777777", linestyle=":", linewidth=0.7)
        ax.set_title(str(labels.get(group, group)), fontweight="bold")
        ax.set_xlabel(str(config.get("xlabel", "Distance from anchor (bp)")))
        ax.set_ylabel(str(config.get("ylabel", "Signal")))
        if "y_limits" in config:
            ax.set_ylim(*map(float, config["y_limits"]))
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    figure_path = ensure_parent(config["output"])
    table_path = figure_path.with_suffix(".profiles.tsv")
    manifest_path = figure_path.with_suffix(".manifest.json")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=int(config.get("dpi", 600)), bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(table_path, sep="\t", index=False)
    write_manifest(manifest_path, command_name="as-plot-profiles", config=config,
                   inputs=[config["matrix"]], outputs=[figure_path, table_path])
    return [figure_path, table_path, manifest_path]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["matrix", "output"], "configuration")
        print_plan("as-plot-profiles", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
