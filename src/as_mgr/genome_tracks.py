#!/usr/bin/env python3
"""Render compact, aligned bigWig browser tracks with genomic annotations.

The YAML declares genomic regions and tracks independently.  Tracks in the
same ``scale_group`` share an automatically calculated y maximum across all
displayed loci unless an explicit ``y_limits`` is supplied.  This prevents
condition-specific autoscaling from manufacturing visual differences.

Required fields: regions, tracks, output.  A region has chrom/start/end/label.
A track has path/label and may define color, scale_group, y_limits, bin_size,
smooth_method (rolling_median or gaussian), and smooth_bins.  Global defaults
use 50-bp bins and a three-bin rolling median, the most common compact browser
track treatment in the surveyed workflow.  Optional ``features`` accepts a BED
or GTF file and ``markers`` accepts labeled BED-like intervals.

The command exports the vector figure plus the exact binned values and resolved
y scales.  Smoothing changes display values only and never the source bigWig.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig
from scipy.ndimage import gaussian_filter1d, median_filter

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def binned_signal(path: str, chrom: str, start: int, end: int, bin_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Read average bigWig signal in stable fixed-width genomic bins."""
    edges = np.arange(start, end + bin_size, bin_size, dtype=int)
    edges[-1] = end
    values = []
    with pyBigWig.open(path) as bw:
        for left, right in zip(edges[:-1], edges[1:]):
            value = bw.stats(chrom, int(left), int(right), type="mean", exact=True)[0]
            values.append(0.0 if value is None or not np.isfinite(value) else float(value))
    centers = (edges[:-1] + edges[1:]) / 2
    return centers, np.asarray(values)


def smooth(values: np.ndarray, method: str, width: float) -> np.ndarray:
    if method == "none" or width <= 0: return values
    if method == "rolling_median": return median_filter(values, size=max(1, int(round(width))), mode="nearest")
    if method == "gaussian": return gaussian_filter1d(values, sigma=width, mode="nearest")
    raise ValueError("smooth_method must be none, rolling_median, or gaussian")


def read_features(path: str | None, regions: list[dict[str, Any]]) -> list[pd.DataFrame]:
    """Read BED-like annotations; GTF attributes may be supplied as the label."""
    if not path: return [pd.DataFrame() for _ in regions]
    table = pd.read_csv(path, sep="\t", comment="#", header=None)
    if table.shape[1] < 3: raise ValueError("features file requires at least three columns")
    table = table.rename(columns={0:"chrom", 1:"start", 2:"end"})
    table["label"] = table.iloc[:, 3].astype(str) if table.shape[1] > 3 else "feature"
    return [table.loc[(table.chrom == r["chrom"]) & (table.end >= r["start"]) &
                      (table.start <= r["end"])].copy() for r in regions]


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["regions", "tracks", "output"], "configuration")
    regions = list(config["regions"]); tracks = list(config["tracks"])
    if not regions or not tracks: raise ValueError("regions and tracks must not be empty")
    default_bin = int(config.get("bin_size", 50))
    default_method = str(config.get("smooth_method", "rolling_median"))
    default_width = float(config.get("smooth_bins", 3))
    records, arrays = [], {}
    for region_index, region in enumerate(regions):
        require_keys(region, ["chrom", "start", "end", "label"], "region")
        for track_index, track in enumerate(tracks):
            require_keys(track, ["path", "label"], "track")
            bin_size = int(track.get("bin_size", default_bin))
            x, raw = binned_signal(track["path"], str(region["chrom"]), int(region["start"]), int(region["end"]), bin_size)
            shown = smooth(raw, str(track.get("smooth_method", default_method)),
                           float(track.get("smooth_bins", default_width)))
            arrays[(region_index, track_index)] = (x, shown)
            records.extend({"region": region["label"], "track": track["label"],
                            "chrom": region["chrom"], "position": position,
                            "raw_signal": original, "display_signal": display}
                           for position, original, display in zip(x, raw, shown))

    # Resolve shared y scales from all members of a group and all loci.  A high
    # quantile avoids one isolated display spike flattening every other track.
    group_limits: dict[str, tuple[float, float]] = {}
    for track_index, track in enumerate(tracks):
        group = str(track.get("scale_group", track["label"]))
        if "y_limits" in track:
            group_limits[group] = tuple(map(float, track["y_limits"]))
        elif group not in group_limits:
            values = np.concatenate([arrays[(i, j)][1] for i in range(len(regions))
                                     for j, candidate in enumerate(tracks)
                                     if str(candidate.get("scale_group", candidate["label"])) == group])
            upper = float(np.quantile(values, float(config.get("auto_scale_quantile", .995))))
            group_limits[group] = (0.0, max(upper * 1.05, 1e-6))

    features = read_features(config.get("features"), regions)
    markers = read_features(config.get("markers"), regions)
    apply_plot_style(float(config.get("font_size", 8)))
    rows = len(tracks) + 1
    fig, axes = plt.subplots(rows, len(regions), squeeze=False,
                             figsize=tuple(config.get("figsize", [3.6*len(regions), 1.05*rows])),
                             gridspec_kw={"height_ratios": [1]*len(tracks)+[.55]})
    for region_index, region in enumerate(regions):
        for track_index, track in enumerate(tracks):
            ax = axes[track_index, region_index]
            x, values = arrays[(region_index, track_index)]
            color = str(track.get("color", "#356E7F"))
            ax.fill_between(x, values, color=color, alpha=.72, linewidth=0)
            ax.plot(x, values, color=color, lw=.65)
            group = str(track.get("scale_group", track["label"]))
            ax.set_ylim(*group_limits[group]); ax.set_xlim(region["start"], region["end"])
            ax.set_ylabel(str(track["label"]), rotation=0, ha="right", va="center", labelpad=18)
            ax.set_xticks([]); ax.spines[["top", "right", "bottom"]].set_visible(False)
            if track_index == 0: ax.set_title(str(region["label"]), fontweight="bold")
            for _, marker in markers[region_index].iterrows():
                ax.axvspan(marker.start, marker.end, color="#B4832F", alpha=.15, linewidth=0)
        annotation = axes[-1, region_index]
        annotation.set_xlim(region["start"], region["end"]); annotation.set_ylim(0, 1)
        for _, feature in features[region_index].iterrows():
            annotation.plot([feature.start, feature.end], [.58, .58], color="#333333", lw=2)
            annotation.text((feature.start+feature.end)/2, .18, feature.label,
                            ha="center", va="center", fontsize=6.5)
        for _, marker in markers[region_index].iterrows():
            annotation.plot([marker.start, marker.end], [.88, .88], color="#B4832F", lw=3)
            annotation.text((marker.start+marker.end)/2, .94, marker.label, ha="center", va="bottom", fontsize=6)
        annotation.set_yticks([]); annotation.ticklabel_format(style="plain", axis="x")
        annotation.set_xlabel(f"{region['chrom']} position (bp)")
        annotation.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    output = ensure_parent(config["output"]); fig.savefig(output, dpi=int(config.get("dpi", 600)), bbox_inches="tight"); plt.close(fig)
    values_path = output.with_suffix(".values.tsv"); scales_path = output.with_suffix(".scales.tsv")
    manifest = output.with_suffix(".manifest.json")
    pd.DataFrame(records).to_csv(values_path, sep="\t", index=False)
    pd.DataFrame([{"scale_group": k, "y_min": v[0], "y_max": v[1]} for k,v in group_limits.items()]).to_csv(scales_path, sep="\t", index=False)
    inputs = [t["path"] for t in tracks] + [x for x in [config.get("features"), config.get("markers")] if x]
    write_manifest(manifest, command_name="as-plot-genome-tracks", config=config, inputs=inputs,
                   outputs=[output, values_path, scales_path])
    return [output, values_path, scales_path, manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["regions","tracks","output"],"configuration"); print_plan("as-plot-genome-tracks",config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
