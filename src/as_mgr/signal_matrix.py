#!/usr/bin/env python3
"""Quantify bigWig signal and build an auditable region-by-position matrix.

WHY THIS COMMAND EXISTS
-----------------------
Genomic heatmaps and profiles begin with the same operation: quantify one or
more continuous signal tracks around a list of genomic regions. Frequently the
original region center is only approximate. This command can therefore locate
the strongest (maximum) or weakest (minimum) rolling window near each original
center before performing final quantification.

The command uses pyBigWig directly. It does not require deepTools, and it saves
both the final numeric matrix and the exact per-region anchors. Each track may
be centered independently, which is important when biological conditions have
slightly displaced signal maxima or bidirectional-transcription minima.

REQUIRED YAML FIELDS
--------------------
regions: BED/TSV file. The first three columns must be chromosome, start, end.
tracks: list of mappings with `name` and `bigwig`.
output_prefix: prefix for .npz, .rows.tsv, .anchors.tsv, and .manifest.json.

IMPORTANT OPTIONAL FIELDS
-------------------------
region_name_column: zero-based column containing a stable region identifier.
group_column: zero-based column defining row strata. Default: one group.
anchor_mode: original, max, or min. Default: original.
search_radius_bp: distance searched on each side of the original center.
rolling_window_bp: width averaged while locating a maximum/minimum.
search_bin_bp: resolution used during the anchor search.
matrix_radius_bp: final distance quantified on each side of the selected anchor.
matrix_bin_bp: final heatmap/profile bin size.
missing_value: zero or nan.

OUTPUTS
-------
PREFIX.npz stores `values` (region x track x bin), `positions_bp`, and names.
PREFIX.rows.tsv stores region identity, original coordinates, and group.
PREFIX.anchors.tsv stores the independently selected anchor for every track.
PREFIX.summaries.tsv stores declared region-level window summaries used as
model predictors. By default it reports the full-window mean for every track.
PREFIX.manifest.json stores configuration, hashes, versions, and output paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read_regions(config: dict[str, Any]) -> pd.DataFrame:
    """Read BED-like rows without assuming manuscript-specific columns."""
    source = Path(config["regions"])
    table = pd.read_csv(source, sep="\t", comment="#", header=None)
    if table.shape[1] < 3:
        raise ValueError("regions must contain at least chromosome, start, and end")
    name_col = int(config.get("region_name_column", 3))
    group_col = config.get("group_column")
    result = pd.DataFrame(
        {
            "chrom": table.iloc[:, 0].astype(str),
            "start": pd.to_numeric(table.iloc[:, 1], errors="raise").astype(int),
            "end": pd.to_numeric(table.iloc[:, 2], errors="raise").astype(int),
        }
    )
    if name_col < table.shape[1]:
        result["region_id"] = table.iloc[:, name_col].astype(str)
    else:
        result["region_id"] = [f"region_{index + 1}" for index in range(len(table))]
    result["group"] = (
        table.iloc[:, int(group_col)].astype(str)
        if group_col is not None
        else "all_regions"
    )
    if result["region_id"].duplicated().any():
        raise ValueError("region identifiers must be unique")
    if (result["end"] <= result["start"]).any():
        raise ValueError("every region end must be greater than its start")
    result["original_center"] = ((result["start"] + result["end"]) // 2).astype(int)
    return result


def binned_signal(
    bw: pyBigWig.pyBigWig,
    chrom: str,
    start: int,
    end: int,
    bin_bp: int,
    missing: float,
) -> np.ndarray:
    """Return exact mean bigWig signal in consecutive half-open bins."""
    chrom_sizes = bw.chroms()
    n_bins = int(np.ceil((end - start) / bin_bp))
    values = np.full(n_bins, missing, dtype=float)
    if chrom not in chrom_sizes:
        return values
    for index in range(n_bins):
        bin_start = max(0, start + index * bin_bp)
        bin_end = min(chrom_sizes[chrom], start + (index + 1) * bin_bp)
        if bin_end <= bin_start:
            continue
        value = bw.stats(chrom, bin_start, bin_end, type="mean", exact=True)[0]
        if value is not None and np.isfinite(value):
            values[index] = float(value)
    return values


def rolling_anchor(values: np.ndarray, mode: str, window_bins: int) -> int:
    """Return the center-bin index of the best finite rolling-window mean."""
    if mode == "original":
        return len(values) // 2
    scores = np.full(len(values) - window_bins + 1, np.nan)
    for start in range(len(scores)):
        window = values[start : start + window_bins]
        if np.isfinite(window).any():
            scores[start] = np.nanmean(window)
    if not np.isfinite(scores).any():
        return len(values) // 2
    target = np.nanmax(scores) if mode == "max" else np.nanmin(scores)
    candidates = np.flatnonzero(np.isclose(scores, target, equal_nan=False))
    search_center = (len(values) - 1) / 2
    chosen = min(candidates, key=lambda value: abs((value + (window_bins - 1) / 2) - search_center))
    return int(round(chosen + (window_bins - 1) / 2))


def run(config: dict[str, Any]) -> list[Path]:
    """Execute matrix construction after configuration validation."""
    require_keys(config, ["regions", "tracks", "output_prefix"], "configuration")
    if not isinstance(config["tracks"], list) or not config["tracks"]:
        raise ValueError("tracks must be a non-empty list")
    for track in config["tracks"]:
        require_keys(track, ["name", "bigwig"], "track")
        if not Path(track["bigwig"]).is_file():
            raise FileNotFoundError(track["bigwig"])
    regions = read_regions(config)
    mode = str(config.get("anchor_mode", "original"))
    if mode not in {"original", "max", "min"}:
        raise ValueError("anchor_mode must be original, max, or min")
    search_radius = int(config.get("search_radius_bp", 250))
    rolling_bp = int(config.get("rolling_window_bp", 100))
    search_bin = int(config.get("search_bin_bp", 10))
    matrix_radius = int(config.get("matrix_radius_bp", 2000))
    matrix_bin = int(config.get("matrix_bin_bp", 50))
    if min(search_radius, rolling_bp, search_bin, matrix_radius, matrix_bin) <= 0:
        raise ValueError("all distances and bin sizes must be positive")
    missing = 0.0 if config.get("missing_value", "zero") == "zero" else np.nan

    n_bins = int(np.ceil((2 * matrix_radius) / matrix_bin))
    values = np.full((len(regions), len(config["tracks"]), n_bins), missing, dtype=float)
    anchor_rows: list[dict[str, Any]] = []
    track_names: list[str] = []
    for track_index, track in enumerate(config["tracks"]):
        track_names.append(str(track["name"]))
        with pyBigWig.open(str(track["bigwig"])) as bw:
            for region_index, row in enumerate(regions.itertuples(index=False)):
                center = int(row.original_center)
                search_values = binned_signal(
                    bw, row.chrom, center - search_radius, center + search_radius,
                    search_bin, missing,
                )
                window_bins = max(1, int(round(rolling_bp / search_bin)))
                anchor_bin = rolling_anchor(search_values, mode, window_bins)
                anchor = int(round(center - search_radius + (anchor_bin + 0.5) * search_bin))
                values[region_index, track_index] = binned_signal(
                    bw, row.chrom, anchor - matrix_radius, anchor + matrix_radius,
                    matrix_bin, missing,
                )[:n_bins]
                anchor_rows.append(
                    {
                        "region_id": row.region_id,
                        "track": track["name"],
                        "chrom": row.chrom,
                        "original_center": center,
                        "selected_anchor": anchor,
                        "offset_bp": anchor - center,
                        "anchor_mode": mode,
                    }
                )

    prefix = Path(config["output_prefix"])
    matrix_path = ensure_parent(str(prefix) + ".npz")
    rows_path = ensure_parent(str(prefix) + ".rows.tsv")
    anchors_path = ensure_parent(str(prefix) + ".anchors.tsv")
    manifest_path = ensure_parent(str(prefix) + ".manifest.json")
    positions = -matrix_radius + (np.arange(n_bins) + 0.5) * matrix_bin
    np.savez_compressed(
        matrix_path,
        values=values,
        positions_bp=positions,
        track_names=np.asarray(track_names, dtype=str),
        region_ids=regions["region_id"].to_numpy(dtype=str),
        groups=regions["group"].to_numpy(dtype=str),
    )
    regions.to_csv(rows_path, sep="\t", index=False)
    pd.DataFrame(anchor_rows).to_csv(anchors_path, sep="\t", index=False)
    # Export region-level values explicitly. This prevents a modeling script
    # from silently re-opening a bigWig and choosing a different window.
    summary_table = pd.DataFrame({"region_id": regions["region_id"]})
    summary_specs = config.get("summaries")
    if summary_specs is None:
        summary_specs = [{"name": f"{name}_full_window_mean", "track": name,
                          "statistic": "mean", "window_radius_bp": matrix_radius}
                         for name in track_names]
    for spec in summary_specs:
        require_keys(spec, ["name", "track", "statistic", "window_radius_bp"], "summary")
        if spec["track"] not in track_names: raise ValueError(f"summary track not found: {spec['track']}")
        radius = float(spec["window_radius_bp"])
        selected_bins = np.abs(positions) <= radius
        if not selected_bins.any(): raise ValueError(f"summary window contains no bins: {spec['name']}")
        block = values[:, track_names.index(spec["track"]), :][:, selected_bins]
        statistic = str(spec["statistic"])
        functions = {"mean": np.nanmean, "sum": np.nansum, "max": np.nanmax, "min": np.nanmin}
        if statistic not in functions: raise ValueError("summary statistic must be mean, sum, max, or min")
        summary_table[str(spec["name"])] = functions[statistic](block, axis=1)
    summaries_path = ensure_parent(str(prefix) + ".summaries.tsv")
    summary_table.to_csv(summaries_path, sep="\t", index=False)
    outputs = [matrix_path, rows_path, anchors_path, summaries_path, manifest_path]
    write_manifest(
        manifest_path,
        command_name="as-build-signal-matrix",
        config=config,
        inputs=[config["regions"], *[item["bigwig"] for item in config["tracks"]]],
        outputs=outputs[:-1],
    )
    return outputs


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["regions", "tracks", "output_prefix"], "configuration")
        print_plan("as-build-signal-matrix", config)
        return
    for output in run(config):
        print(output)


if __name__ == "__main__":
    main()
