#!/usr/bin/env python3
"""Scale and combine bigWig tracks on a declared fixed genomic grid.

Normalized plots sometimes depend on a track that was silently multiplied by
a count-derived scale factor or averaged across replicates.  This command
records that operation and writes one reusable bigWig.  It is appropriate when
the requested output resolution is no finer than `bin_size_bp`; it does not
claim to preserve sub-bin structure from the source tracks.

Required YAML fields
--------------------
tracks: list of mappings with `name`, `bigwig`, and optional `scale` (default 1).
operation: mean (default) or sum after per-track scaling.
output: output bigWig path.
bin_size_bp: fixed output resolution. Default: 50 bp.

Optional fields
---------------
chrom_sizes: two-column chromosome-size file. If omitted, chromosome names and
  lengths shared by all input tracks are used.
missing: zero or ignore. `zero` treats absent signal as zero; `ignore` averages
  only tracks with finite signal in that bin.
chunk_bp: bases processed at once. Default: 5,000,000.

Outputs are the transformed bigWig, a bin-level summary TSV, and a provenance
manifest.  The summary reports chromosome, bin count, and mean output signal.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyBigWig

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def chromosome_sizes(config: dict[str, Any], readers: list[pyBigWig.pyBigWig]) -> list[tuple[str, int]]:
    """Use an explicit genome order or the common chromosome set of inputs."""
    if config.get("chrom_sizes"):
        table = pd.read_csv(config["chrom_sizes"], sep="\t", header=None, comment="#")
        return [(str(row[0]), int(row[1])) for row in table.itertuples(index=False, name=None)]
    first = readers[0].chroms()
    common = set(first)
    for reader in readers[1:]: common.intersection_update(reader.chroms())
    return [(chrom, int(first[chrom])) for chrom in first if chrom in common]


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["tracks", "output"], "configuration")
    if not config["tracks"]: raise ValueError("tracks must not be empty")
    for track in config["tracks"]:
        require_keys(track, ["name", "bigwig"], "track")
        if not Path(track["bigwig"]).is_file(): raise FileNotFoundError(track["bigwig"])
    operation = str(config.get("operation", "mean"))
    if operation not in {"mean", "sum"}: raise ValueError("operation must be mean or sum")
    bin_size = int(config.get("bin_size_bp", 50)); chunk_bp = int(config.get("chunk_bp", 5_000_000))
    if bin_size <= 0 or chunk_bp <= 0: raise ValueError("bin_size_bp and chunk_bp must be positive")
    missing = str(config.get("missing", "zero"))
    if missing not in {"zero", "ignore"}: raise ValueError("missing must be zero or ignore")

    readers = [pyBigWig.open(str(track["bigwig"])) for track in config["tracks"]]
    sizes = chromosome_sizes(config, readers)
    output = ensure_parent(config["output"])
    writer = pyBigWig.open(str(output), "w"); writer.addHeader(sizes)
    summary = []
    for chrom, chrom_size in sizes:
        chromosome_sum, chromosome_bins = 0.0, 0
        for chunk_start in range(0, chrom_size, chunk_bp):
            chunk_end = min(chrom_size, chunk_start + chunk_bp)
            starts = np.arange(chunk_start, chunk_end, bin_size, dtype=int)
            ends = np.minimum(starts + bin_size, chunk_end)
            track_values = []
            for reader, spec in zip(readers, config["tracks"]):
                if chrom not in reader.chroms():
                    values = np.full(len(starts), np.nan)
                else:
                    values = np.asarray([reader.stats(chrom, int(start), int(end), type="mean", exact=True)[0]
                                         for start, end in zip(starts, ends)], dtype=object)
                    values = np.asarray([np.nan if value is None else float(value) for value in values])
                track_values.append(values * float(spec.get("scale", 1.0)))
            matrix = np.vstack(track_values)
            if missing == "zero": matrix = np.nan_to_num(matrix, nan=0.0)
            combined = (np.nansum(matrix, axis=0) if operation == "sum"
                        else np.nanmean(matrix, axis=0))
            combined = np.nan_to_num(combined, nan=0.0)
            writer.addEntries([chrom] * len(starts), starts.tolist(), ends=ends.tolist(),
                              values=combined.astype(float).tolist())
            chromosome_sum += float(combined.sum()); chromosome_bins += len(combined)
        summary.append({"chrom": chrom, "bins": chromosome_bins,
                        "mean_output_signal": chromosome_sum / max(1, chromosome_bins)})
    writer.close()
    for reader in readers: reader.close()
    summary_path = output.with_suffix(".summary.tsv")
    manifest = output.with_suffix(".manifest.json")
    pd.DataFrame(summary).to_csv(summary_path, sep="\t", index=False)
    inputs = [track["bigwig"] for track in config["tracks"]]
    if config.get("chrom_sizes"): inputs.append(config["chrom_sizes"])
    write_manifest(manifest, command_name="as-transform-bigwigs", config=config,
                   inputs=inputs, outputs=[output, summary_path])
    return [output, summary_path, manifest]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["tracks", "output"], "configuration")
        print_plan("as-transform-bigwigs", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
