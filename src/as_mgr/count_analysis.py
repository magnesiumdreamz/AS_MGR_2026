#!/usr/bin/env python3
"""Convert a featureCounts table into normalized counts and edgeR statistics.

This command covers a frequently hidden transition in genomics workflows:
featureCounts writes raw integer counts, whereas later plotting scripts often
consume a BED-like table containing normalized values, group averages, fold
changes, P values, and false-discovery rates.  Keeping that transition as a
named command prevents a precomputed "statistics BED" from becoming an
unexplained input.

Required YAML fields
--------------------
input: featureCounts output.  The first six columns are feature metadata and
  the remaining columns are raw sample counts unless `metadata_columns` says
  otherwise.
sample_sheet: TSV containing `count_column`, `sample_id`, and `group`.  The
  `count_column` strings must exactly match columns in `input`.
contrasts: list of mappings with `name`, `numerator`, and `denominator`; group
  names must occur in the sample sheet.
output_prefix: prefix used for all output files.

Important optional fields
-------------------------
normalization: TMM, TMMwsp, upperquartile, or none.  Default: TMMwsp.
input_scale: raw_counts (default) or pre_normalized_count_like. The latter is
  retained only for auditing legacy workflows, requires normalization `none`,
  and should not be treated as equivalent to a raw-count edgeR analysis.
filter: mapping with method `filter_by_expr`, `minimum_count`, or `none`.
  `filter_by_expr` delegates to edgeR and respects the sample groups.
  `minimum_count` additionally takes `min_count` and `min_samples`.
robust: use robust dispersion estimation and robust quasi-likelihood fitting.
  Default: true.
metadata_columns: number of leading non-count columns. Default: 6.

Outputs
-------
PREFIX.normalized_counts.tsv contains metadata and normalized CPM values.
PREFIX.group_means.tsv contains one normalized mean per declared group.
PREFIX.differential.tsv is a tidy table of edgeR quasi-likelihood contrasts.
PREFIX.analysis_table.tsv combines metadata, group means, and contrast fields.
PREFIX.normalization_factors.tsv records library and normalization factors.
PREFIX.filter_audit.tsv records how many features entered and passed filtering.
PREFIX.r_session.tsv records the R, edgeR, and YAML-package versions.
PREFIX.manifest.json records input hashes, configuration, and software context.

The statistical unit is one row of the count table.  This command assumes raw,
nonnegative integer counts and biological replicates represented by columns.
Raw counts are the recommended input. A legacy pre-normalized count-like mode
is available only when explicitly declared and is labeled in every audit.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any
import shutil
import subprocess

import pandas as pd

from .common import config_parser, load_yaml, print_plan, require_keys, write_manifest


SUFFIXES = [
    ".normalized_counts.tsv", ".group_means.tsv", ".differential.tsv",
    ".analysis_table.tsv", ".normalization_factors.tsv", ".filter_audit.tsv",
    ".r_session.tsv",
]


def validate(config: dict[str, Any]) -> None:
    """Validate paths and the sample-to-count-column mapping before R starts."""
    require_keys(config, ["input", "sample_sheet", "contrasts", "output_prefix"], "configuration")
    for key in ["input", "sample_sheet"]:
        if not Path(config[key]).is_file():
            raise FileNotFoundError(config[key])
    samples = pd.read_csv(config["sample_sheet"], sep="\t")
    required = {"count_column", "sample_id", "group"}
    if missing := required.difference(samples.columns):
        raise ValueError(f"sample_sheet is missing columns: {sorted(missing)}")
    if samples["sample_id"].duplicated().any():
        raise ValueError("sample_id values must be unique")
    if not config["contrasts"]:
        raise ValueError("contrasts must contain at least one comparison")
    groups = set(samples["group"].astype(str))
    for contrast in config["contrasts"]:
        require_keys(contrast, ["name", "numerator", "denominator"], "contrast")
        if contrast["numerator"] not in groups or contrast["denominator"] not in groups:
            raise ValueError(f"contrast refers to a group absent from sample_sheet: {contrast}")


def run(config: dict[str, Any], config_path: str | Path) -> list[Path]:
    """Run the packaged edgeR implementation and create a Python manifest."""
    validate(config)
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript is required; install R and Bioconductor edgeR")
    r_program = files("as_mgr").joinpath("r/featurecounts_edger.R")
    subprocess.run([rscript, str(r_program), str(Path(config_path).resolve())], check=True)
    prefix = Path(config["output_prefix"])
    outputs = [Path(str(prefix) + suffix) for suffix in SUFFIXES]
    missing = [str(path) for path in outputs if not path.is_file()]
    if missing:
        raise RuntimeError(f"edgeR command completed without expected outputs: {missing}")
    manifest = Path(str(prefix) + ".manifest.json")
    write_manifest(manifest, command_name="as-analyze-counts", config=config,
                   inputs=[config["input"], config["sample_sheet"]], outputs=outputs)
    return [*outputs, manifest]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    validate(config)
    if args.dry_run:
        print_plan("as-analyze-counts", config)
        return
    for output in run(config, args.config):
        print(output)


if __name__ == "__main__":
    main()
