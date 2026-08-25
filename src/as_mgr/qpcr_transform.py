#!/usr/bin/env python3
"""Transform raw qPCR Cq values into plot-ready biological measurements.

Plotting a qPCR CSV is not the same as processing raw Cq/Ct measurements. This
command makes the transformation explicit before the general distribution
plotter is used. It supports the two common calculations required by ChIP-qPCR
and RT-qPCR.

Required YAML fields
--------------------
input: CSV/TSV with one row per biological sample or technical measurement.
mode: percent_input or delta_delta_ct.
output: tidy TSV path.

percent_input mode
------------------
Requires `input_ct_column`, `ip_ct_column`, and `input_fraction`. For example,
an input_fraction of 0.01 means that 1% input chromatin was measured. The
calculation is:

adjusted input Ct = input Ct - log2(1 / input_fraction)
percent input = 100 * 2^(adjusted input Ct - IP Ct)

delta_delta_ct mode
-------------------
Requires `target_ct_column`, `reference_ct_column`, `group_column`, and
`calibrator_group`. The calculation is deltaCt = target-reference, followed by
deltaDeltaCt relative to the mean deltaCt of the calibrator group and relative
expression = 2^(-deltaDeltaCt).

Shared options
--------------
id_columns: columns retained in the output (sample, group, locus, etc.).
technical_replicate_columns: columns defining measurements that should be
  averaged after transformation. This aggregation is optional and explicit.

Outputs are the transformed TSV, a calculation audit TSV, and a provenance
manifest. Statistical tests and plots should use `as-plot-distributions`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t" if str(path).lower().endswith((".tsv", ".txt")) else ",")


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "mode", "output"], "configuration")
    data = read_table(config["input"])
    ids = list(config.get("id_columns", []))
    missing_ids = [column for column in ids if column not in data]
    if missing_ids: raise ValueError(f"id_columns absent from input: {missing_ids}")
    mode = str(config["mode"])
    if mode == "percent_input":
        require_keys(config, ["input_ct_column", "ip_ct_column", "input_fraction"], "percent_input")
        input_ct = pd.to_numeric(data[config["input_ct_column"]], errors="coerce")
        ip_ct = pd.to_numeric(data[config["ip_ct_column"]], errors="coerce")
        fraction = float(config["input_fraction"])
        if not 0 < fraction <= 1: raise ValueError("input_fraction must be in (0, 1]")
        adjusted = input_ct - np.log2(1 / fraction)
        result = data[ids].copy()
        result["adjusted_input_ct"] = adjusted
        result["percent_input"] = 100 * np.power(2.0, adjusted - ip_ct)
        value_column = "percent_input"
        detail = f"100*2^(input_ct-log2(1/{fraction})-ip_ct)"
    elif mode == "delta_delta_ct":
        require_keys(config, ["target_ct_column", "reference_ct_column",
                              "group_column", "calibrator_group"], "delta_delta_ct")
        target = pd.to_numeric(data[config["target_ct_column"]], errors="coerce")
        reference = pd.to_numeric(data[config["reference_ct_column"]], errors="coerce")
        delta = target - reference
        calibrator_mask = data[config["group_column"]].astype(str) == str(config["calibrator_group"])
        if not calibrator_mask.any(): raise ValueError("calibrator_group is absent from input")
        calibrator_mean = float(delta[calibrator_mask].mean())
        result = data[ids].copy()
        result["delta_ct"] = delta
        result["delta_delta_ct"] = delta - calibrator_mean
        result["relative_expression"] = np.power(2.0, -result["delta_delta_ct"])
        value_column = "relative_expression"
        detail = f"2^(-(deltaCt-{calibrator_mean:.8g}))"
    else:
        raise ValueError("mode must be percent_input or delta_delta_ct")

    # Technical replicates are averaged only when the user declares the columns
    # that identify one biological unit. Without this field all rows are kept.
    aggregate_columns = config.get("technical_replicate_columns")
    input_rows = len(result)
    if aggregate_columns:
        aggregate_columns = list(aggregate_columns)
        if missing := [column for column in aggregate_columns if column not in result]:
            raise ValueError(f"technical_replicate_columns absent from result: {missing}")
        numeric = [column for column in result.columns if column not in aggregate_columns]
        result = result.groupby(aggregate_columns, as_index=False, dropna=False)[numeric].mean()
    output = ensure_parent(config["output"])
    audit_path = output.with_suffix(".audit.tsv")
    manifest = output.with_suffix(".manifest.json")
    result.to_csv(output, sep="\t", index=False)
    pd.DataFrame([{"mode": mode, "formula": detail, "input_rows": input_rows,
                   "output_rows": len(result), "measurement_column": value_column}]).to_csv(
                       audit_path, sep="\t", index=False)
    write_manifest(manifest, command_name="as-transform-qpcr", config=config,
                   inputs=[config["input"]], outputs=[output, audit_path])
    return [output, audit_path, manifest]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["input", "mode", "output"], "configuration")
        print_plan("as-transform-qpcr", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
