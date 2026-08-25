#!/usr/bin/env python3
"""Join processed measurements and calculate an analysis-ready feature table.

Modeling scripts commonly receive a "master table" assembled from count
statistics, motif scores, peak calls, and bigWig summaries.  This command makes
that assembly explicit.  It validates join cardinality, retains stable IDs,
and supports a small set of transparent derived measurements.

Required YAML fields
--------------------
base: mapping with `table` and `id_columns`.
output: TSV path.

Optional `joins`
----------------
Each join declares:
table: CSV/TSV to add.
base_on / table_on: equally sized key-column lists.
columns: columns retained from the joined table in addition to its keys.
rename: optional old-to-new column mapping.
how: left or inner. Default: left.
validate: pandas cardinality such as one_to_one or many_to_one. This field is
  required so accidental row multiplication cannot pass silently.

Optional `derived`
------------------
Supported operations are `mean`, `sum`, `log2_ratio`, `log2p1`, `zscore`,
`product`, `two_means_class`, and `combine_labels`. Every item requires `name`;
source columns are declared explicitly. `two_means_class` implements a simple
one-dimensional strong/weak split and can be restricted with `where_column`
and `where_value` while assigning `else_label` outside that subset.
For log2_ratio, `numerator_columns` and `denominator_columns` are averaged
before log2((numerator+pseudocount)/(denominator+pseudocount)).

Optional `filters`
------------------
Filters are applied sequentially and exported in an audit table. Each has
`column`, `operator` (ge, gt, le, lt, eq, ne, in, not_in, iqr, or
central_fraction), and `value`. For `iqr`, value is the number of IQRs beyond
Q1/Q3 retained. For `central_fraction`, value is the retained fraction centered
between equal lower and upper quantiles.

Outputs
-------
output: complete analysis-ready TSV.
Optional bed_output writes declared chromosome/start/end/ID/group columns as a
headerless BED5 file for matrix generation.
OUTPUT_STEM.audit.tsv: row counts after every join/filter.
OUTPUT_STEM.manifest.json: configuration, hashes, and output paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read_table(path: str | Path) -> pd.DataFrame:
    separator = "\t" if str(path).lower().endswith((".tsv", ".txt", ".bed")) else ","
    return pd.read_csv(path, sep=separator, comment=None)


def require_columns(table: pd.DataFrame, columns: list[str], label: str) -> None:
    if missing := [column for column in columns if column not in table]:
        raise ValueError(f"{label} is missing columns: {missing}")


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["base", "output"], "configuration")
    require_keys(config["base"], ["table", "id_columns"], "base")
    data = read_table(config["base"]["table"])
    id_columns = list(config["base"]["id_columns"])
    require_columns(data, id_columns, "base table")
    if data.duplicated(id_columns).any():
        raise ValueError("base id_columns do not uniquely identify rows")
    inputs = [config["base"]["table"]]
    audit = [{"stage": "base", "rows": len(data), "columns": data.shape[1]}]

    # Merge one source at a time so a failed cardinality validation points to
    # the exact source that would otherwise duplicate or lose observations.
    for index, join in enumerate(config.get("joins", []), start=1):
        require_keys(join, ["table", "base_on", "table_on", "columns", "validate"], "join")
        right = read_table(join["table"])
        left_keys, right_keys = list(join["base_on"]), list(join["table_on"])
        if len(left_keys) != len(right_keys):
            raise ValueError("base_on and table_on must have equal lengths")
        require_columns(data, left_keys, f"left side of join {index}")
        require_columns(right, [*right_keys, *join["columns"]], f"right side of join {index}")
        right = right[[*right_keys, *join["columns"]]].rename(columns=join.get("rename", {}))
        # Keys may also be renamed; right_on must reference their new names.
        renamed_right_keys = [join.get("rename", {}).get(key, key) for key in right_keys]
        data = data.merge(right, left_on=left_keys, right_on=renamed_right_keys,
                          how=str(join.get("how", "left")), validate=str(join["validate"]))
        for right_key in renamed_right_keys:
            if right_key not in left_keys and right_key in data:
                data = data.drop(columns=right_key)
        inputs.append(join["table"])
        audit.append({"stage": f"join_{index}", "rows": len(data), "columns": data.shape[1]})

    # Derived columns use only simple, visible arithmetic.  More specialized
    # biological calculations should be implemented as their own named stage.
    for item in config.get("derived", []):
        require_keys(item, ["name", "operation"], "derived item")
        name, operation = str(item["name"]), str(item["operation"])
        if operation in {"mean", "sum", "product"}:
            columns = list(item["columns"])
            require_columns(data, columns, f"derived {name}")
            numeric = data[columns].apply(pd.to_numeric, errors="coerce")
            if operation == "mean": data[name] = numeric.mean(axis=1)
            elif operation == "sum": data[name] = numeric.sum(axis=1)
            else: data[name] = numeric.prod(axis=1)
        elif operation == "log2_ratio":
            numerator = list(item["numerator_columns"]); denominator = list(item["denominator_columns"])
            require_columns(data, numerator + denominator, f"derived {name}")
            pseudocount = float(item.get("pseudocount", 1.0))
            top = data[numerator].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            bottom = data[denominator].apply(pd.to_numeric, errors="coerce").mean(axis=1)
            data[name] = np.log2((top + pseudocount) / (bottom + pseudocount))
        elif operation in {"log2p1", "zscore"}:
            source = str(item["source"])
            require_columns(data, [source], f"derived {name}")
            values = pd.to_numeric(data[source], errors="coerce")
            if operation == "log2p1":
                if (values.dropna() < 0).any(): raise ValueError(f"{name}: log2p1 requires nonnegative input")
                data[name] = np.log2(values + 1)
            else:
                sd = values.std(ddof=0)
                if not np.isfinite(sd) or sd == 0: raise ValueError(f"{name}: cannot z-score a constant column")
                data[name] = (values - values.mean()) / sd
        elif operation == "two_means_class":
            source = str(item["source"]); require_columns(data, [source], f"derived {name}")
            values = pd.to_numeric(data[source], errors="coerce")
            transformed = np.log2(values.clip(lower=0) + 1) if item.get("transform", "log2p1") == "log2p1" else values
            selected = transformed.notna()
            if item.get("where_column") is not None:
                require_columns(data, [item["where_column"]], f"derived {name}")
                selected &= data[item["where_column"]] == item.get("where_value")
            selected_values = transformed[selected].to_numpy(float)
            if len(selected_values) < 2: raise ValueError(f"{name}: fewer than two values for two-means split")
            centers = np.quantile(selected_values, [0.25, 0.75])
            for _ in range(100):
                membership = np.argmin(abs(selected_values[:, None] - centers[None, :]), axis=1)
                updated = np.asarray([selected_values[membership == cluster].mean()
                                      if np.any(membership == cluster) else centers[cluster] for cluster in range(2)])
                if np.allclose(updated, centers): break
                centers = updated
            labels = np.full(len(data), str(item.get("else_label", "not_selected")), dtype=object)
            labels[np.flatnonzero(selected)] = np.where(
                membership == int(np.argmax(centers)), str(item.get("high_label", "strong")),
                str(item.get("low_label", "weak")))
            data[name] = labels
        elif operation == "combine_labels":
            columns = list(item["columns"]); require_columns(data, columns, f"derived {name}")
            separator = str(item.get("separator", " / "))
            data[name] = data[columns].astype(str).agg(separator.join, axis=1)
        else:
            raise ValueError(f"unknown derived operation: {operation}")

    operators = {
        "ge": lambda x, y: x >= y, "gt": lambda x, y: x > y,
        "le": lambda x, y: x <= y, "lt": lambda x, y: x < y,
        "eq": lambda x, y: x == y, "ne": lambda x, y: x != y,
        "in": lambda x, y: x.isin(y), "not_in": lambda x, y: ~x.isin(y),
    }
    for index, item in enumerate(config.get("filters", []), start=1):
        require_keys(item, ["column", "operator", "value"], "filter")
        if item["operator"] not in {*operators, "iqr", "central_fraction"}:
            raise ValueError(f"unknown filter operator: {item['operator']}")
        require_columns(data, [item["column"]], f"filter {index}")
        column = data[item["column"]]
        if item["operator"] == "iqr":
            numeric = pd.to_numeric(column, errors="coerce"); q1, q3 = numeric.quantile([.25, .75])
            spread = q3 - q1; multiplier = float(item["value"])
            keep = numeric.between(q1 - multiplier * spread, q3 + multiplier * spread)
        elif item["operator"] == "central_fraction":
            fraction = float(item["value"])
            if not 0 < fraction <= 1: raise ValueError("central_fraction value must be in (0,1]")
            numeric = pd.to_numeric(column, errors="coerce"); tail = (1 - fraction) / 2
            low, high = numeric.quantile([tail, 1 - tail]); keep = numeric.between(low, high)
        else:
            keep = operators[item["operator"]](column, item["value"])
        data = data.loc[keep].copy()
        audit.append({"stage": f"filter_{index}", "rows": len(data), "columns": data.shape[1]})

    output = ensure_parent(config["output"])
    audit_path = output.with_suffix(".audit.tsv")
    manifest = output.with_suffix(".manifest.json")
    data.to_csv(output, sep="\t", index=False)
    pd.DataFrame(audit).to_csv(audit_path, sep="\t", index=False)
    outputs = [output, audit_path]
    if config.get("bed_output"):
        bed_columns = config.get("bed_columns", {})
        required_bed = [bed_columns.get(key) for key in ["chrom", "start", "end", "id", "group"]]
        if any(column is None for column in required_bed):
            raise ValueError("bed_columns must define chrom, start, end, id, and group")
        require_columns(data, required_bed, "BED output")
        bed_path = ensure_parent(config["bed_output"])
        data[required_bed].to_csv(bed_path, sep="\t", header=False, index=False)
        outputs.append(bed_path)
    write_manifest(manifest, command_name="as-build-feature-table", config=config,
                   inputs=inputs, outputs=outputs)
    return [*outputs, manifest]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["base", "output"], "configuration")
        print_plan("as-build-feature-table", config)
        return
    for path in run(config): print(path)


if __name__ == "__main__": main()
