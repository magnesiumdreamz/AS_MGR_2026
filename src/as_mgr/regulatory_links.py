#!/usr/bin/env python3
"""Join enhancer measurements to enhancer-gene links and aggregate by gene.

This command makes the enhancer-to-gene step explicit.  The link table must
contain an enhancer identifier, a gene identifier, and (optionally) a link
weight such as an experimentally derived enhancer contribution score.  A
separate enhancer table supplies one or more quantities to aggregate.

Required YAML fields
--------------------
links: link-table path.
enhancers: enhancer-measurement table path.
enhancer_id, gene_id: column names in the link table.
enhancer_table_id: matching identifier in the enhancer table.
values: enhancer-table columns to aggregate.
output_prefix: output filename prefix.

Common optional fields
----------------------
weight: link-weight column.  If omitted, every retained link receives weight 1.
method: weighted_mean (default), weighted_sum, unweighted_mean, or top_link.
minimum_weight: discard weaker links before aggregation.
enhancer_filter: pandas-query expression evaluated on the enhancer table.
gene_filter: pandas-query expression evaluated after aggregation.
normalize_weights_within_gene: default true for weighted_mean.

Outputs include the retained link-level table, a gene-level table, and an audit
with link counts, total weights, maximum weights, and effective link number.
The effective number is 1/sum(p_i^2), where p_i are within-gene link fractions.
It distinguishes one-dominant-enhancer genes from broadly distributed links.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read_table(path: str | Path) -> pd.DataFrame:
    """Read comma- or tab-delimited input without guessing biological fields."""
    sep = "\t" if str(path).lower().endswith((".tsv", ".txt", ".bed")) else ","
    return pd.read_csv(path, sep=sep)


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["links", "enhancers", "enhancer_id", "gene_id",
                          "enhancer_table_id", "values", "output_prefix"], "configuration")
    links = read_table(config["links"])
    enhancers = read_table(config["enhancers"])
    link_enhancer = str(config["enhancer_id"])
    gene = str(config["gene_id"])
    enhancer_key = str(config["enhancer_table_id"])
    values = [str(x) for x in config["values"]]
    weight_name = str(config.get("weight", "_unit_weight"))

    required_links = [link_enhancer, gene] + ([] if weight_name == "_unit_weight" else [weight_name])
    missing = [x for x in required_links if x not in links]
    missing += [x for x in [enhancer_key, *values] if x not in enhancers]
    if missing:
        raise ValueError(f"missing required columns: {sorted(set(missing))}")
    if links.duplicated([link_enhancer, gene]).any():
        raise ValueError("link table contains duplicate enhancer-gene pairs")
    if enhancers[enhancer_key].duplicated().any():
        raise ValueError("enhancer-table identifier must be unique")

    if config.get("enhancer_filter"):
        enhancers = enhancers.query(str(config["enhancer_filter"])).copy()
    if weight_name == "_unit_weight":
        links[weight_name] = 1.0
    links[weight_name] = pd.to_numeric(links[weight_name], errors="coerce")
    links = links.loc[links[weight_name].ge(float(config.get("minimum_weight", 0)))].copy()
    selected = enhancers[[enhancer_key, *values]].rename(columns={enhancer_key: link_enhancer})
    joined = links.merge(selected, on=link_enhancer, how="inner", validate="many_to_one")
    for value in values:
        joined[value] = pd.to_numeric(joined[value], errors="coerce")
    joined = joined.dropna(subset=[gene, weight_name, *values]).copy()
    if joined.empty:
        raise ValueError("no enhancer-gene links remain after joining and filtering")

    # Convert link scores to within-gene fractions.  The raw score is retained,
    # so both the input evidence and the normalized contribution are auditable.
    totals = joined.groupby(gene)[weight_name].transform("sum")
    joined["link_fraction"] = np.where(totals > 0, joined[weight_name] / totals, np.nan)
    joined = joined.dropna(subset=["link_fraction"])
    method = str(config.get("method", "weighted_mean"))
    rows: list[dict[str, Any]] = []
    for gene_value, group in joined.groupby(gene, sort=False):
        weights = group[weight_name].to_numpy(float)
        fractions = group["link_fraction"].to_numpy(float)
        row: dict[str, Any] = {
            gene: gene_value,
            "n_links": len(group),
            "total_link_weight": weights.sum(),
            "maximum_link_weight": weights.max(),
            "maximum_link_fraction": fractions.max(),
            "effective_link_number": 1.0 / np.square(fractions).sum(),
        }
        for value in values:
            x = group[value].to_numpy(float)
            if method == "weighted_mean":
                row[value] = np.average(x, weights=weights)
            elif method == "weighted_sum":
                row[value] = np.sum(x * weights)
            elif method == "unweighted_mean":
                row[value] = np.mean(x)
            elif method == "top_link":
                row[value] = x[int(np.argmax(weights))]
            else:
                raise ValueError("method must be weighted_mean, weighted_sum, unweighted_mean, or top_link")
        rows.append(row)
    genes = pd.DataFrame(rows)
    if config.get("gene_filter"):
        genes = genes.query(str(config["gene_filter"])).copy()

    prefix = Path(config["output_prefix"])
    links_path = ensure_parent(str(prefix) + ".retained_links.tsv")
    genes_path = ensure_parent(str(prefix) + ".gene_aggregates.tsv")
    audit_path = ensure_parent(str(prefix) + ".audit.tsv")
    manifest_path = ensure_parent(str(prefix) + ".manifest.json")
    joined.to_csv(links_path, sep="\t", index=False)
    genes.to_csv(genes_path, sep="\t", index=False)
    pd.DataFrame([{
        "input_links": len(links), "retained_links": len(joined),
        "retained_enhancers": joined[link_enhancer].nunique(),
        "retained_genes": genes[gene].nunique(), "aggregation_method": method,
    }]).to_csv(audit_path, sep="\t", index=False)
    outputs = [links_path, genes_path, audit_path]
    write_manifest(manifest_path, command_name="as-aggregate-regulatory-links", config=config,
                   inputs=[config["links"], config["enhancers"]], outputs=outputs)
    return [*outputs, manifest_path]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["links", "enhancers", "enhancer_id", "gene_id",
                              "enhancer_table_id", "values", "output_prefix"], "configuration")
        print_plan("as-aggregate-regulatory-links", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
