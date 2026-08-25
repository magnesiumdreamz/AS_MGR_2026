#!/usr/bin/env python3
"""Test and visualize coordinated responses of declared gene sets.

Two engines are available. The default is ``rotation``.

``summary`` accepts one response value per gene.  It reports the median,
bootstrap confidence interval, a self-contained two-sided Wilcoxon signed-rank
test against zero, and a competitive Mann-Whitney comparison with genes outside
the set.  These tests are useful for descriptive response tables but are not a
replacement for replicate-aware rotation tests.

``rotation`` accepts a gene-by-sample log-expression matrix, a sample sheet,
and one or more contrasts.  It calls limma's fry or mroast in R, preserving the
replicate-level covariance structure.  The matrix must already be on an
appropriate continuous scale such as logCPM; raw-count normalization belongs in
``as-analyze-counts``.

Gene sets are supplied as GMT or a two-column membership table.  Results are
BH-adjusted within each contrast and rendered as a two-column or multi-column
bubble plot: color shows median response/direction, size shows set size, and by
default only FDR-significant results are filled.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest
from .statistics import adjust_pvalues


def read_table(path: str | Path) -> pd.DataFrame:
    sep = "\t" if str(path).lower().endswith((".tsv", ".txt", ".bed")) else ","
    return pd.read_csv(path, sep=sep)


def read_sets(config: dict[str, Any]) -> dict[str, set[str]]:
    path = Path(config["gene_sets"])
    if path.suffix.lower() == ".gmt":
        result: dict[str, set[str]] = {}
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                fields = line.rstrip("\n").split("\t")
                if len(fields) >= 3:
                    result[fields[0]] = set(fields[2:])
        return result
    table = read_table(path)
    set_col = str(config.get("set_column", "set"))
    gene_col = str(config.get("membership_gene_column", "gene"))
    if set_col not in table or gene_col not in table:
        raise ValueError(f"membership table requires {set_col!r} and {gene_col!r}")
    return {str(name): set(group[gene_col].dropna().astype(str)) for name, group in table.groupby(set_col)}


def summary_engine(config: dict[str, Any], sets: dict[str, set[str]]) -> pd.DataFrame:
    require_keys(config, ["input", "gene_column", "responses"], "summary engine")
    table = read_table(config["input"])
    gene_col = str(config["gene_column"])
    if table[gene_col].duplicated().any():
        raise ValueError("summary input must contain one row per gene")
    rng = np.random.default_rng(int(config.get("seed", 1)))
    iterations = int(config.get("bootstrap_iterations", 2000))
    minimum = int(config.get("minimum_genes", 5))
    rows = []
    for response in [str(x) for x in config["responses"]]:
        universe = table[[gene_col, response]].copy()
        universe[response] = pd.to_numeric(universe[response], errors="coerce")
        universe = universe.dropna()
        universe_genes = set(universe[gene_col].astype(str))
        for set_name, members in sets.items():
            keep = universe[gene_col].astype(str).isin(members)
            inside = universe.loc[keep, response].to_numpy(float)
            outside = universe.loc[~keep, response].to_numpy(float)
            if len(inside) < minimum or len(outside) < minimum:
                continue
            boot = np.array([np.median(rng.choice(inside, len(inside), replace=True))
                             for _ in range(iterations)])
            signed = wilcoxon(inside, alternative="two-sided", zero_method="wilcox")
            competitive = mannwhitneyu(inside, outside, alternative="two-sided")
            rows.append({"contrast": response, "gene_set": set_name, "n_genes": len(inside),
                         "median_response": np.median(inside),
                         "ci_low": np.quantile(boot, .025), "ci_high": np.quantile(boot, .975),
                         "self_contained_pvalue": signed.pvalue,
                         "competitive_pvalue": competitive.pvalue})
    result = pd.DataFrame(rows)
    for column in ["self_contained_pvalue", "competitive_pvalue"]:
        result[column.replace("pvalue", "fdr")] = result.groupby("contrast")[column].transform(
            lambda x: adjust_pvalues(x, "bh"))
    return result


def rotation_engine(config: dict[str, Any]) -> pd.DataFrame:
    require_keys(config, ["expression_matrix", "sample_sheet", "sample_column",
                          "condition_column", "contrasts"], "rotation engine")
    r_script = Path(__file__).with_name("r") / "gene_set_rotation.R"
    with tempfile.TemporaryDirectory(prefix="as_mgr_genesets_") as temporary:
        config_path = Path(temporary) / "config.yaml"
        import yaml
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
        output_path = Path(temporary) / "rotation.tsv"
        command = [str(config.get("rscript", "Rscript")), str(r_script), str(config_path), str(output_path)]
        completed = subprocess.run(command, text=True, capture_output=True)
        if completed.returncode:
            raise RuntimeError(f"rotation engine failed\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}")
        return pd.read_csv(output_path, sep="\t")


def plot_results(result: pd.DataFrame, config: dict[str, Any], output: Path) -> None:
    contrasts = [str(x) for x in config.get("plot_contrasts", pd.unique(result.contrast))]
    sets = [str(x) for x in config.get("plot_sets", pd.unique(result.gene_set))]
    response_col = "median_response" if "median_response" in result else "direction_score"
    fdr_col = str(config.get("significance_column",
                             "self_contained_fdr" if "self_contained_fdr" in result else "FDR"))
    sizes = result.n_genes if "n_genes" in result else result.NGenes
    maximum_size = max(float(sizes.max()), 1)
    apply_plot_style(float(config.get("font_size", 8)))
    fig, ax = plt.subplots(figsize=tuple(config.get("figsize", [3.6, 3.4])))
    lookup_x = {x: i for i, x in enumerate(contrasts)}
    lookup_y = {x: i for i, x in enumerate(sets[::-1])}
    vlim = float(config.get("color_limit", max(abs(result[response_col].min()), abs(result[response_col].max()), .1)))
    for _, row in result.iterrows():
        if row.contrast not in lookup_x or row.gene_set not in lookup_y: continue
        significant = float(row[fdr_col]) < float(config.get("fdr_threshold", .05))
        size_value = float(row.get("n_genes", row.get("NGenes", 1)))
        ax.scatter(lookup_x[row.contrast], lookup_y[row.gene_set],
                   s=18 + 120 * size_value / maximum_size,
                   c=[float(row[response_col])], cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                   edgecolors="#333333" if significant else "#AAAAAA",
                   linewidths=.7, alpha=1 if significant else .15)
    ax.set_xticks(range(len(contrasts)), contrasts)
    ax.set_yticks(range(len(sets)), sets[::-1])
    ax.set_xlim(-.6, len(contrasts)-.4); ax.set_ylim(-.6, len(sets)-.4)
    ax.tick_params(length=0); ax.grid(False)
    ax.set_title(str(config.get("title", "Gene-set responses")), fontweight="bold")
    fig.tight_layout(); fig.savefig(output, bbox_inches="tight"); plt.close(fig)


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["gene_sets", "output_prefix"], "configuration")
    sets = read_sets(config)
    engine = str(config.get("engine", "rotation"))
    result = summary_engine(config, sets) if engine == "summary" else rotation_engine(config)
    if engine not in {"summary", "rotation"}:
        raise ValueError("engine must be summary or rotation")
    prefix = Path(config["output_prefix"])
    table_path = ensure_parent(str(prefix) + ".results.tsv")
    plot_path = ensure_parent(str(prefix) + ".bubble.pdf")
    manifest_path = ensure_parent(str(prefix) + ".manifest.json")
    result.to_csv(table_path, sep="\t", index=False)
    plot_results(result, config, plot_path)
    inputs = [config["gene_sets"], config.get("input", config.get("expression_matrix"))]
    if config.get("sample_sheet"): inputs.append(config["sample_sheet"])
    write_manifest(manifest_path, command_name="as-analyze-gene-sets", config=config,
                   inputs=inputs, outputs=[table_path, plot_path])
    return [table_path, plot_path, manifest_path]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["gene_sets", "output_prefix"], "configuration")
        print_plan("as-analyze-gene-sets", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
