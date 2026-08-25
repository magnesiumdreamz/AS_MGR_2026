#!/usr/bin/env python3
"""Summarize categorical prevalence with bars or a pie/donut chart.

Required YAML: input, category_column, output. Optional: include_categories,
labels, colors, kind (horizontal_bar, vertical_bar, pie, donut), title, and
show_counts/show_percentages. The command makes no inferential claims; it saves
the exact category counts and fractions beside the figure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "category_column", "output"], "configuration")
    separator = "\t" if str(config["input"]).lower().endswith((".tsv", ".txt")) else ","
    table = pd.read_csv(config["input"], sep=separator)
    column = config["category_column"]
    if column not in table: raise ValueError(f"category column is absent: {column}")
    counts = table[column].astype(str).value_counts(sort=False)
    if "include_categories" in config:
        counts = counts.reindex([str(value) for value in config["include_categories"]], fill_value=0)
    summary = counts.rename("count").to_frame()
    summary["fraction"] = summary["count"] / summary["count"].sum()
    labels = config.get("labels", {}); names = [str(labels.get(value, value)) for value in summary.index]
    palette = config.get("colors", {}); colors = [palette.get(value, f"C{index}") for index, value in enumerate(summary.index)]
    apply_plot_style(float(config.get("font_size", 8)))
    fig, ax = plt.subplots(figsize=tuple(config.get("figsize", [3.2, 2.6])))
    kind = str(config.get("kind", "horizontal_bar"))
    if kind in {"pie", "donut"}:
        wedges, _ = ax.pie(summary["count"], colors=colors, startangle=90,
                           wedgeprops={"edgecolor": "#444444", "linewidth": 0.7,
                                       "width": 0.45 if kind == "donut" else 1.0})
        ax.legend(wedges, [f"{name}: {count:,} ({fraction:.1%})" for name, count, fraction in
                            zip(names, summary["count"], summary["fraction"])], frameon=False,
                  loc="lower center", bbox_to_anchor=(0.5, -0.15))
    elif kind == "horizontal_bar":
        bars = ax.barh(np.arange(len(summary)), summary["fraction"], color=colors)
        ax.set_yticks(np.arange(len(summary)), names); ax.set_xlabel("Fraction")
        for bar, count, fraction in zip(bars, summary["count"], summary["fraction"]):
            ax.text(bar.get_width(), bar.get_y() + bar.get_height()/2, f"  {count:,} ({fraction:.1%})", va="center")
    elif kind == "vertical_bar":
        bars = ax.bar(np.arange(len(summary)), summary["fraction"], color=colors)
        ax.set_xticks(np.arange(len(summary)), names); ax.set_ylabel("Fraction")
        for bar, count, fraction in zip(bars, summary["count"], summary["fraction"]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height(), f"{count:,}\n{fraction:.1%}", ha="center", va="bottom")
    else: raise ValueError("kind must be horizontal_bar, vertical_bar, pie, or donut")
    ax.set_title(str(config.get("title", "")), fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    output = ensure_parent(config["output"]); table_path = output.with_suffix(".counts.tsv"); manifest = output.with_suffix(".manifest.json")
    fig.tight_layout(); fig.savefig(output, dpi=int(config.get("dpi", 600)), bbox_inches="tight"); plt.close(fig)
    summary.reset_index(names="category").to_csv(table_path, sep="\t", index=False)
    write_manifest(manifest, command_name="as-plot-prevalence", config=config,
                   inputs=[config["input"]], outputs=[output, table_path])
    return [output, table_path, manifest]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run: require_keys(config, ["input", "category_column", "output"], "configuration"); print_plan("as-plot-prevalence", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
