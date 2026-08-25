#!/usr/bin/env python3
"""Plot aligned selected-feature heatmaps with independently scaled blocks.

This command covers compact gene-by-feature panels in which architecture,
model-derived scores, and observed responses must remain aligned by row.
Each YAML block declares columns, labels, a colormap, and color limits.  Values
may be shown as solid cells or circles.  Optional row annotations can encode
overlapping category membership; memberships are never collapsed to a single
category unless the input table itself does so.

Required fields: input, row_label, blocks, output.  A block requires title and
columns, and may specify labels, cmap, limits, display (cells or circles), and
width.  Optional order or order_by controls rows.  The command exports the
ordered table and a manifest beside the vector PDF.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["input","row_label","blocks","output"],"configuration")
    sep="\t" if str(config["input"]).lower().endswith((".tsv",".txt")) else ","
    table=pd.read_csv(config["input"],sep=sep)
    row_label=str(config["row_label"]); blocks=list(config["blocks"])
    needed=[row_label]+[str(c) for block in blocks for c in block["columns"]]
    missing=[c for c in needed if c not in table]
    if missing: raise ValueError(f"input is missing columns: {missing}")
    if table[row_label].duplicated().any(): raise ValueError("row labels must be unique")
    if config.get("order"):
        order=[str(x) for x in config["order"]]
        table=table.set_index(row_label).reindex(order).dropna(how="all").reset_index()
    elif config.get("order_by"):
        table=table.sort_values(str(config["order_by"]),ascending=bool(config.get("ascending",False)))

    widths=[float(block.get("width",len(block["columns"]))) for block in blocks]
    apply_plot_style(float(config.get("font_size",8)))
    fig,axes=plt.subplots(1,len(blocks),figsize=tuple(config.get("figsize",[1.05*sum(widths)+1.6,max(2.8,.24*len(table)+1.5)])),
                          gridspec_kw={"width_ratios":widths},squeeze=False)
    axes=axes[0]; images=[]
    for block_index,(ax,block) in enumerate(zip(axes,blocks)):
        values=table[[str(c) for c in block["columns"]]].apply(pd.to_numeric,errors="coerce").to_numpy(float)
        limits=block.get("limits")
        if limits: vmin,vmax=map(float,limits)
        else:
            maximum=max(float(np.nanquantile(np.abs(values),.98)),1e-9); vmin,vmax=-maximum,maximum
        cmap=str(block.get("cmap","RdBu_r")); display=str(block.get("display","cells"))
        if display=="cells":
            image=ax.imshow(values,aspect="auto",interpolation="nearest",cmap=cmap,vmin=vmin,vmax=vmax)
        elif display=="circles":
            norm=plt.Normalize(vmin,vmax); cm=plt.get_cmap(cmap)
            for i in range(values.shape[0]):
                for j in range(values.shape[1]):
                    if np.isfinite(values[i,j]): ax.scatter(j,i,s=float(block.get("circle_size",70)),color=cm(norm(values[i,j])),edgecolor="none")
            image=plt.cm.ScalarMappable(norm=norm,cmap=cm)
            ax.set_xlim(-.5,values.shape[1]-.5); ax.set_ylim(values.shape[0]-.5,-.5)
        else: raise ValueError("block display must be cells or circles")
        images.append(image)
        labels=block.get("labels",block["columns"])
        ax.set_xticks(range(len(labels)),labels,rotation=float(block.get("label_rotation",0)),ha="center")
        if block_index==0: ax.set_yticks(range(len(table)),table[row_label],fontstyle="italic")
        else: ax.set_yticks(range(len(table)),[])
        ax.set_title(str(block["title"]),fontweight="bold")
        ax.tick_params(length=0)
        colorbar=fig.colorbar(image,ax=ax,orientation=str(block.get("colorbar_orientation","horizontal")),fraction=.05,pad=.12)
        colorbar.set_label(str(block.get("colorbar_label","Value")),fontsize=6.5)
    fig.tight_layout(); output=ensure_parent(config["output"])
    fig.savefig(output,dpi=int(config.get("dpi",600)),bbox_inches="tight"); plt.close(fig)
    ordered=output.with_suffix(".ordered.tsv"); manifest=output.with_suffix(".manifest.json")
    table.to_csv(ordered,sep="\t",index=False)
    write_manifest(manifest,command_name="as-plot-feature-matrix",config=config,inputs=[config["input"]],outputs=[output,ordered])
    return [output,ordered,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["input","row_label","blocks","output"],"configuration"); print_plan("as-plot-feature-matrix",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
