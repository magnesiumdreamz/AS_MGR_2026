#!/usr/bin/env python3
"""Plot pairwise interaction maps and domain-level contribution summaries.

The input is a numeric matrix whose rows and columns represent positions in two
proteins or polymers.  Negative values may represent attraction and positive
values repulsion; ``attraction: negative`` converts negative entries to
positive contribution magnitudes for the summary.  An optional reference
matrix produces a difference map.

Required fields: input, output_prefix.  Optional fields: reference, row_start,
column_start, row_domains, column_domains, gaussian_sigma (default 5 matrix
cells), color_limits, difference_limits, attraction, and summary_axis.
Domain declarations use one-based inclusive start/end coordinates.

Outputs include the heatmap, smoothed matrix, difference matrix when requested,
and a domain-contribution table.  Smoothing is display-only; domain summaries
are calculated from the unsmoothed matrix unless explicitly requested.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def load_matrix(path: str | Path) -> np.ndarray:
    sep="\t" if str(path).lower().endswith((".tsv",".txt")) else ","
    table=pd.read_csv(path,sep=sep,header=None,comment="#")
    numeric=table.apply(pd.to_numeric,errors="coerce")
    # Remove a label row/column if conversion made it entirely missing.
    numeric=numeric.loc[~numeric.isna().all(axis=1),~numeric.isna().all(axis=0)]
    if numeric.isna().any().any(): raise ValueError("interaction matrix contains nonnumeric cells")
    return numeric.to_numpy(float)


def domain_summary(matrix: np.ndarray, config: dict[str, Any]) -> pd.DataFrame:
    row_start=int(config.get("row_start",1)); col_start=int(config.get("column_start",1))
    rows=config.get("row_domains",[{"start":row_start,"end":row_start+matrix.shape[0]-1,"label":"all rows"}])
    cols=config.get("column_domains",[{"start":col_start,"end":col_start+matrix.shape[1]-1,"label":"all columns"}])
    attraction=str(config.get("attraction","negative"))
    rows_out=[]
    for rd in rows:
        r0=max(0,int(rd["start"])-row_start); r1=min(matrix.shape[0],int(rd["end"])-row_start+1)
        for cd in cols:
            c0=max(0,int(cd["start"])-col_start); c1=min(matrix.shape[1],int(cd["end"])-col_start+1)
            block=matrix[r0:r1,c0:c1]
            contribution=np.maximum(-block,0).sum() if attraction=="negative" else np.maximum(block,0).sum()
            rows_out.append({"row_domain":rd["label"],"column_domain":cd["label"],
                             "n_cells":block.size,"mean_interaction":block.mean(),
                             "attractive_contribution":contribution})
    return pd.DataFrame(rows_out)


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["input","output_prefix"],"configuration")
    matrix=load_matrix(config["input"]); sigma=float(config.get("gaussian_sigma",5))
    shown=gaussian_filter(matrix,sigma=sigma) if sigma>0 else matrix.copy()
    reference=None; difference=None
    if config.get("reference"):
        reference=load_matrix(config["reference"])
        if reference.shape!=matrix.shape: raise ValueError("input and reference matrices must have identical shapes")
        difference=matrix-reference
    summary=domain_summary(matrix,config)

    columns=3 if difference is not None else 2
    apply_plot_style(float(config.get("font_size",8)))
    fig,axes=plt.subplots(1,columns,figsize=tuple(config.get("figsize",[3.1*columns,3.2])),squeeze=False)
    axes=axes[0]
    limits=config.get("color_limits")
    vmax=float(limits[1]) if limits else float(np.nanquantile(np.abs(shown),.99))
    vmin=float(limits[0]) if limits else -vmax
    image=axes[0].imshow(shown,aspect="auto",origin="lower",interpolation="bicubic",cmap="RdBu_r",vmin=vmin,vmax=vmax)
    axes[0].set(xlabel="Column-protein residue",ylabel="Row-protein residue",title=str(config.get("title","Interaction map")))
    fig.colorbar(image,ax=axes[0],fraction=.045,pad=.03,label="Interaction score")
    if difference is not None:
        displayed_delta=gaussian_filter(difference,sigma=sigma) if sigma>0 else difference
        dlim=config.get("difference_limits",[-1,1]); delta=axes[1].imshow(displayed_delta,aspect="auto",origin="lower",
                     interpolation="bicubic",cmap="PuOr_r",vmin=float(dlim[0]),vmax=float(dlim[1]))
        axes[1].set(xlabel="Column-protein residue",ylabel="",title=str(config.get("difference_title","Input minus reference")))
        fig.colorbar(delta,ax=axes[1],fraction=.045,pad=.03,label="Difference")
        summary_ax=axes[2]
    else: summary_ax=axes[1]
    pivot=summary.pivot(index="row_domain",columns="column_domain",values="attractive_contribution").fillna(0)
    bottom=np.zeros(len(pivot))
    palette=config.get("summary_colors",["#6F96A3","#B48695","#B89A58","#8E82A8"])
    for index,column in enumerate(pivot.columns):
        summary_ax.bar(np.arange(len(pivot)),pivot[column],bottom=bottom,label=column,
                       color=palette[index%len(palette)],edgecolor="#333",linewidth=.4)
        bottom+=pivot[column].to_numpy()
    summary_ax.set_xticks(range(len(pivot)),pivot.index,rotation=45,ha="right")
    summary_ax.set_ylabel("Attractive contribution"); summary_ax.legend(frameon=False,fontsize=6)
    summary_ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    prefix=Path(config["output_prefix"]); plot=ensure_parent(str(prefix)+".pdf")
    matrix_path=ensure_parent(str(prefix)+".smoothed.tsv"); summary_path=ensure_parent(str(prefix)+".domain_summary.tsv")
    manifest=ensure_parent(str(prefix)+".manifest.json")
    fig.savefig(plot,bbox_inches="tight"); plt.close(fig)
    pd.DataFrame(shown).to_csv(matrix_path,sep="\t",header=False,index=False)
    summary.to_csv(summary_path,sep="\t",index=False)
    outputs=[plot,matrix_path,summary_path]
    if difference is not None:
        delta_path=ensure_parent(str(prefix)+".difference.tsv"); pd.DataFrame(difference).to_csv(delta_path,sep="\t",header=False,index=False); outputs.append(delta_path)
    write_manifest(manifest,command_name="as-plot-interaction-map",config=config,
                   inputs=[config["input"]]+([config["reference"]] if config.get("reference") else []),outputs=outputs)
    return [*outputs,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["input","output_prefix"],"configuration"); print_plan("as-plot-interaction-map",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
