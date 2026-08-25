#!/usr/bin/env python3
"""Calculate and plot weighted running-enrichment curves for ranked features.

Required fields: input, id_column, score_column, gene_sets, output_prefix.
The input contains one ranked unit per row (usually genes or enhancers). Gene
sets are GMT or a two-column membership table. Rows are sorted by score in
descending order. The weighted running statistic uses |score|^weight with
weight=1 by default.

Label permutations estimate a two-sided nominal P value and normalized
enrichment score (NES); BH correction is applied across displayed sets. This
is a pre-ranked diagnostic. For replicate-aware gene-program inference use
``as-analyze-gene-sets`` with the rotation engine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest
from .gene_sets import read_sets, read_table
from .statistics import adjust_pvalues


def curve(scores: np.ndarray, hits: np.ndarray, weight: float) -> np.ndarray:
    hit_weights=np.abs(scores[hits])**weight
    hit_denominator=hit_weights.sum()
    if hit_denominator<=0 or hits.sum()==0 or (~hits).sum()==0: return np.full(len(scores),np.nan)
    increments=np.where(hits,(np.abs(scores)**weight)/hit_denominator,-1/(~hits).sum())
    return np.cumsum(increments)


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["input","id_column","score_column","gene_sets","output_prefix"],"configuration")
    table=read_table(config["input"]); identifier=str(config["id_column"]); score_col=str(config["score_column"])
    table[score_col]=pd.to_numeric(table[score_col],errors="coerce"); table=table.dropna(subset=[identifier,score_col])
    table=table.sort_values(score_col,ascending=False).drop_duplicates(identifier).reset_index(drop=True)
    scores=table[score_col].to_numpy(float); ids=table[identifier].astype(str).to_numpy()
    sets=read_sets(config); names=[str(x) for x in config.get("plot_sets",sets)]
    iterations=int(config.get("permutations",1000)); seed=int(config.get("seed",1)); weight=float(config.get("weight",1))
    rng=np.random.default_rng(seed); rows=[]; plotted=[]
    for name in names:
        hits=np.isin(ids,list(sets[name])); running=curve(scores,hits,weight)
        if np.isnan(running).all(): continue
        peak_index=int(np.nanargmax(np.abs(running))); es=float(running[peak_index])
        null=[]
        for _ in range(iterations):
            permuted=np.zeros(len(hits),dtype=bool); permuted[rng.choice(len(hits),hits.sum(),replace=False)]=True
            c=curve(scores,permuted,weight); null.append(c[int(np.nanargmax(np.abs(c)))])
        null=np.asarray(null); same_sign=null[np.sign(null)==np.sign(es)]
        nes=es/np.mean(np.abs(same_sign)) if len(same_sign) else np.nan
        p=(1+np.sum(np.abs(null)>=abs(es)))/(iterations+1)
        rows.append({"gene_set":name,"n_members":int(hits.sum()),"enrichment_score":es,
                     "normalized_enrichment_score":nes,"pvalue":p,"peak_rank":peak_index+1})
        plotted.append((name,running,hits))
    stats=pd.DataFrame(rows); stats["fdr"]=adjust_pvalues(stats.pvalue,"bh")
    lookup=stats.set_index("gene_set")
    apply_plot_style(float(config.get("font_size",8)))
    fig,ax=plt.subplots(figsize=tuple(config.get("figsize",[4.2,2.8])))
    colors=config.get("colors",{}); defaults=["#B24C63","#356E7F","#7B6AA0","#B4832F"]
    for index,(name,running,hits) in enumerate(plotted):
        row=lookup.loc[name]; label=f"{name}  NES={row.normalized_enrichment_score:.2f}, FDR={row.fdr:.2g}"
        ax.plot(np.arange(1,len(running)+1),running,lw=1.4,color=colors.get(name,defaults[index%len(defaults)]),label=label)
    ax.axhline(0,color="#777",lw=.7); ax.set_xlabel("Ranked feature response"); ax.set_ylabel("Running enrichment score")
    ax.legend(frameon=False,fontsize=6.5,loc="upper left"); ax.spines[["top","right"]].set_visible(False)
    top=ax.get_ylim()[1]; bottom=ax.get_ylim()[0]; ax.set_ylim(bottom,top+(top-bottom)*.22)
    fig.tight_layout(); prefix=Path(config["output_prefix"]); plot=ensure_parent(str(prefix)+".pdf")
    stats_path=ensure_parent(str(prefix)+".statistics.tsv"); ranked_path=ensure_parent(str(prefix)+".ranked.tsv"); manifest=ensure_parent(str(prefix)+".manifest.json")
    fig.savefig(plot,bbox_inches="tight"); plt.close(fig); stats.to_csv(stats_path,sep="\t",index=False); table.to_csv(ranked_path,sep="\t",index=False)
    write_manifest(manifest,command_name="as-plot-running-enrichment",config=config,inputs=[config["input"],config["gene_sets"]],outputs=[plot,stats_path,ranked_path])
    return [plot,stats_path,ranked_path,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["input","id_column","score_column","gene_sets","output_prefix"],"configuration"); print_plan("as-plot-running-enrichment",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
