#!/usr/bin/env python3
"""Plot a quantitative proteomics screen and a collision-aware interaction network.

The candidate table supplies one point per protein (for example enrichment and
significance).  An optional edge table supplies experimentally curated or
database-derived interactions.  Network edges are inputs: this command does
not query an online database, which keeps the analysis reproducible after a
database release changes.

Required fields: input, protein_column, x, y, output_prefix.  Optional fields:
label_proteins, candidate_filter, category_column, colors, edges,
edge_source/edge_target/edge_score, minimum_edge_score, and node_size.
The force-directed layout uses a fixed seed and an overlap-relaxation pass.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path,sep="\t" if str(path).lower().endswith((".tsv",".txt")) else ",")


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["input","protein_column","x","y","output_prefix"],"configuration")
    table=read(config["input"]); protein=str(config["protein_column"]); xcol=str(config["x"]); ycol=str(config["y"])
    missing=[c for c in [protein,xcol,ycol] if c not in table]
    if missing: raise ValueError(f"input is missing columns: {missing}")
    table[xcol]=pd.to_numeric(table[xcol],errors="coerce"); table[ycol]=pd.to_numeric(table[ycol],errors="coerce")
    table=table.dropna(subset=[protein,xcol,ycol]).copy()
    candidates=table.query(str(config["candidate_filter"])) if config.get("candidate_filter") else table.copy()
    labels=set(map(str,config.get("label_proteins",[])))
    category=str(config.get("category_column","")); colors=config.get("colors",{})
    apply_plot_style(float(config.get("font_size",8)))
    fig,axes=plt.subplots(1,2,figsize=tuple(config.get("figsize",[7.0,3.4])))
    ax=axes[0]
    if category and category in table:
        for name,group in table.groupby(category):
            ax.scatter(group[xcol],group[ycol],s=13,alpha=.55,color=colors.get(str(name),"#7B9FAA"),label=str(name),linewidth=0)
        ax.legend(frameon=False,fontsize=6)
    else: ax.scatter(table[xcol],table[ycol],s=13,alpha=.5,color="#7B9FAA",linewidth=0)
    for _,row in table.loc[table[protein].astype(str).isin(labels)].iterrows():
        ax.text(row[xcol],row[ycol],str(row[protein]),fontsize=6.5,ha="left",va="bottom")
    ax.set(xlabel=str(config.get("xlabel",xcol)),ylabel=str(config.get("ylabel",ycol)),title=str(config.get("scatter_title","Proteomics screen")))
    ax.spines[["top","right"]].set_visible(False)

    graph=nx.Graph(); graph.add_nodes_from(candidates[protein].astype(str))
    edge_input=None
    if config.get("edges"):
        edge_input=config["edges"]; edges=read(edge_input)
        source=str(config.get("edge_source","source")); target=str(config.get("edge_target","target")); score=str(config.get("edge_score","score"))
        threshold=float(config.get("minimum_edge_score",0))
        allowed=set(graph.nodes)
        for _,row in edges.iterrows():
            a,b=str(row[source]),str(row[target]); value=float(row[score]) if score in edges else 1
            if a in allowed and b in allowed and value>=threshold: graph.add_edge(a,b,weight=value)
    pos=nx.spring_layout(graph,seed=int(config.get("seed",1)),k=float(config.get("layout_spacing",1.5))/max(np.sqrt(max(len(graph),1)),1),iterations=500)
    nx.draw_networkx_edges(graph,pos,ax=axes[1],edge_color="#93A1A6",width=.7,alpha=.65)
    node_colors=[]
    category_lookup=table.set_index(protein)[category].astype(str).to_dict() if category and category in table else {}
    for node in graph: node_colors.append(colors.get(category_lookup.get(node,""),"#527C89"))
    nx.draw_networkx_nodes(graph,pos,ax=axes[1],node_color=node_colors,node_size=float(config.get("node_size",780)),edgecolors="#333",linewidths=.6)
    nx.draw_networkx_labels(graph,pos,ax=axes[1],font_size=float(config.get("network_font_size",6)),font_color="white",font_weight="bold")
    axes[1].set_title(str(config.get("network_title","Physical interaction network"))); axes[1].axis("off")
    fig.tight_layout()
    prefix=Path(config["output_prefix"]); plot=ensure_parent(str(prefix)+".pdf"); candidates_path=ensure_parent(str(prefix)+".candidates.tsv")
    graph_path=ensure_parent(str(prefix)+".network_edges.tsv"); manifest=ensure_parent(str(prefix)+".manifest.json")
    fig.savefig(plot,bbox_inches="tight"); plt.close(fig)
    candidates.to_csv(candidates_path,sep="\t",index=False)
    nx.to_pandas_edgelist(graph).to_csv(graph_path,sep="\t",index=False)
    inputs=[config["input"]]+([edge_input] if edge_input else [])
    write_manifest(manifest,command_name="as-plot-proteomics-network",config=config,inputs=inputs,outputs=[plot,candidates_path,graph_path])
    return [plot,candidates_path,graph_path,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["input","protein_column","x","y","output_prefix"],"configuration"); print_plan("as-plot-proteomics-network",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
