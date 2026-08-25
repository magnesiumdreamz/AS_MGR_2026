#!/usr/bin/env python3
"""Summarize overlaps among two or three identifier sets.

Each set is declared as {label, input, id_column}; BED inputs may use a numeric
zero-based column index.  The command writes exact membership, intersection
counts, and a proportional Venn-style diagram.  For simple prevalence within a
single universe use ``as-plot-prevalence`` instead.
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def load_set(spec: dict[str, Any]) -> set[str]:
    require_keys(spec,["label","input","id_column"],"set")
    sep="\t" if str(spec["input"]).lower().endswith((".tsv",".txt",".bed")) else ","
    header=None if isinstance(spec["id_column"],int) else "infer"
    table=pd.read_csv(spec["input"],sep=sep,header=header,comment="#")
    column=spec["id_column"]
    return set(table[column].dropna().astype(str))


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["sets","output"],"configuration")
    specs=list(config["sets"])
    if len(specs) not in {2,3}: raise ValueError("exactly two or three sets are supported")
    sets={str(spec["label"]):load_set(spec) for spec in specs}; labels=list(sets)
    universe=sorted(set().union(*sets.values()))
    membership=pd.DataFrame({"id":universe,**{label:[x in sets[label] for x in universe] for label in labels}})
    rows=[]
    for size in range(1,len(labels)+1):
        for names in combinations(labels,size):
            value=set.intersection(*(sets[name] for name in names))
            rows.append({"sets":" & ".join(names),"n":len(value)})
    counts=pd.DataFrame(rows)
    apply_plot_style(float(config.get("font_size",8)))
    fig,ax=plt.subplots(figsize=tuple(config.get("figsize",[3.4,3.0])))
    centers=[(-.42,0),(.42,0)] if len(labels)==2 else [(-.38,.15),(.38,.15),(0,-.38)]
    colors=config.get("colors",["#4E8796","#B24C63","#8D79A8"])
    for index,(label,center) in enumerate(zip(labels,centers)):
        ax.add_patch(Circle(center,.67,facecolor=colors[index],edgecolor=colors[index],alpha=.32,lw=1.3))
        ax.text(center[0],center[1]+(.83 if index<2 else -.83),f"{label}\n(n={len(sets[label]):,})",ha="center",va="center")
    if len(labels)==2:
        ax.text(0,0,f"{len(sets[labels[0]] & sets[labels[1]]):,}",ha="center",va="center",fontweight="bold")
    else:
        ax.text(0,.02,f"{len(set.intersection(*sets.values())):,}",ha="center",va="center",fontweight="bold")
    ax.set_xlim(-1.25,1.25); ax.set_ylim(-1.2,1.2); ax.set_aspect("equal"); ax.axis("off")
    output=ensure_parent(config["output"]); fig.savefig(output,bbox_inches="tight"); plt.close(fig)
    membership_path=output.with_suffix(".membership.tsv"); counts_path=output.with_suffix(".counts.tsv"); manifest=output.with_suffix(".manifest.json")
    membership.to_csv(membership_path,sep="\t",index=False); counts.to_csv(counts_path,sep="\t",index=False)
    write_manifest(manifest,command_name="as-plot-overlap",config=config,inputs=[x["input"] for x in specs],outputs=[output,membership_path,counts_path])
    return [output,membership_path,counts_path,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["sets","output"],"configuration"); print_plan("as-plot-overlap",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
