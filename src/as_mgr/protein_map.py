#!/usr/bin/env python3
"""Plot a protein domain map, disorder profile, and residue composition.

The command reads a single-record FASTA and optional per-residue disorder table.
Domains, deleted intervals, and substitutions are declared in YAML rather than
hard-coded.  Composition can be calculated for the full protein or a declared
interval and compared with the remaining sequence using a two-sided Fisher
exact test with BH correction.

Required fields: fasta, output_prefix.  Optional fields include protein_name,
domains [{start,end,label,color}], deletions, substitutions [{position,label}],
disorder {input,position_column,value_column}, composition_interval [start,end],
confidence {input,position_column,value_column} or a PDB input whose CA B-factor
stores pLDDT, highlight_residues, residue_colors, and sequence_block_size
(default 25).

Outputs are a vector PDF, a residue-level TSV, a composition-statistics TSV,
and a manifest.  Residue coordinates are one-based and inclusive.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest
from .statistics import adjust_pvalues


def read_fasta(path: str | Path) -> tuple[str, str]:
    header, pieces = None, []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header is not None: raise ValueError("FASTA must contain exactly one sequence")
            header = line[1:].strip()
        elif line.strip(): pieces.append(line.strip())
    sequence = "".join(pieces).upper()
    if not header or not sequence: raise ValueError("FASTA does not contain one named sequence")
    return header, sequence


def confidence_table(spec: dict[str, Any]) -> pd.DataFrame:
    """Read a two-column score table or CA-atom B factors from a PDB file."""
    path = Path(spec["input"])
    if path.suffix.lower() == ".pdb":
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith(("ATOM  ", "HETATM")) and line[12:16].strip() == "CA":
                try: rows.append({"position": int(line[22:26]), "confidence": float(line[60:66])})
                except ValueError: continue
        if not rows: raise ValueError("PDB contains no CA atoms with readable B factors")
        return pd.DataFrame(rows).drop_duplicates("position")
    sep = "\t" if str(path).lower().endswith((".tsv", ".txt")) else ","
    table = pd.read_csv(path, sep=sep)
    position = str(spec.get("position_column", "position")); value = str(spec.get("value_column", "confidence"))
    return table[[position, value]].rename(columns={position:"position", value:"confidence"})


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["fasta", "output_prefix"], "configuration")
    header, sequence = read_fasta(config["fasta"])
    length = len(sequence)
    residues = pd.DataFrame({"position": np.arange(1, length+1), "residue": list(sequence)})
    disorder_input = None
    if config.get("disorder"):
        dcfg = config["disorder"]; require_keys(dcfg,["input","position_column","value_column"],"disorder")
        disorder_input = dcfg["input"]
        sep = "\t" if str(disorder_input).lower().endswith((".tsv",".txt")) else ","
        d = pd.read_csv(disorder_input, sep=sep)
        d = d[[dcfg["position_column"], dcfg["value_column"]]].rename(
            columns={dcfg["position_column"]:"position", dcfg["value_column"]:"disorder"})
        residues = residues.merge(d, on="position", how="left", validate="one_to_one")
    else:
        residues["disorder"] = np.nan
    confidence_input = None
    if config.get("confidence"):
        confidence_input = config["confidence"]["input"]
        residues = residues.merge(confidence_table(config["confidence"]), on="position", how="left", validate="one_to_one")
    else:
        residues["confidence"] = np.nan

    interval = config.get("composition_interval", [1, length])
    left, right = int(interval[0]), int(interval[1])
    if not (1 <= left <= right <= length): raise ValueError("invalid composition_interval")
    selected = sequence[left-1:right]; background = sequence[:left-1] + sequence[right:]
    stats = []
    alphabet = list("ACDEFGHIKLMNPQRSTVWY")
    for aa in alphabet:
        a, b = selected.count(aa), len(selected)-selected.count(aa)
        c, d = background.count(aa), len(background)-background.count(aa)
        odds, p = fisher_exact([[a,b],[c,d]], alternative="two-sided") if background else (np.nan,np.nan)
        stats.append({"residue":aa,"selected_count":a,"selected_fraction":a/len(selected),
                      "background_count":c,"background_fraction":c/max(len(background),1),
                      "odds_ratio":odds,"pvalue":p})
    composition = pd.DataFrame(stats)
    composition["fdr"] = adjust_pvalues(composition.pvalue.fillna(1), "bh")

    apply_plot_style(float(config.get("font_size",8)))
    fig = plt.figure(figsize=tuple(config.get("figsize",[7.0,6.2])), constrained_layout=True)
    grid = fig.add_gridspec(4,1,height_ratios=[1.0,1.25,1.25,1.6],hspace=.62)
    ax_map, ax_disorder, ax_sequence, ax_comp = [fig.add_subplot(grid[i]) for i in range(4)]
    ax_map.plot([1,length],[0,0],color="#87939A",lw=7,solid_capstyle="round")
    for domain in config.get("domains",[]):
        ax_map.add_patch(plt.Rectangle((domain["start"],-.22), domain["end"]-domain["start"]+1,.44,
                                      color=domain.get("color","#5B8290"),ec="#333333",lw=.7))
        ax_map.text((domain["start"]+domain["end"])/2,0,str(domain["label"]),ha="center",va="center",fontsize=7)
    for deletion in config.get("deletions",[]):
        ax_map.plot([deletion["start"],deletion["end"]],[.38,.38],color="#B24C63",lw=4)
        ax_map.text((deletion["start"]+deletion["end"])/2,.55,str(deletion.get("label","deletion")),ha="center",fontsize=6.5)
    for mutation in config.get("substitutions",[]):
        position=float(mutation.get("position",(mutation.get("start",1)+mutation.get("end",1))/2))
        ax_map.plot([position,position],[-.38,-.22],color="#333333",lw=.8)
        ax_map.text(position,-.48,str(mutation.get("label","mutant")),ha="center",va="top",fontsize=6.5)
    ax_map.set_xlim(1,length); ax_map.set_ylim(-.8,.8); ax_map.axis("off")
    ax_map.set_title(str(config.get("protein_name",header)),fontweight="bold")

    ax_disorder.plot(residues.position,residues.disorder,color="#426F7E",lw=1.1)
    ax_disorder.axhline(float(config.get("disorder_threshold",.5)),color="#777",ls=":",lw=.8)
    ax_disorder.set(xlim=(1,length),ylim=(0,1),xlabel="Residue",ylabel="Disorder propensity")
    ax_disorder.spines[["top","right"]].set_visible(False)
    if residues["confidence"].notna().any():
        confidence_ax = ax_disorder.twinx()
        confidence_ax.plot(residues.position, residues.confidence, color="#B07A36", lw=1.0, alpha=.9)
        confidence_ax.set_ylim(0, 100); confidence_ax.set_ylabel("pLDDT", color="#8B632E")
        confidence_ax.tick_params(axis="y", colors="#8B632E")
        confidence_ax.spines["top"].set_visible(False)

    # The compact sequence diagram is split into fixed-size rows.  Darker
    # outlines and connectors preserve the chain at publication scale while
    # declared residues receive stable colors.
    block = int(config.get("sequence_block_size", 25))
    sequence_positions = np.arange(left, right+1)
    sequence_residues = list(selected)
    n_rows = int(np.ceil(len(sequence_positions)/block))
    ax_sequence.set_xlim(-1, block); ax_sequence.set_ylim(-.8, n_rows-.2)
    base_colors = config.get("residue_colors", {})
    highlighted=set(config.get("highlight_residues",[]))
    for index, (position, aa) in enumerate(zip(sequence_positions, sequence_residues)):
        row = n_rows - 1 - index // block; column = index % block
        if column and index > 0:
            ax_sequence.plot([column-1+.22,column-.22],[row,row],color="#7B858A",lw=1.0,zorder=1)
        face = base_colors.get(aa, "#8FAEBA") if (not highlighted or aa in highlighted) else "#AFC2C9"
        ax_sequence.scatter(column,row,s=95,facecolor=face,edgecolor="#4F5B60",linewidth=.8,zorder=2)
        ax_sequence.text(column,row,aa,ha="center",va="center",fontsize=5.8,color="white",fontweight="bold",zorder=3)
        if column == 0: ax_sequence.text(-.7,row,str(position),ha="right",va="center",fontsize=5.5,color="#555")
    ax_sequence.set_title(f"Sequence {left}–{right}",fontsize=8,fontweight="bold")
    ax_sequence.axis("off")

    colors = {aa:"#8CA9B4" for aa in alphabet}
    colors.update(config.get("residue_colors",{}))
    ax_comp.bar(np.arange(len(alphabet)),composition.selected_fraction,
                color=[colors[a] if (not highlighted or a in highlighted) else "#AABCC3" for a in alphabet],
                edgecolor="#333333",linewidth=.45)
    ax_comp.set_xticks(range(len(alphabet)),alphabet); ax_comp.set_ylabel("Fraction in selected interval")
    ax_comp.set_xlabel("Amino acid"); ax_comp.spines[["top","right"]].set_visible(False)

    prefix=Path(config["output_prefix"]); plot=ensure_parent(str(prefix)+".pdf")
    residue_path=ensure_parent(str(prefix)+".residues.tsv"); stats_path=ensure_parent(str(prefix)+".composition.tsv")
    manifest=ensure_parent(str(prefix)+".manifest.json")
    fig.savefig(plot,bbox_inches="tight"); plt.close(fig)
    residues.to_csv(residue_path,sep="\t",index=False); composition.to_csv(stats_path,sep="\t",index=False)
    inputs=[config["fasta"]]+([disorder_input] if disorder_input else [])+([confidence_input] if confidence_input else [])
    write_manifest(manifest,command_name="as-plot-protein-map",config=config,inputs=inputs,outputs=[plot,residue_path,stats_path])
    return [plot,residue_path,stats_path,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["fasta","output_prefix"],"configuration"); print_plan("as-plot-protein-map",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
