#!/usr/bin/env python3
"""Normalize region-by-sample signal and derive track scale factors.

This command is for already quantified bigWig/CUT&RUN/ChIP signal matrices,
not for raw sequencing counts.  Rows are regions and columns are samples.
Supported normalization methods are upper_quartile, TMM, TMMwsp, and none.
TMM methods call edgeR and therefore require nonnegative count-like values.

Optional filtering is used only to estimate scale factors; all input regions
are retained in the normalized output.  ``minimum_row_sum`` and
``minimum_nonzero_samples`` provide transparent low-signal filters.

An optional calibration target matrix fits target = slope * signal with zero
intercept independently for each sample.  Those slopes are multiplied by the
normalization factors.  This reproduces workflows where continuous display
signal is calibrated to an independently quantified region-count scale.

Required fields: input, id_columns, sample_columns, output_prefix.
Defaults: method TMMwsp, upper_quantile 0.75, minimum_row_sum 0,
minimum_nonzero_samples 1.  Outputs contain factors, normalized values,
replicate-group means when a sample sheet is supplied, and a filter audit.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path,sep="\t" if str(path).lower().endswith((".tsv",".txt",".bed")) else ",")


def edge_factors(values: pd.DataFrame, method: str, rscript: str) -> np.ndarray:
    helper=Path(__file__).with_name("r")/"signal_calibration.R"
    with tempfile.TemporaryDirectory(prefix="as_mgr_scale_") as tmp:
        inp=Path(tmp)/"matrix.tsv"; out=Path(tmp)/"factors.tsv"
        values.to_csv(inp,sep="\t",index=False)
        completed=subprocess.run([rscript,str(helper),str(inp),method,str(out)],capture_output=True,text=True)
        if completed.returncode: raise RuntimeError(f"edgeR normalization failed\n{completed.stdout}\n{completed.stderr}")
        return pd.read_csv(out,sep="\t")["scale_factor"].to_numpy(float)


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config,["input","id_columns","sample_columns","output_prefix"],"configuration")
    table=read(config["input"]); ids=[str(x) for x in config["id_columns"]]; samples=[str(x) for x in config["sample_columns"]]
    missing=[x for x in [*ids,*samples] if x not in table]
    if missing: raise ValueError(f"input is missing columns: {missing}")
    values=table[samples].apply(pd.to_numeric,errors="coerce").fillna(0)
    if (values<0).any().any(): raise ValueError("normalization input must be nonnegative")
    filter_mask=(values.sum(axis=1)>=float(config.get("minimum_row_sum",0))) & \
                ((values>0).sum(axis=1)>=int(config.get("minimum_nonzero_samples",1)))
    estimation=values.loc[filter_mask]
    if len(estimation)<10: raise ValueError("fewer than 10 rows remain for factor estimation")
    method=str(config.get("method","TMMwsp"))
    if method in {"TMM","TMMwsp"}:
        factors=edge_factors(estimation,method,str(config.get("rscript","Rscript")))
    elif method=="upper_quartile":
        q=float(config.get("upper_quantile",.75)); quantiles=estimation.replace(0,np.nan).quantile(q)
        target=float(np.exp(np.nanmean(np.log(quantiles))))
        factors=(target/quantiles).to_numpy(float)
    elif method=="none": factors=np.ones(len(samples))
    else: raise ValueError("method must be TMM, TMMwsp, upper_quartile, or none")

    calibration=np.ones(len(samples))
    target_input=config.get("calibration_target")
    if target_input:
        target=read(target_input)
        merged=table[[*ids,*samples]].merge(target[[*ids,*samples]],on=ids,suffixes=("_signal","_target"),validate="one_to_one")
        for index,sample in enumerate(samples):
            x=pd.to_numeric(merged[f"{sample}_signal"],errors="coerce").to_numpy(float)
            y=pd.to_numeric(merged[f"{sample}_target"],errors="coerce").to_numpy(float)
            keep=np.isfinite(x)&np.isfinite(y)&(x>0)
            calibration[index]=float(np.dot(x[keep],y[keep])/np.dot(x[keep],x[keep]))
    total_factors=factors*calibration
    normalized=table[ids].copy()
    for index,sample in enumerate(samples): normalized[sample]=values[sample]*total_factors[index]

    prefix=Path(config["output_prefix"]); normalized_path=ensure_parent(str(prefix)+".normalized.tsv")
    factor_path=ensure_parent(str(prefix)+".factors.tsv"); audit_path=ensure_parent(str(prefix)+".filter_audit.tsv")
    manifest=ensure_parent(str(prefix)+".manifest.json")
    normalized.to_csv(normalized_path,sep="\t",index=False)
    factor_table=pd.DataFrame({"sample":samples,"normalization_factor":factors,
                              "zero_intercept_calibration":calibration,"total_scale_factor":total_factors})
    factor_table.to_csv(factor_path,sep="\t",index=False)
    pd.DataFrame([{"input_regions":len(table),"factor_estimation_regions":int(filter_mask.sum()),
                   "minimum_row_sum":config.get("minimum_row_sum",0),
                   "minimum_nonzero_samples":config.get("minimum_nonzero_samples",1),"method":method}]).to_csv(audit_path,sep="\t",index=False)
    outputs=[normalized_path,factor_path,audit_path]
    if config.get("sample_sheet"):
        sheet=read(config["sample_sheet"]); sample_col=str(config.get("sample_column","sample")); group_col=str(config.get("group_column","group"))
        means=normalized[ids].copy()
        for group,part in sheet.groupby(group_col):
            group_samples=[x for x in part[sample_col].astype(str) if x in samples]
            means[str(group)]=normalized[group_samples].mean(axis=1)
        means_path=ensure_parent(str(prefix)+".group_means.tsv"); means.to_csv(means_path,sep="\t",index=False); outputs.append(means_path)
    inputs=[config["input"]]+([target_input] if target_input else [])+([config["sample_sheet"]] if config.get("sample_sheet") else [])
    write_manifest(manifest,command_name="as-calibrate-signal",config=config,inputs=inputs,outputs=outputs)
    return [*outputs,manifest]


def main() -> None:
    parser=config_parser(__doc__); args=parser.parse_args(); config=load_yaml(args.config)
    if args.dry_run:
        require_keys(config,["input","id_columns","sample_columns","output_prefix"],"configuration"); print_plan("as-calibrate-signal",config); return
    for p in run(config): print(p)


if __name__ == "__main__": main()
