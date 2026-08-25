#!/usr/bin/env python3
"""Run an adjusted motif/feature screen with nested elastic-net validation.

This command is designed for many correlated candidate predictors plus a small
set of adjustment covariates.  Covariates are kept unpenalized by residualizing
the outcome and every candidate predictor against them inside each training
fold.  Candidate predictors are then standardized using training data only.

Required YAML fields: input, outcome, predictors, output_prefix.
Optional fields: covariates, transformations, filters, folds (5), repeats (20),
inner_folds (5), l1_ratios, alphas, seed, labels, and plot_top_n.

The command exports (1) independent OLS/HC3 models, one candidate at a time
with the same covariates; (2) every outer-fold elastic-net coefficient and
performance value; (3) selection frequency and coefficient stability; and
(4) a full-data model selected by internal cross-validation.  A nonzero
elastic-net coefficient is a selection event, not a classical significance
test, so the independent HC3 results remain separate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV, LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest
from .linear_model import read_table, transform_column


def residualize(train_x: np.ndarray, test_x: np.ndarray, train_cov: np.ndarray,
                test_cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove covariate-predicted components using training coefficients only."""
    if train_cov.shape[1] == 0:
        return train_x.copy(), test_x.copy()
    model = LinearRegression().fit(train_cov, train_x)
    return train_x - model.predict(train_cov), test_x - model.predict(test_cov)


def transformed_frame(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str], list[str]]:
    table = read_table(config["input"])
    for query in config.get("filters", []):
        table = table.query(str(query)).copy()
    predictors = [str(x) for x in config["predictors"]]
    covariates = [str(x) for x in config.get("covariates", [])]
    required = [str(config["outcome"]), *predictors, *covariates]
    missing = [x for x in required if x not in table]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    frame = pd.DataFrame(index=table.index)
    frame["outcome"] = pd.to_numeric(table[config["outcome"]], errors="coerce")
    for column in [*covariates, *predictors]:
        method = str(config.get("transformations", {}).get(column, "none"))
        frame[column] = transform_column(table[column], method)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < max(30, len(covariates) + 5):
        raise ValueError("too few complete observations for repeated nested validation")
    return frame, predictors, covariates


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "outcome", "predictors", "output_prefix"], "configuration")
    frame, predictors, covariates = transformed_frame(config)
    y = frame["outcome"].to_numpy(float)
    x = frame[predictors].to_numpy(float)
    c = frame[covariates].to_numpy(float) if covariates else np.empty((len(frame), 0))

    # Independent adjusted regressions answer whether each candidate has a
    # monotonic linear contribution after the common baseline adjustments.
    independent = []
    for predictor in predictors:
        design_frame = frame[[*covariates, predictor]].copy()
        for column in design_frame:
            sd = design_frame[column].std(ddof=0)
            if sd > 0:
                design_frame[column] = (design_frame[column] - design_frame[column].mean()) / sd
        fit = sm.OLS(frame["outcome"], sm.add_constant(design_frame, has_constant="add")).fit(cov_type="HC3")
        ci = fit.conf_int().loc[predictor]
        independent.append({"predictor": predictor, "coefficient": fit.params[predictor],
                            "hc3_se": fit.bse[predictor], "pvalue": fit.pvalues[predictor],
                            "ci_low": ci.iloc[0], "ci_high": ci.iloc[1], "n": int(fit.nobs)})
    independent_table = pd.DataFrame(independent)

    folds = int(config.get("folds", 5))
    repeats = int(config.get("repeats", 20))
    inner_folds = int(config.get("inner_folds", 5))
    seed = int(config.get("seed", 1))
    l1_ratios = np.asarray(config.get("l1_ratios", [0.1, 0.5, 0.9, 1.0]), float)
    alphas = np.asarray(config.get("alphas", np.logspace(-4, 1, 80).tolist()), float)
    performance_rows, coefficient_rows = [], []
    splitter = RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=seed)
    for split, (train, test) in enumerate(splitter.split(x)):
        x_train, x_test = residualize(x[train], x[test], c[train], c[test])
        y_train, y_test = residualize(y[train, None], y[test, None], c[train], c[test])
        y_train, y_test = y_train.ravel(), y_test.ravel()
        scaler = StandardScaler().fit(x_train)
        x_train = scaler.transform(x_train)
        x_test = scaler.transform(x_test)
        model = ElasticNetCV(alphas=alphas, l1_ratio=l1_ratios, cv=inner_folds,
                             max_iter=50000, random_state=seed + split).fit(x_train, y_train)
        predicted = model.predict(x_test)
        performance_rows.append({"split": split, "heldout_r_squared": r2_score(y_test, predicted),
                                 "heldout_spearman": spearmanr(y_test, predicted).statistic,
                                 "alpha": model.alpha_, "l1_ratio": model.l1_ratio_,
                                 "n_train": len(train), "n_test": len(test)})
        coefficient_rows.extend({"split": split, "predictor": name, "coefficient": value,
                                 "selected": abs(value) > 1e-12}
                                for name, value in zip(predictors, model.coef_))
    coefficients = pd.DataFrame(coefficient_rows)
    stability = coefficients.groupby("predictor", sort=False).agg(
        selection_frequency=("selected", "mean"), median_coefficient=("coefficient", "median"),
        mean_coefficient=("coefficient", "mean"), coefficient_sd=("coefficient", "std")
    ).reset_index()

    # The full-data model is descriptive; performance claims come from the
    # outer folds above. Residualization and scaling still follow the same rule.
    x_resid, _ = residualize(x, x, c, c)
    y_resid, _ = residualize(y[:, None], y[:, None], c, c)
    scaler = StandardScaler().fit(x_resid)
    full = ElasticNetCV(alphas=alphas, l1_ratio=l1_ratios, cv=folds,
                        max_iter=50000, random_state=seed).fit(scaler.transform(x_resid), y_resid.ravel())
    full_table = pd.DataFrame({"predictor": predictors, "coefficient": full.coef_,
                               "selected": np.abs(full.coef_) > 1e-12})

    prefix = Path(config["output_prefix"])
    paths = {
        "independent": ensure_parent(str(prefix) + ".independent_hc3.tsv"),
        "performance": ensure_parent(str(prefix) + ".nested_cv.tsv"),
        "fold_coefficients": ensure_parent(str(prefix) + ".fold_coefficients.tsv"),
        "stability": ensure_parent(str(prefix) + ".stability.tsv"),
        "full": ensure_parent(str(prefix) + ".full_model.tsv"),
        "plot": ensure_parent(str(prefix) + ".summary.pdf"),
        "manifest": ensure_parent(str(prefix) + ".manifest.json"),
    }
    independent_table.to_csv(paths["independent"], sep="\t", index=False)
    pd.DataFrame(performance_rows).to_csv(paths["performance"], sep="\t", index=False)
    coefficients.to_csv(paths["fold_coefficients"], sep="\t", index=False)
    stability.to_csv(paths["stability"], sep="\t", index=False)
    full_table.to_csv(paths["full"], sep="\t", index=False)

    plot = stability.sort_values(["selection_frequency", "median_coefficient"], ascending=False)
    plot = plot.head(int(config.get("plot_top_n", 20))).iloc[::-1]
    apply_plot_style(float(config.get("font_size", 8)))
    fig, axes = plt.subplots(1, 2, figsize=tuple(config.get("figsize", [6.4, 3.2])))
    labels = config.get("labels", {})
    y_pos = np.arange(len(plot))
    axes[0].barh(y_pos, plot.selection_frequency, color="#557F8D")
    axes[0].set_yticks(y_pos, [str(labels.get(x, x)) for x in plot.predictor])
    axes[0].set_xlim(0, 1); axes[0].set_xlabel("Selection frequency")
    axes[1].errorbar(plot.median_coefficient, y_pos, xerr=plot.coefficient_sd,
                     fmt="o", color="#A84A63", ecolor="#A84A63", capsize=2)
    axes[1].axvline(0, color="#555", ls=":", lw=.8)
    axes[1].set_yticks(y_pos, []); axes[1].set_xlabel("Held-out coefficient")
    for ax in axes: ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(paths["plot"], bbox_inches="tight"); plt.close(fig)
    outputs = [paths[k] for k in ["independent", "performance", "fold_coefficients", "stability", "full", "plot"]]
    write_manifest(paths["manifest"], command_name="as-fit-elastic-net", config=config,
                   inputs=[config["input"]], outputs=outputs)
    return [*outputs, paths["manifest"]]


def main() -> None:
    parser = config_parser(__doc__); args = parser.parse_args(); config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["input", "outcome", "predictors", "output_prefix"], "configuration")
        print_plan("as-fit-elastic-net", config); return
    for path in run(config): print(path)


if __name__ == "__main__": main()
