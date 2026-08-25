#!/usr/bin/env python3
"""Fit an interpretable multivariable OLS model with HC3 uncertainty.

The command is intended for analyses in which a continuous response is related
to several baseline measurements or regulatory features. It keeps four choices
explicit: transformations, standardization, interactions, and held-out testing.

REQUIRED YAML FIELDS
--------------------
input: CSV/TSV table with one independent observational unit per row.
outcome: response column.
predictors: biological predictor columns.
output_prefix: prefix for result tables and coefficient plot.

OPTIONAL MODEL FIELDS
---------------------
covariates: adjustment columns retained in the model but optionally hidden from
  the coefficient plot.
transformations: mapping of column to none, log2p1, or log1p. Transformations
  occur before standardization.
standardize: list of columns to convert to mean zero and standard deviation one.
  Default: all predictors and covariates. Use an empty list to retain units.
interactions: list of two-column lists; products are formed after transformation
  and standardization.
complete_case_columns: columns required to be finite. Default: all model fields.
cv: {folds: 5, repeats: 20, seed: 1}. Standardization is re-estimated within
  every training fold to prevent information leakage.
plot_terms and labels: choose and rename coefficient-plot terms.

OUTPUTS
-------
PREFIX.coefficients.tsv: coefficient, HC3 SE, P value, and 95% CI.
PREFIX.fit.tsv: n, R2, adjusted R2, AIC, and BIC.
PREFIX.cv.tsv: held-out R2 and Spearman correlation for every split.
PREFIX.predictions.tsv: observed and full-model fitted responses.
PREFIX.coefficients.pdf: vector forest plot.
PREFIX.manifest.json: hashes, configuration, versions, and outputs.

This command reports association, not causality. HC3 errors address unknown
heteroskedasticity but do not repair dependence between observational units.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold
from sklearn.preprocessing import StandardScaler

from .common import apply_plot_style, config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest


def read_table(path: str | Path) -> pd.DataFrame:
    separator = "\t" if str(path).lower().endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=separator)


def transform_column(values: pd.Series, method: str) -> pd.Series:
    """Apply one declared transformation and reject invalid negative input."""
    numeric = pd.to_numeric(values, errors="coerce")
    if method == "none":
        return numeric
    if method in {"log2p1", "log1p"} and (numeric.dropna() < 0).any():
        raise ValueError(f"{method} requires nonnegative input")
    if method == "log2p1":
        return np.log2(numeric + 1)
    if method == "log1p":
        return np.log1p(numeric)
    raise ValueError(f"unknown transformation: {method}")


def prepare(config: dict[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """Create the exact model frame and return its final feature names."""
    table = read_table(config["input"])
    base_features = [*config.get("covariates", []), *config["predictors"]]
    required = [config["outcome"], *base_features]
    missing = [column for column in required if column not in table]
    if missing:
        raise ValueError(f"input is missing model columns: {missing}")
    data = table[required].copy()
    data = data.rename(columns={config["outcome"]: "outcome"})
    for column in base_features:
        method = str(config.get("transformations", {}).get(column, "none"))
        data[column] = transform_column(data[column], method)
    standardize_columns = config.get("standardize", base_features)
    for column in standardize_columns:
        if column not in base_features:
            raise ValueError(f"standardize column is not a model field: {column}")
        standard_deviation = data[column].std(ddof=0)
        if not np.isfinite(standard_deviation) or standard_deviation == 0:
            raise ValueError(f"cannot standardize constant column: {column}")
        data[column] = (data[column] - data[column].mean()) / standard_deviation
    features = list(base_features)
    for pair in config.get("interactions", []):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("each interaction must be a two-column list")
        first, second = pair
        if first not in base_features or second not in base_features:
            raise ValueError(f"interaction fields are not both model fields: {pair}")
        name = f"{first}_x_{second}"
        data[name] = data[first] * data[second]
        features.append(name)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["outcome", *features])
    if len(data) <= len(features) + 2:
        raise ValueError("too few complete rows for the requested model")
    return data, features


def run(config: dict[str, Any]) -> list[Path]:
    require_keys(config, ["input", "outcome", "predictors", "output_prefix"], "configuration")
    if not config["predictors"]:
        raise ValueError("predictors must not be empty")
    data, features = prepare(config)
    design = sm.add_constant(data[features], has_constant="add")
    fit = sm.OLS(data["outcome"], design).fit(cov_type="HC3")
    confidence = fit.conf_int(alpha=0.05)
    coefficients = pd.DataFrame(
        {
            "term": fit.params.index,
            "coefficient": fit.params.to_numpy(),
            "hc3_se": fit.bse.to_numpy(),
            "pvalue": fit.pvalues.to_numpy(),
            "ci_low": confidence.iloc[:, 0].to_numpy(),
            "ci_high": confidence.iloc[:, 1].to_numpy(),
        }
    )
    fit_table = pd.DataFrame(
        [{
            "n": int(fit.nobs), "r_squared": fit.rsquared,
            "adjusted_r_squared": fit.rsquared_adj, "aic": fit.aic, "bic": fit.bic,
        }]
    )
    predictions = pd.DataFrame(
        {"row_index": data.index, "observed": data.outcome, "fitted": fit.fittedvalues}
    )

    cv_config = config.get("cv", {})
    folds = int(cv_config.get("folds", 5))
    repeats = int(cv_config.get("repeats", 20))
    seed = int(cv_config.get("seed", 1))
    cv_rows = []
    raw_table = read_table(config["input"]).loc[data.index]
    # Cross-validation repeats the declared transformations, then estimates
    # scaling using training rows only. This prevents held-out leakage.
    transformed = pd.DataFrame(index=data.index)
    for feature in [*config.get("covariates", []), *config["predictors"]]:
        transformed[feature] = transform_column(
            raw_table[feature], str(config.get("transformations", {}).get(feature, "none"))
        )
    standardize_columns = config.get("standardize", [*config.get("covariates", []), *config["predictors"]])
    for split_index, (train, test) in enumerate(
        RepeatedKFold(n_splits=folds, n_repeats=repeats, random_state=seed).split(transformed)
    ):
        train_frame = transformed.iloc[train].copy()
        test_frame = transformed.iloc[test].copy()
        for column in standardize_columns:
            mean = train_frame[column].mean()
            standard_deviation = train_frame[column].std(ddof=0)
            train_frame[column] = (train_frame[column] - mean) / standard_deviation
            test_frame[column] = (test_frame[column] - mean) / standard_deviation
        fold_features = [*config.get("covariates", []), *config["predictors"]]
        for pair in config.get("interactions", []):
            name = f"{pair[0]}_x_{pair[1]}"
            train_frame[name] = train_frame[pair[0]] * train_frame[pair[1]]
            test_frame[name] = test_frame[pair[0]] * test_frame[pair[1]]
            fold_features.append(name)
        estimator = LinearRegression().fit(train_frame[fold_features], data.outcome.iloc[train])
        predicted = estimator.predict(test_frame[fold_features])
        observed = data.outcome.iloc[test]
        cv_rows.append(
            {
                "split": split_index,
                "heldout_r_squared": r2_score(observed, predicted),
                "heldout_spearman": spearmanr(observed, predicted).statistic,
                "n_train": len(train),
                "n_test": len(test),
            }
        )
    cv_table = pd.DataFrame(cv_rows)

    prefix = Path(config["output_prefix"])
    coefficient_path = ensure_parent(str(prefix) + ".coefficients.tsv")
    fit_path = ensure_parent(str(prefix) + ".fit.tsv")
    cv_path = ensure_parent(str(prefix) + ".cv.tsv")
    prediction_path = ensure_parent(str(prefix) + ".predictions.tsv")
    plot_path = ensure_parent(str(prefix) + ".coefficients.pdf")
    manifest_path = ensure_parent(str(prefix) + ".manifest.json")
    coefficients.to_csv(coefficient_path, sep="\t", index=False)
    fit_table.to_csv(fit_path, sep="\t", index=False)
    cv_table.to_csv(cv_path, sep="\t", index=False)
    predictions.to_csv(prediction_path, sep="\t", index=False)

    plot_terms = config.get("plot_terms", config["predictors"])
    plot_data = coefficients.set_index("term").reindex(plot_terms)
    if plot_data.isna().all(axis=1).any():
        raise ValueError("plot_terms contains a term absent from the fitted model")
    labels = config.get("labels", {})
    apply_plot_style(float(config.get("font_size", 8)))
    fig, ax = plt.subplots(figsize=tuple(config.get("figsize", [3.4, 2.6])))
    y = np.arange(len(plot_terms))[::-1]
    for position, term in zip(y, plot_terms):
        row = plot_data.loc[term]
        estimate = float(row.coefficient)
        ax.errorbar(
            estimate, position,
            xerr=[[estimate - float(row.ci_low)], [float(row.ci_high) - estimate]],
            fmt="o", color="#356E7F", ecolor="#356E7F", capsize=2.5, lw=1.0,
        )
    ax.axvline(0, color="#555555", linestyle=":", linewidth=0.8)
    ax.set_yticks(y, [str(labels.get(term, term)) for term in plot_terms])
    ax.set_xlabel(str(config.get("xlabel", "Outcome change per predictor unit")))
    ax.set_title(str(config.get("title", "Multivariable OLS with HC3 intervals")), fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)

    outputs = [coefficient_path, fit_path, cv_path, prediction_path, plot_path]
    write_manifest(manifest_path, command_name="as-fit-linear-model", config=config,
                   inputs=[config["input"]], outputs=outputs)
    return [*outputs, manifest_path]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["input", "outcome", "predictors", "output_prefix"], "configuration")
        print_plan("as-fit-linear-model", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
