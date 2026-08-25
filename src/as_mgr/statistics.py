"""Small, explicit statistical building blocks for plotting commands.

These functions keep test choice separate from visualization. Paired tests
require an identifier and align observations by that identifier. Unpaired tests
never pretend that genomic regions or biological samples are paired.
"""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


def paired_rank_biserial(differences: np.ndarray) -> float:
    """Rank-biserial effect associated with a paired Wilcoxon signed-rank test.

    Positive values mean positive nonzero differences carry more signed rank;
    negative values mean negative differences carry more signed rank.
    """
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values) & (values != 0)]
    if not len(values):
        return math.nan
    ranks = stats.rankdata(np.abs(values), method="average")
    denominator = ranks.sum()
    return float((ranks[values > 0].sum() - ranks[values < 0].sum()) / denominator)


def unpaired_rank_biserial(x: np.ndarray, y: np.ndarray) -> float:
    """Rank-biserial effect associated with a two-sided Mann-Whitney test."""
    first = np.asarray(x, dtype=float)
    second = np.asarray(y, dtype=float)
    first = first[np.isfinite(first)]
    second = second[np.isfinite(second)]
    if not len(first) or not len(second):
        return math.nan
    u = stats.mannwhitneyu(first, second, alternative="two-sided").statistic
    return float(2 * u / (len(first) * len(second)) - 1)


def adjust_pvalues(values: Iterable[float], method: str) -> np.ndarray:
    """Adjust a test family using BH, Holm, or no correction."""
    pvalues = np.asarray(list(values), dtype=float)
    if method == "none":
        return pvalues
    if method not in {"bh", "holm"}:
        raise ValueError("p-value adjustment must be 'bh', 'holm', or 'none'")
    statsmodels_name = "fdr_bh" if method == "bh" else "holm"
    result = np.full_like(pvalues, np.nan)
    finite = np.isfinite(pvalues)
    if finite.any():
        result[finite] = multipletests(pvalues[finite], method=statsmodels_name)[1]
    return result


def compare(x: np.ndarray, y: np.ndarray, test: str) -> dict[str, float | str | int]:
    """Run one named test and return its natural effect size.

    `wilcoxon` expects already aligned vectors. `mannwhitney` and `welch` are
    unpaired. The function reports sample sizes after dropping missing values.
    """
    first = np.asarray(x, dtype=float)
    second = np.asarray(y, dtype=float)
    if test == "wilcoxon":
        keep = np.isfinite(first) & np.isfinite(second)
        first, second = first[keep], second[keep]
        differences = first - second
        result = stats.wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
        effect = paired_rank_biserial(differences)
        effect_name = "paired_rank_biserial"
    else:
        first, second = first[np.isfinite(first)], second[np.isfinite(second)]
        if test == "mannwhitney":
            result = stats.mannwhitneyu(first, second, alternative="two-sided")
            effect = unpaired_rank_biserial(first, second)
            effect_name = "unpaired_rank_biserial"
        elif test == "welch":
            result = stats.ttest_ind(first, second, equal_var=False)
            pooled = math.sqrt((np.var(first, ddof=1) + np.var(second, ddof=1)) / 2)
            effect = float((np.mean(first) - np.mean(second)) / pooled) if pooled else math.nan
            effect_name = "standardized_mean_difference"
        else:
            raise ValueError("test must be wilcoxon, mannwhitney, or welch")
    return {
        "test": test,
        "n_first": int(len(first)),
        "n_second": int(len(second)),
        "statistic": float(result.statistic),
        "pvalue": float(result.pvalue),
        "effect_name": effect_name,
        "effect": float(effect),
    }
