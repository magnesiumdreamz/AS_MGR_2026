"""Smoke tests for reusable operations added after the genomic core."""

from pathlib import Path

import numpy as np
import pandas as pd

from as_mgr.elastic_net import run as run_elastic_net
from as_mgr.gene_sets import run as run_gene_sets
from as_mgr.regulatory_links import run as run_links
from as_mgr.signal_calibration import run as run_calibration


def test_links_models_gene_sets_and_calibration(tmp_path: Path):
    rng = np.random.default_rng(4)
    enhancers = pd.DataFrame({"enhancer": [f"e{i}" for i in range(30)],
                              "response": rng.normal(size=30)})
    links = pd.DataFrame({"enhancer": [f"e{i}" for i in range(30)],
                          "gene": [f"g{i % 12}" for i in range(30)],
                          "weight": rng.uniform(.2, 1, 30)})
    enhancer_path = tmp_path / "enhancers.tsv"; link_path = tmp_path / "links.tsv"
    enhancers.to_csv(enhancer_path, sep="\t", index=False); links.to_csv(link_path, sep="\t", index=False)
    outputs = run_links({"links": str(link_path), "enhancers": str(enhancer_path),
                         "enhancer_id": "enhancer", "enhancer_table_id": "enhancer",
                         "gene_id": "gene", "weight": "weight", "values": ["response"],
                         "output_prefix": str(tmp_path / "links_out")})
    assert all(path.exists() for path in outputs)

    model = pd.DataFrame({"baseline": rng.lognormal(size=60), "motif_a": rng.normal(size=60),
                          "motif_b": rng.normal(size=60)})
    model["response"] = .3 * model.motif_a - .2 * model.motif_b + rng.normal(0, .5, 60)
    model_path = tmp_path / "model.tsv"; model.to_csv(model_path, sep="\t", index=False)
    outputs = run_elastic_net({"input": str(model_path), "outcome": "response",
                               "predictors": ["motif_a", "motif_b"], "covariates": ["baseline"],
                               "folds": 3, "repeats": 1, "inner_folds": 3,
                               "output_prefix": str(tmp_path / "elastic")})
    assert all(path.exists() for path in outputs)

    genes = pd.DataFrame({"gene": [f"g{i}" for i in range(30)], "response": rng.normal(size=30)})
    sets = pd.DataFrame({"set": np.repeat(["a", "b", "c"], 10), "gene": genes.gene})
    gene_path = tmp_path / "genes.tsv"; set_path = tmp_path / "sets.tsv"
    genes.to_csv(gene_path, sep="\t", index=False); sets.to_csv(set_path, sep="\t", index=False)
    outputs = run_gene_sets({"engine": "summary", "input": str(gene_path), "gene_column": "gene",
                             "responses": ["response"], "gene_sets": str(set_path),
                             "bootstrap_iterations": 50, "output_prefix": str(tmp_path / "sets")})
    assert all(path.exists() for path in outputs)

    signal = pd.DataFrame({"id": [f"r{i}" for i in range(30)],
                           "a": rng.uniform(0, 10, 30), "b": rng.uniform(0, 15, 30)})
    signal_path = tmp_path / "signal.tsv"; signal.to_csv(signal_path, sep="\t", index=False)
    outputs = run_calibration({"input": str(signal_path), "id_columns": ["id"],
                               "sample_columns": ["a", "b"], "method": "upper_quartile",
                               "output_prefix": str(tmp_path / "signal_out")})
    assert all(path.exists() for path in outputs)
