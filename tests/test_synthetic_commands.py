from pathlib import Path

import numpy as np
import pandas as pd

from as_mgr.distribution_plot import run as run_distribution
from as_mgr.linear_model import run as run_model
from as_mgr.signal_profiles import run as run_profiles


def test_distribution_and_model_outputs(tmp_path: Path):
    rng = np.random.default_rng(5)
    measurement = pd.DataFrame({
        "id": np.repeat(np.arange(20), 2),
        "group": np.tile(["a", "b"], 20),
        "value": np.column_stack([rng.normal(size=20), rng.normal(0.5, 1, 20)]).ravel(),
    })
    measurement_path = tmp_path / "measurements.tsv"
    measurement.to_csv(measurement_path, sep="\t", index=False)
    outputs = run_distribution({
        "input": str(measurement_path), "group_column": "group", "value_column": "value",
        "pair_id": "id", "order": ["a", "b"], "kind": "violin",
        "comparisons": [{"first": "a", "second": "b", "test": "wilcoxon"}],
        "output": str(tmp_path / "distribution.pdf"),
    })
    assert all(path.exists() for path in outputs)
    model = pd.DataFrame({"y": rng.normal(size=80), "baseline": rng.lognormal(size=80),
                          "x1": rng.lognormal(size=80), "x2": rng.normal(size=80)})
    model["y"] += 0.4 * np.log2(model["x1"] + 1) - 0.3 * model["x2"]
    model_path = tmp_path / "model.tsv"; model.to_csv(model_path, sep="\t", index=False)
    outputs = run_model({
        "input": str(model_path), "outcome": "y", "covariates": ["baseline"],
        "predictors": ["x1", "x2"], "transformations": {"baseline": "log2p1", "x1": "log2p1"},
        "standardize": ["baseline", "x1", "x2"], "cv": {"folds": 4, "repeats": 2, "seed": 2},
        "output_prefix": str(tmp_path / "model"),
    })
    assert all(path.exists() for path in outputs)


def test_profile_output(tmp_path: Path):
    matrix = tmp_path / "matrix.npz"
    np.savez_compressed(matrix, values=np.ones((6, 2, 10)), positions_bp=np.arange(10),
                        track_names=np.array(["a", "b"]), region_ids=np.array([f"r{i}" for i in range(6)]),
                        groups=np.array(["g1"] * 3 + ["g2"] * 3))
    outputs = run_profiles({"matrix": str(matrix), "output": str(tmp_path / "profile.pdf")})
    assert all(path.exists() for path in outputs)
