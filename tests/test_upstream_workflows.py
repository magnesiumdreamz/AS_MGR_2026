from pathlib import Path

import numpy as np
import pandas as pd

from as_mgr.feature_table import run as run_feature_table
from as_mgr.motif_scoring import run as run_motif_scoring
from as_mgr.qpcr_transform import run as run_qpcr
from as_mgr.signal_peak_calling import run as run_peak_calling


def test_motif_peak_join_and_qpcr_stages(tmp_path: Path):
    """Exercise the formerly implicit processing stages with tiny inputs."""
    # One synthetic sequence contains an obvious AAA anchor and CCC target.
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 250 + "\n", encoding="utf-8")
    bed = tmp_path / "regions.bed"
    bed.write_text("chr1\t90\t110\tr1\nchr1\t190\t210\tr2\n", encoding="utf-8")
    motif = np.full((3, 4), 0.01); motif[:, 0] = 0.97
    motif_path = tmp_path / "anchor.motif"; np.savetxt(motif_path, motif)
    motif_outputs = run_motif_scoring({
        "regions": str(bed), "genome_fasta": str(fasta),
        "anchor_motif": {"name": "anchor", "path": str(motif_path), "search_radius_bp": 10},
        "motifs": [{"name": "anchor", "path": str(motif_path)}],
        "scoring_radius_bp": 10, "output_prefix": str(tmp_path / "motifs"),
    })
    assert all(path.exists() for path in motif_outputs)

    # A matrix with a local center peak should generate call metrics and BEDs.
    matrix = tmp_path / "signal.npz"
    values = np.zeros((2, 1, 20)); values[:, 0, 9:11] = 5
    np.savez_compressed(matrix, values=values, positions_bp=np.arange(-95, 105, 10),
                        track_names=np.array(["binding"]), region_ids=np.array(["r1", "r2"]),
                        groups=np.array(["all", "all"]))
    rows = tmp_path / "signal.rows.tsv"
    pd.DataFrame({"region_id": ["r1", "r2"], "chrom": ["chr1", "chr1"],
                  "start": [90, 190], "end": [110, 210]}).to_csv(rows, sep="\t", index=False)
    peak_outputs = run_peak_calling({
        "matrix": str(matrix), "rows": str(rows), "track": "binding",
        "search_radius_bp": 50, "peak_window_bp": 20,
        "background_inner_bp": 60, "background_outer_bp": 100,
        "min_fold_enrichment": 2, "minimum_signal": 1,
        "output_prefix": str(tmp_path / "peaks"),
    })
    assert all(path.exists() for path in peak_outputs)

    # Validated one-to-one joins expose motif and peak fields to later models.
    base = tmp_path / "base.tsv"
    pd.DataFrame({"region_id": ["r1", "r2"], "response": [0.2, 0.4]}).to_csv(base, sep="\t", index=False)
    joined = run_feature_table({
        "base": {"table": str(base), "id_columns": ["region_id"]},
        "joins": [{"table": str(tmp_path / "peaks.metrics.tsv"),
                   "base_on": ["region_id"], "table_on": ["region_id"],
                   "columns": ["peak_signal"], "validate": "one_to_one"}],
        "derived": [{"name": "peak_log", "operation": "log2p1", "source": "peak_signal"}],
        "output": str(tmp_path / "features.tsv"),
    })
    assert all(path.exists() for path in joined)

    qpcr = tmp_path / "qpcr.tsv"
    pd.DataFrame({"sample": ["a", "b"], "group": ["ref", "test"],
                  "target": [24.0, 23.0], "reference": [20.0, 20.0]}).to_csv(qpcr, sep="\t", index=False)
    qpcr_outputs = run_qpcr({
        "input": str(qpcr), "mode": "delta_delta_ct", "target_ct_column": "target",
        "reference_ct_column": "reference", "group_column": "group", "calibrator_group": "ref",
        "id_columns": ["sample", "group"], "output": str(tmp_path / "qpcr_result.tsv"),
    })
    assert all(path.exists() for path in qpcr_outputs)
