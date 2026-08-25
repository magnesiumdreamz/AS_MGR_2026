#!/usr/bin/env python3
"""Score motif architecture around a sequence-defined anchor motif.

Many regulatory models do not use a motif score across the whole enhancer.
Instead, they first locate the strongest occurrence of an anchor motif near a
known genomic center and then quantify other motifs in a fixed neighborhood of
that occurrence.  This command makes both steps explicit and reproducible.

Required YAML fields
--------------------
regions: BED file whose first three columns are chromosome, start, and end.
genome_fasta: indexed reference FASTA readable by pyfaidx.
anchor_motif: mapping with `name`, `path`, and optional `search_radius_bp`
  (default 75 bp).
motifs: list of motifs to score. Each requires `name` and `path`.
scoring_radius_bp: motif centers within this distance of the selected anchor
  contribute to cumulative load. Default: 75 bp.
output_prefix: prefix for output tables.

Motif options
-------------
Motif files may be HOMER-like (one position per row, four columns) or
JASPAR-like (four nucleotide rows). `background` defaults to equal nucleotide
frequencies. Each motif can declare:

shift: constant added to forward and reverse log-odds before softplus.
threshold: optional transformed site-score threshold used only for site counts.
calibrate_shift: true estimates `shift` so the median transformed score over
  `calibration_regions` equals `calibration_target` (default 1e-4). Calibration
  regions should be chosen independently of the modeled biological response.

For each possible motif start, the transformed score is
softplus(forward log-odds + shift) + softplus(reverse log-odds + shift).
The cumulative load is the sum of those scores. Raw cumulative load is not
log-transformed or standardized; those choices belong in the modeling config.

Outputs
-------
PREFIX.scores.tsv: anchor and motif load/maximum/count for every region.
PREFIX.anchors.bed: exact selected anchor coordinates.
PREFIX.shifts.tsv: fixed or calibrated shifts and calibration metadata.
PREFIX.manifest.json: full configuration and input hashes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import math

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from .common import config_parser, ensure_parent, load_yaml, print_plan, require_keys, write_manifest

BASE_INDEX = {"A": 0, "C": 1, "G": 2, "T": 3}


def load_pwm(path: str | Path, background: list[float]) -> np.ndarray:
    """Read HOMER/JASPAR numeric rows and return a base-2 log-odds PWM."""
    rows: list[list[float]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", ">")) or "letter-probability" in line.lower():
            continue
        values = []
        for token in line.replace("[", " ").replace("]", " ").split():
            try:
                values.append(float(token))
            except ValueError:
                pass
        if values:
            rows.append(values)
    if not rows or len({len(row) for row in rows}) != 1:
        raise ValueError(f"motif contains no rectangular numeric matrix: {path}")
    if len(rows) == 4:
        counts = np.asarray(rows, dtype=float)
    elif len(rows[0]) == 4:
        counts = np.asarray(rows, dtype=float).T
    else:
        raise ValueError(f"motif must be 4xL or Lx4: {path}")
    bg = np.asarray(background, dtype=float)
    if len(bg) != 4 or np.any(bg <= 0):
        raise ValueError("background must contain four positive A,C,G,T frequencies")
    bg = bg / bg.sum()
    probabilities = (counts + 1e-6) / (counts.sum(axis=0, keepdims=True) + 4e-6)
    return np.log2(probabilities / bg[:, None])


def reverse_complement_pwm(pwm: np.ndarray) -> np.ndarray:
    """Reverse positions and swap complementary nucleotide rows."""
    return pwm[[3, 2, 1, 0], ::-1]


def scan_sequence(sequence: str, pwm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return forward and reverse log-odds at every unambiguous motif start."""
    length = pwm.shape[1]
    n = max(0, len(sequence) - length + 1)
    forward = np.full(n, np.nan)
    reverse = np.full(n, np.nan)
    reverse_pwm = reverse_complement_pwm(pwm)
    positions = np.arange(length)
    for start in range(n):
        try:
            bases = np.asarray([BASE_INDEX[base] for base in sequence[start:start + length].upper()])
        except KeyError:
            continue
        forward[start] = pwm[bases, positions].sum()
        reverse[start] = reverse_pwm[bases, positions].sum()
    return forward, reverse


def transformed_scores(forward: np.ndarray, reverse: np.ndarray, shift: float) -> np.ndarray:
    """Apply a numerically stable softplus to both motif orientations."""
    return np.logaddexp(0.0, forward + shift) + np.logaddexp(0.0, reverse + shift)


def read_regions(path: str | Path, name_column: int = 3) -> pd.DataFrame:
    """Read a headerless BED and create stable IDs only when none are supplied."""
    table = pd.read_csv(path, sep="\t", comment="#", header=None)
    if table.shape[1] < 3:
        raise ValueError("regions require chromosome, start, and end")
    result = pd.DataFrame({"chrom": table.iloc[:, 0].astype(str),
                           "start": table.iloc[:, 1].astype(int),
                           "end": table.iloc[:, 2].astype(int)})
    result["region_id"] = (table.iloc[:, name_column].astype(str) if name_column < table.shape[1]
                           else [f"region_{i + 1}" for i in range(len(table))])
    if result.region_id.duplicated().any():
        raise ValueError("region identifiers must be unique")
    result["center"] = ((result.start + result.end) // 2).astype(int)
    return result


def estimate_shift(genome: Fasta, regions: pd.DataFrame, pwm: np.ndarray,
                   target: float, max_sites: int, seed: int) -> float:
    """Calibrate a shift from an independently declared background region set."""
    rng = np.random.default_rng(seed)
    pairs: list[tuple[float, float]] = []
    motif_length = pwm.shape[1]
    for row in regions.itertuples(index=False):
        try:
            sequence = genome[row.chrom][max(0, row.start):row.end].seq.upper()
        except (KeyError, ValueError):
            continue
        fwd, rev = scan_sequence(sequence, pwm)
        valid = np.isfinite(fwd) & np.isfinite(rev)
        pairs.extend(zip(fwd[valid], rev[valid]))
    if not pairs:
        raise ValueError("no valid sites were available for motif-shift calibration")
    if len(pairs) > max_sites:
        chosen = rng.choice(len(pairs), size=max_sites, replace=False)
        pair_array = np.asarray(pairs)[chosen]
    else:
        pair_array = np.asarray(pairs)
    lo, hi = -100.0, 100.0
    for _ in range(100):
        mid = (lo + hi) / 2
        median = float(np.median(transformed_scores(pair_array[:, 0], pair_array[:, 1], mid)))
        if median < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def run(config: dict[str, Any]) -> list[Path]:
    """Locate anchor motifs and quantify every requested motif around them."""
    require_keys(config, ["regions", "genome_fasta", "anchor_motif", "motifs",
                          "output_prefix"], "configuration")
    require_keys(config["anchor_motif"], ["name", "path"], "anchor_motif")
    motif_specs = [config["anchor_motif"], *config["motifs"]]
    for motif in motif_specs:
        require_keys(motif, ["name", "path"], "motif")
        if not Path(motif["path"]).is_file():
            raise FileNotFoundError(motif["path"])
    if not Path(config["genome_fasta"]).is_file():
        raise FileNotFoundError(config["genome_fasta"])
    regions = read_regions(config["regions"], int(config.get("region_name_column", 3)))
    genome = Fasta(config["genome_fasta"], as_raw=False, sequence_always_upper=True)
    background = [float(value) for value in config.get("background", [0.25] * 4)]

    # Load each unique named PWM once and establish its fixed/calibrated shift.
    pwms: dict[str, np.ndarray] = {}
    shifts: dict[str, float] = {}
    shift_rows = []
    for index, spec in enumerate(motif_specs):
        name = str(spec["name"])
        if name in pwms:
            continue
        pwm = load_pwm(spec["path"], background)
        pwms[name] = pwm
        if bool(spec.get("calibrate_shift", False)):
            calibration_path = spec.get("calibration_regions", config["regions"])
            calibration = read_regions(calibration_path, int(config.get("region_name_column", 3)))
            shift = estimate_shift(genome, calibration, pwm,
                                   float(spec.get("calibration_target", 1e-4)),
                                   int(spec.get("calibration_max_sites", 10000)),
                                   int(config.get("seed", 1)) + index)
            source = "calibrated"
        else:
            shift = float(spec.get("shift", 0.0))
            calibration_path = ""
            source = "fixed"
        shifts[name] = shift
        shift_rows.append({"motif": name, "shift": shift, "source": source,
                           "calibration_regions": str(calibration_path)})

    anchor_spec = config["anchor_motif"]
    anchor_name = str(anchor_spec["name"])
    search_radius = int(anchor_spec.get("search_radius_bp", 75))
    scoring_radius = int(config.get("scoring_radius_bp", 75))
    output_rows: list[dict[str, Any]] = []
    anchor_bed: list[list[Any]] = []
    for row in regions.itertuples(index=False):
        anchor_pwm = pwms[anchor_name]
        extract_start = max(0, row.center - search_radius - anchor_pwm.shape[1])
        extract_end = row.center + search_radius + anchor_pwm.shape[1]
        try:
            sequence = genome[row.chrom][extract_start:extract_end].seq.upper()
        except (KeyError, ValueError):
            continue
        fwd, rev = scan_sequence(sequence, anchor_pwm)
        scores = transformed_scores(fwd, rev, shifts[anchor_name])
        motif_centers = extract_start + np.arange(len(scores)) + anchor_pwm.shape[1] / 2
        eligible = np.isfinite(scores) & (np.abs(motif_centers - row.center) <= search_radius)
        if not eligible.any():
            anchor = row.center
            anchor_score = math.nan
        else:
            candidates = np.flatnonzero(eligible)
            best_score = np.nanmax(scores[candidates])
            tied = candidates[np.isclose(scores[candidates], best_score)]
            best = min(tied, key=lambda i: abs(motif_centers[i] - row.center))
            anchor = int(round(motif_centers[best]))
            anchor_score = float(scores[best])
        record: dict[str, Any] = {"region_id": row.region_id, "chrom": row.chrom,
                                  "original_center": row.center, "anchor": anchor,
                                  "anchor_offset_bp": anchor - row.center,
                                  "anchor_motif_score": anchor_score}
        anchor_bed.append([row.chrom, max(0, anchor - 1), anchor + 1, row.region_id])

        # Each target motif is scanned over enough flanking sequence that site
        # centers, rather than only motif starts, define inclusion.
        for spec in config["motifs"]:
            name = str(spec["name"])
            pwm = pwms[name]
            start = max(0, anchor - scoring_radius - pwm.shape[1])
            end = anchor + scoring_radius + pwm.shape[1]
            motif_sequence = genome[row.chrom][start:end].seq.upper()
            mfwd, mrev = scan_sequence(motif_sequence, pwm)
            site_scores = transformed_scores(mfwd, mrev, shifts[name])
            centers = start + np.arange(len(site_scores)) + pwm.shape[1] / 2
            selected = np.isfinite(site_scores) & (np.abs(centers - anchor) <= scoring_radius)
            selected_scores = site_scores[selected]
            record[f"{name}_cumulative_load"] = float(selected_scores.sum())
            record[f"{name}_strongest_score"] = (float(selected_scores.max())
                                                        if len(selected_scores) else math.nan)
            threshold = spec.get("threshold")
            record[f"{name}_site_count"] = (int(np.sum(selected_scores >= float(threshold)))
                                                   if threshold is not None else len(selected_scores))
        output_rows.append(record)
    genome.close()

    prefix = Path(config["output_prefix"])
    score_path = ensure_parent(str(prefix) + ".scores.tsv")
    anchor_path = ensure_parent(str(prefix) + ".anchors.bed")
    shift_path = ensure_parent(str(prefix) + ".shifts.tsv")
    manifest = ensure_parent(str(prefix) + ".manifest.json")
    pd.DataFrame(output_rows).to_csv(score_path, sep="\t", index=False)
    pd.DataFrame(anchor_bed).to_csv(anchor_path, sep="\t", header=False, index=False)
    pd.DataFrame(shift_rows).to_csv(shift_path, sep="\t", index=False)
    inputs = [config["regions"], config["genome_fasta"],
              *[spec["path"] for spec in motif_specs]]
    inputs.extend(spec["calibration_regions"] for spec in motif_specs if spec.get("calibration_regions"))
    write_manifest(manifest, command_name="as-score-motifs", config=config,
                   inputs=inputs, outputs=[score_path, anchor_path, shift_path])
    return [score_path, anchor_path, shift_path, manifest]


def main() -> None:
    parser = config_parser(__doc__)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.dry_run:
        require_keys(config, ["regions", "genome_fasta", "anchor_motif", "motifs",
                              "output_prefix"], "configuration")
        print_plan("as-score-motifs", config)
        return
    for path in run(config):
        print(path)


if __name__ == "__main__":
    main()
