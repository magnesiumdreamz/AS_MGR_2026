#!/usr/bin/env python3
"""Create small, non-biological inputs for trying every major command.

The generated numbers are deliberately artificial. They test file formats and
command plumbing only and must never be interpreted as a scientific result.
Run this script from the repository root before running the example YAML files.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pyBigWig

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def write_bigwig(path: Path, centers: np.ndarray, amplitudes: np.ndarray) -> None:
    """Write a simple chromosome-wide signal composed of Gaussian peaks."""
    chromosome_length = 100_000
    positions = np.arange(chromosome_length)
    signal = np.zeros(chromosome_length, dtype=float)
    for center, amplitude in zip(centers, amplitudes):
        signal += amplitude * np.exp(-0.5 * ((positions - center) / 120) ** 2)
    writer = pyBigWig.open(str(path), "w")
    writer.addHeader([("chr1", chromosome_length)])
    starts = np.arange(0, chromosome_length, 20)
    ends = np.minimum(starts + 20, chromosome_length)
    values = [float(signal[start:end].mean()) for start, end in zip(starts, ends)]
    writer.addEntries(["chr1"] * len(starts), starts.tolist(), ends=ends.tolist(), values=values)
    writer.close()


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    centers = np.arange(5_000, 95_000, 1_500)[:50]
    groups = np.where(np.arange(len(centers)) < 25, "group_1", "group_2")
    pd.DataFrame({0: "chr1", 1: centers - 100, 2: centers + 100,
                  3: [f"region_{i+1}" for i in range(len(centers))], 4: groups}).to_csv(
                      DATA / "regions.bed", sep="\t", header=False, index=False)
    write_bigwig(DATA / "condition_a.bw", centers, np.where(groups == "group_1", 1.0, 0.45))
    write_bigwig(DATA / "condition_b.bw", centers + 60, np.where(groups == "group_1", 0.65, 0.85))
    baseline = rng.lognormal(mean=2.0, sigma=0.5, size=len(centers))
    feature_a = rng.lognormal(mean=1.3, sigma=0.6, size=len(centers))
    feature_b = rng.normal(size=len(centers))
    response = 0.25 * np.log2(feature_a + 1) - 0.30 * feature_b + 0.08 * np.log2(baseline + 1) + rng.normal(0, 0.35, len(centers))
    pd.DataFrame({"baseline_signal": baseline, "feature_a": feature_a,
                  "feature_b": feature_b, "response": response}).to_csv(
                      DATA / "model_table.tsv", sep="\t", index=False)
    pd.DataFrame({"region_id": np.repeat([f"region_{i+1}" for i in range(len(centers))], 2),
                  "condition": np.tile(["reference", "perturbed"], len(centers)),
                  "response": np.column_stack([response, response + rng.normal(0.25, 0.2, len(centers))]).ravel()}).to_csv(
                      DATA / "measurements.tsv", sep="\t", index=False)
    pd.DataFrame({"region_id": [f"region_{i+1}" for i in range(len(centers))],
                  "category": groups, "feature_a": feature_a, "response": response}).to_csv(
                      DATA / "region_annotations.tsv", sep="\t", index=False)

    # A small featureCounts-like file and explicit sample sheet exercise the
    # raw-count normalization and differential-testing command.
    feature_ids = [f"feature_{i+1}" for i in range(80)]
    base_counts = rng.negative_binomial(15, 0.35, size=(80, 4))
    base_counts[:25, 2:] += rng.poisson(18, size=(25, 2))
    pd.DataFrame({
        "Geneid": feature_ids, "Chr": "chr1",
        "Start": np.arange(1000, 1000 + 80 * 200, 200),
        "End": np.arange(1100, 1100 + 80 * 200, 200),
        "Strand": ".", "Length": 100,
        "reference_1": base_counts[:, 0], "reference_2": base_counts[:, 1],
        "perturbed_1": base_counts[:, 2], "perturbed_2": base_counts[:, 3],
    }).to_csv(DATA / "featurecounts.tsv", sep="\t", index=False)
    pd.DataFrame({
        "count_column": ["reference_1", "reference_2", "perturbed_1", "perturbed_2"],
        "sample_id": ["ref_1", "ref_2", "pert_1", "pert_2"],
        "group": ["reference", "reference", "perturbed", "perturbed"],
    }).to_csv(DATA / "sample_sheet.tsv", sep="\t", index=False)
    pd.DataFrame({"Geneid": feature_ids,
                  "ref_1": np.log2(base_counts[:, 0] + 1),
                  "ref_2": np.log2(base_counts[:, 1] + 1),
                  "pert_1": np.log2(base_counts[:, 2] + 1),
                  "pert_2": np.log2(base_counts[:, 3] + 1)}).to_csv(
                      DATA / "log_expression.tsv", sep="\t", index=False)
    pd.DataFrame({"set": np.repeat(["rotation_program_1", "rotation_program_2"], 20),
                  "gene": feature_ids[:40]}).to_csv(DATA / "rotation_gene_sets.tsv", sep="\t", index=False)

    # A deterministic synthetic genome contains repeated anchor and target
    # sequences. Motifs use the common HOMER L-by-4 layout.
    genome = list("ACGT" * 25_000)
    for center in centers:
        genome[center - 3:center + 3] = list("TGTTTA")
        genome[center + 15:center + 21] = list("GCCGGC")
    (DATA / "synthetic.fa").write_text(">chr1\n" + "".join(genome) + "\n", encoding="utf-8")
    anchor_pwm = np.full((6, 4), 0.02); target_pwm = np.full((6, 4), 0.02)
    for position, base in enumerate("TGTTTA"): anchor_pwm[position, "ACGT".index(base)] = 0.94
    for position, base in enumerate("GCCGGC"): target_pwm[position, "ACGT".index(base)] = 0.94
    np.savetxt(DATA / "anchor.motif", anchor_pwm, fmt="%.4f", delimiter="\t")
    np.savetxt(DATA / "target.motif", target_pwm, fmt="%.4f", delimiter="\t")

    # Raw Cq values demonstrate that qPCR transformation is separate from
    # statistical plotting.
    pd.DataFrame({
        "sample": [f"sample_{i+1}" for i in range(12)],
        "group": ["reference"] * 6 + ["perturbed"] * 6,
        "target_ct": np.r_[rng.normal(24, .25, 6), rng.normal(22.8, .25, 6)],
        "reference_ct": rng.normal(20, .15, 12),
    }).to_csv(DATA / "qpcr_ct.tsv", sep="\t", index=False)

    # Generic enhancer-gene links, gene sets, selected-feature matrices, and
    # proteomics/network inputs exercise the higher-level analysis commands.
    enhancer_ids = [f"region_{i+1}" for i in range(len(centers))]
    gene_ids = [f"gene_{i+1}" for i in range(30)]
    link_rows = []
    for i, enhancer in enumerate(enhancer_ids):
        link_rows.append({"enhancer_id": enhancer, "gene": gene_ids[i % 30],
                          "link_weight": 0.3 + 0.7 * rng.random()})
    pd.DataFrame(link_rows).to_csv(DATA / "links.tsv", sep="\t", index=False)
    pd.DataFrame({"enhancer_id": enhancer_ids, "enhancer_response": response,
                  "occupancy": feature_a}).to_csv(DATA / "enhancer_values.tsv", sep="\t", index=False)
    gene_response = rng.normal(.15, .55, len(gene_ids))
    pd.DataFrame({"gene": gene_ids, "response_a": gene_response,
                  "response_b": -.35 * gene_response + rng.normal(0, .4, len(gene_ids))}).to_csv(
                      DATA / "gene_responses.tsv", sep="\t", index=False)
    pd.DataFrame({"set": np.repeat(["program_1", "program_2", "program_3"], 10),
                  "gene": gene_ids}).to_csv(DATA / "gene_sets.tsv", sep="\t", index=False)
    pd.DataFrame({"gene": gene_ids[:12], "motif": rng.normal(size=12),
                  "occupancy": rng.normal(size=12), "observed": rng.normal(size=12),
                  "program": np.tile(["program_1", "program_2"], 6)}).to_csv(
                      DATA / "selected_features.tsv", sep="\t", index=False)

    # Protein-level examples are deliberately short and artificial.
    protein_sequence = "MNYQ" * 50
    (DATA / "protein.fa").write_text(">synthetic_protein\n" + protein_sequence + "\n", encoding="utf-8")
    pd.DataFrame({"position": np.arange(1, len(protein_sequence)+1),
                  "score": np.clip(.55 + .35*np.sin(np.arange(len(protein_sequence))/17),0,1)}).to_csv(
                      DATA / "disorder.tsv", sep="\t", index=False)
    interaction = rng.normal(-.1, .35, (40, 50))
    np.savetxt(DATA / "interaction.tsv", interaction, delimiter="\t")
    np.savetxt(DATA / "interaction_reference.tsv", interaction + rng.normal(0, .08, interaction.shape), delimiter="\t")

    proteins = [f"protein_{i+1}" for i in range(18)]
    pd.DataFrame({"protein": proteins, "enrichment": rng.normal(1, .8, 18),
                  "significance": rng.uniform(1, 6, 18),
                  "category": np.tile(["complex_1", "complex_2", "other"], 6)}).to_csv(
                      DATA / "proteomics.tsv", sep="\t", index=False)
    pd.DataFrame({"source": proteins[:-1], "target": proteins[1:],
                  "score": rng.integers(500, 1000, 17)}).to_csv(DATA / "network_edges.tsv", sep="\t", index=False)
    pd.DataFrame({"chrom": ["chr1"], "start": [centers[0]-500], "end": [centers[0]+500],
                  "label": ["synthetic_feature"]}).to_csv(DATA / "features.bed", sep="\t", header=False, index=False)
    pd.DataFrame({"chrom": ["chr1"], "start": [centers[0]-80], "end": [centers[0]+80],
                  "label": ["target interval"]}).to_csv(DATA / "markers.bed", sep="\t", header=False, index=False)
    signal_counts = pd.DataFrame({"region_id": enhancer_ids,
                                  "sample_1": np.maximum(0, feature_a*10+rng.normal(0,1,len(feature_a))),
                                  "sample_2": np.maximum(0, feature_a*11+rng.normal(0,1,len(feature_a))),
                                  "sample_3": np.maximum(0, feature_a*8+rng.normal(0,1,len(feature_a)))})
    signal_counts.to_csv(DATA / "signal_counts.tsv", sep="\t", index=False)
    print(f"Synthetic inputs written under {DATA}")


if __name__ == "__main__":
    main()
