#!/usr/bin/env bash
# End-to-end smoke workflow using only artificial data.
# Run from the repository root after installing the package.
set -euo pipefail

python examples/make_synthetic_data.py
as-analyze-counts --config examples/count_analysis.yaml
as-score-motifs --config examples/motif_scoring.yaml
as-transform-bigwigs --config examples/bigwig_transform.yaml
as-build-signal-matrix --config examples/signal_matrix.yaml
as-call-signal-peaks --config examples/signal_peak_calling.yaml
as-build-feature-table --config examples/feature_table.yaml
as-transform-qpcr --config examples/qpcr_transform.yaml
as-aggregate-regulatory-links --config examples/regulatory_links.yaml
as-fit-elastic-net --config examples/elastic_net.yaml
as-analyze-gene-sets --config examples/gene_sets.yaml
as-analyze-gene-sets --config examples/gene_sets_rotation.yaml
as-plot-running-enrichment --config examples/running_enrichment.yaml
as-plot-genome-tracks --config examples/genome_tracks.yaml
as-plot-protein-map --config examples/protein_map.yaml
as-plot-interaction-map --config examples/interaction_map.yaml
as-plot-feature-matrix --config examples/feature_matrix.yaml
as-plot-proteomics-network --config examples/proteomics_network.yaml
as-calibrate-signal --config examples/signal_calibration.yaml
as-calibrate-signal --config examples/signal_calibration_tmmwsp.yaml
as-plot-overlap --config examples/overlap.yaml
as-plot-heatmaps --config examples/heatmap_grid.yaml
as-plot-profiles --config examples/profiles.yaml
as-plot-distributions --config examples/distribution_plot.yaml
as-fit-linear-model --config examples/linear_model.yaml
as-plot-association --config examples/association_plot.yaml
as-plot-prevalence --config examples/prevalence_plot.yaml
as-assemble-panels --config examples/panel_assembly.yaml

printf 'Synthetic workflow complete. Review examples/results/.\n'
