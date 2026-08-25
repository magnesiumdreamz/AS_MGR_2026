# Reusable operation survey

The toolkit was designed after surveying an existing multi-panel genomic figure
workflow. The recurring computational operations were distilled as follows.
This document describes operation classes only; it does not map them to any
specific paper, panel, locus, or biological conclusion.

## Raw count processing

Raw featureCounts tables require an explicit sample sheet, expression filter,
library-composition normalization, replicate-aware design, and declared
contrasts. Normalized CPM values are descriptive outputs; edgeR
quasi-likelihood tests operate on raw counts. The toolkit exports both rather
than treating a precomputed statistics BED as an unexplained starting point.

## Analysis-table construction

Coordinates and stable feature identifiers are carried through every stage.
Count statistics, motif scores, peak calls, and continuous signal summaries are
joined with declared keys and cardinality validation. Derived ratios and
transformations are named and exported before modeling.

## Continuous genomic signal

1. Read stable genomic regions.
2. Quantify continuous bigWig signal in fixed bins.
3. Optionally search near the original region center for a rolling-window
   maximum (typical for binding assays) or minimum (useful for trough-centered
   bidirectional transcription).
4. Save exact selected anchors and offsets.
5. Requantify a final, wider matrix around those anchors.
6. Export declared region-level window summaries for modeling.
7. Verify identical region identities before aligning assays.

Normalized replicate tracks can first be multiplied by declared scale factors
and averaged or summed on a fixed grid. The grid resolution and treatment of
missing signal are recorded in the output manifest.

## Signal-derived peak classes

A local rolling maximum, flank background, fold-enrichment threshold, and
optional count-like Poisson criterion produce peak-positive and peak-negative
BED sets. The exact recentered coordinate and every call metric are exported.

## Anchor-centered motif architecture

1. Scan a fixed neighborhood for the strongest anchor-motif occurrence.
2. Record the chosen coordinate and its offset from the original region center.
3. Scan target motifs within a declared radius of that anchor.
4. Sum calibrated, orientation-aware site scores to obtain cumulative load.
5. Export strongest-site and site-count summaries as diagnostics.

Raw motif loads remain untransformed. Log transformation or standardization,
when scientifically justified, is declared separately in the model config.

## Spatial summaries

Heatmaps display individual regions while profiles summarize rows at every
position. Robust profiles may trim or winsorize regional extremes before
averaging. Smoothing follows summarization and changes display only.

## Categorical prevalence

Count declared classes, divide by the full declared universe, and save both
counts and fractions. A bar, pie, or donut is a display choice; the underlying
summary is identical.

## Continuous feature models

1. Assemble one independent observational unit per row.
2. Apply declared transformations.
3. Standardize declared predictors.
4. Create declared interactions.
5. Fit OLS and calculate HC3 heteroskedasticity-robust uncertainty.
6. Repeat held-out validation with scaling estimated inside training folds.
7. Export coefficients, intervals, fit diagnostics, held-out results, and
   predictions independently of the plot.

## Replicate and distribution plots

One command supports violin, box, and mean/SEM displays. Pairing requires a
sample identifier. Paired Wilcoxon tests report paired rank-biserial effects;
unpaired Mann-Whitney tests report unpaired rank-biserial effects; Welch tests
report standardized mean differences. Multiple-testing correction is applied
within the explicitly supplied comparison family.

Raw qPCR Cq values are first transformed into percent input or delta-delta-Ct
relative expression. Technical-replicate aggregation, when used, is declared
separately from the biological-replicate statistics.

## Assembly

Approved one-page vector panels are placed into a declared fixed-size layout.
Missing sources cause failure. A placement table and input hashes provide an
auditable link between component PDFs and the assembled page.

## Regulatory links and selected-feature summaries

Enhancer-gene links are filtered before aggregation, then normalized within
gene when a weighted mean is requested. The retained link table includes raw
weights, within-gene fractions, maximum contribution, and effective link
number. Selected-feature panels consume this exported table and preserve one
row order across architecture, predicted-response, and observed-response
blocks.

## Correlated predictor screens

Repeated nested elastic-net validation treats baseline covariates as
unpenalized adjustments through training-fold residualization. Scaling and
hyperparameter selection occur inside each training fold. Independent OLS/HC3
tests and elastic-net selection frequencies are exported separately because
they answer different questions.

## Gene programs

Summary-level tests report median effects and explicitly distinguish
self-contained from competitive comparisons. When replicate-level expression
is available, limma fry or mroast rotation tests preserve the sample design.
The tested universe, gene-set membership, contrast, set size, P value, and FDR
are retained in tabular form before graphical display.

## Protein and proteomics panels

Protein domain maps combine an immutable FASTA, per-residue disorder scores,
declared domains, and declared mutations. Pairwise interaction matrices are
smoothed only for display; domain contributions use unsmoothed values.
Proteomics screens accept a frozen interaction-edge table so a future database
release cannot silently alter the displayed network.

## Source-artwork boundary

Western blots, stained gels, microscopy images, structural renderings made in
specialized molecular-graphics software, and conceptual mechanism drawings
remain source artwork. They can be assembled and hashed, but the toolkit does
not invent raw-image processing or quantitative analyses that were not defined
in the upstream workflow.
