# Upstream data flow and hidden-processing checklist

This document describes the complete generic chain from common experimental
outputs to an assembled multi-panel figure. It is deliberately independent of
any particular manuscript, treatment, factor, or locus.

## 1. What this repository considers a raw input

The workflow begins at one of three experimentally meaningful handoff points:

- a featureCounts table containing raw integer counts;
- a bigWig containing already generated continuous genomic signal; or
- a table of raw qPCR Cq values.

FASTQ alignment, duplicate marking, and assay-specific bigWig generation are
not generalized here because aligner parameters, strandedness, fragment rules,
and spike-in strategies are experiment-specific and were not consistently
defined by the surveyed plotting workflow. If those steps are added later,
they should be separate commands with their own manifests.

## 2. featureCounts to normalized statistics table

`as-analyze-counts` reads raw counts using an explicit sample sheet. It applies
one declared expression filter, estimates TMM, TMMwsp, upper-quartile, or no
composition factors, fits a robust edgeR quasi-likelihood model, and writes:

- normalized CPM for retained features;
- condition means;
- tidy contrast results with log fold change, P value, and BH FDR;
- a combined BED/table-like analysis table;
- normalization factors and a filter audit.

This stage replaces the otherwise implicit jump from a featureCounts file to a
file named along the lines of “normalized.with_coordinates.with_stats.bed”.
Raw integer counts are the preferred input. A separately labeled
`pre_normalized_count_like` mode exists only to reproduce and audit legacy
pipelines that applied count models to already scaled values; it is not
presented as statistically equivalent to raw-count edgeR.

## 3. Count-derived scaling and replicate bigWigs

When normalized display tracks are required, scale factors can be copied from
the count-analysis output into `as-transform-bigwigs`. The command applies each
factor, combines replicates, and records the fixed output bin size. It does not
silently infer which count universe should determine normalization.

## 4. Signal matrices, centering, and peak calls

`as-build-signal-matrix` quantifies tracks around stable regions. It can locate
the rolling maximum for binding/occupancy assays or rolling minimum for
trough-centered bidirectional transcription. Each track receives independent
anchors, and all offsets are saved.

The same command exports declared per-region window means, sums, maxima, or
minima. These are the continuous occupancy/activity values joined into model
tables, so their genomic windows are recorded rather than silently
recalculated inside a model script.

`as-call-signal-peaks` is a distinct inferential/classification stage. It uses
a declared peak window, flank background, enrichment threshold, and optional
count-like Poisson rule. This produces recentered peak-positive and
peak-negative BED sets suitable for prevalence summaries and heatmap strata.

Heatmap smoothing and color transformation occur only during display. They do
not alter anchors, peak calls, or model inputs.

For display, a heatmap can retain fine central bins while averaging wider flank
windows and can order complete region classes by a declared median or mean
response. Rows within each class remain in their input order.

## 5. Motif scoring

`as-score-motifs` parses HOMER- or JASPAR-like PWMs, scans both orientations,
and optionally calibrates a softplus shift using an independently supplied
background-region set. It then:

1. finds the strongest anchor motif in a fixed search neighborhood;
2. recenters the local sequence window on that motif;
3. sums target-motif contributions within a fixed radius;
4. reports cumulative load, strongest score, and site count.

The exported raw loads can be joined to signal and count outputs. Any later
log transformation and standardization must be stated in the modeling YAML.

## 6. Master feature table

`as-build-feature-table` replaces ad hoc spreadsheet or script merges. Every
join declares keys, columns, join type, and expected cardinality. It can derive
replicate means, log ratios, log2(x+1), z scores, sums, and interactions. A row
audit makes losses or duplication visible.
Signal-universe cleanup can use declared IQR or central-quantile filters; their
row losses are included in the same audit.

## 7. Statistics and plots

Analysis-ready tables feed the OLS/HC3, association, distribution, prevalence,
profile, and heatmap commands. Tabular statistics are always saved separately
from graphical annotations. Plot-only trimming, winsorization, smoothing, and
color nonlinearities never modify the statistical input table.

## 8. qPCR

`as-transform-qpcr` calculates percent input or delta-delta-Ct relative
expression before plotting. `as-plot-distributions` then handles biological
replicate summaries, comparisons, correction families, and effect sizes.

## 9. Final assembly

`as-assemble-panels` places approved one-page PDFs into a fixed page while
preserving vector content. Missing panels fail rather than becoming blank or
stale. Input hashes and placement coordinates are retained.

## 10. Enhancer-gene propagation

`as-aggregate-regulatory-links` consumes a frozen link table and enhancer
measurements. It exports retained links before calculating a weighted mean,
weighted sum, unweighted mean, or top-link value. Link coverage and effective
link number remain available for sensitivity filtering and interpretation.

## 11. Gene-set programs

`as-analyze-gene-sets` either operates on a gene-response summary table or
passes a replicate-level continuous expression matrix to limma fry/mroast.
Program membership and the tested universe are supplied independently of the
plot, preventing gene lists from being embedded in plotting code.

## 12. Protein and interaction inputs

Protein maps begin with FASTA plus a per-residue disorder table. Interaction
maps begin with numeric position-by-position matrices. Domain boundaries,
mutations, smoothing, and summary intervals live in YAML. Proteomics networks
begin with a quantitative candidate table and a frozen interaction-edge list.
