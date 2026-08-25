# AS_MGR_2026 analysis tools

This repository contains general-purpose commands for reproducible genomic
signal analysis, statistical modeling, scientific plots, and vector panel
assembly. The commands are intentionally independent of any manuscript,
dataset, gene, treatment, or directory convention.

## Design principles

- Inputs and outputs are explicit YAML fields.
- Stable region/sample identifiers are validated before data are aligned.
- Statistical pairing is never inferred from row order.
- Plot-only filtering is kept separate from statistical filtering.
- Transformations and standardization are recorded, not hidden.
- Every command writes a JSON manifest containing its configuration, command,
  software versions, input paths and hashes, and output paths.
- `--dry-run` prints normalized planned work without generating outputs.
- PDF and SVG outputs retain editable vector text and axes. Dense heatmap cells
  may be rasterized inside an otherwise vector PDF.

## Installation in WSL

```bash
git clone https://github.com/magnesiumdreamz/AS_MGR_2026.git
cd AS_MGR_2026
conda env create -f environment.yml
conda activate as_mgr_2026
python -m pip install -e .
```

If an existing Python environment already contains the dependencies:

```bash
python -m pip install -e .
```

## Commands

| Command | Purpose |
|---|---|
| `as-analyze-counts` | Convert raw featureCounts output into filtered, normalized CPM, group means, and robust edgeR quasi-likelihood statistics. |
| `as-transform-bigwigs` | Apply declared scale factors and combine bigWig replicates on a fixed genomic grid. |
| `as-build-signal-matrix` | Quantify bigWigs around regions; optionally recenter each track on a local rolling maximum or minimum. |
| `as-call-signal-peaks` | Derive local peak calls, enrichment metrics, and recentered positive/negative BED sets from a signal matrix. |
| `as-score-motifs` | Find the strongest anchor motif and calculate calibrated cumulative motif loads in a declared local window. |
| `as-build-feature-table` | Join counts, motif, occupancy, and annotation tables with validated cardinality and explicit derived fields. |
| `as-transform-qpcr` | Convert raw ChIP-qPCR or RT-qPCR Cq values to percent input or relative expression. |
| `as-aggregate-regulatory-links` | Join enhancer measurements to weighted enhancer-gene links and export gene-level aggregates and link-accounting diagnostics. |
| `as-fit-elastic-net` | Run covariate-adjusted independent HC3 screens and repeated nested elastic-net validation for correlated predictors. |
| `as-analyze-gene-sets` | Run summary-level gene-set tests or replicate-aware limma fry/mroast rotation tests and create compact bubble plots. |
| `as-calibrate-signal` | Estimate UQ/TMM/TMMwsp signal factors, optionally calibrate to an independent count scale, and combine replicate groups. |
| `as-plot-heatmaps` | Plot aligned heatmap columns with fixed scales, group boundaries, and an optional group-median summary strip. |
| `as-plot-profiles` | Plot mean, median, trimmed-mean, or winsorized-mean signal profiles with optional smoothing. |
| `as-plot-genome-tracks` | Render aligned, smoothed bigWig tracks with shared experiment scales, genomic positions, features, and target intervals. |
| `as-plot-distributions` | Create violin, box, or mean/SEM plots with explicitly paired or unpaired tests and effect sizes. |
| `as-fit-linear-model` | Fit multivariable OLS with HC3 errors, declared transformations/interactions, and repeated held-out validation. |
| `as-plot-association` | Plot a continuous association with Spearman rho, P value, bootstrap CI, and an HC3 trend line. |
| `as-plot-prevalence` | Create categorical bar, pie, or donut summaries and export counts/fractions. |
| `as-plot-overlap` | Calculate exact two- or three-set membership and render a compact overlap diagram. |
| `as-plot-feature-matrix` | Plot aligned selected-gene or selected-feature blocks with independent scales. |
| `as-plot-protein-map` | Plot protein domains, deletions/mutations, disorder propensity, and amino-acid composition enrichment. |
| `as-plot-interaction-map` | Plot pairwise interaction matrices, mutant-reference differences, and domain contribution summaries. |
| `as-plot-proteomics-network` | Plot a quantitative proteomics screen and a reproducible interaction network from a supplied edge table. |
| `as-run-motif-enrichment` | Run HOMER de novo motif enrichment against an explicit matched background and record the external command. |
| `as-plot-running-enrichment` | Calculate a weighted pre-ranked running-enrichment curve with permutation NES, P value, and FDR. |
| `as-assemble-panels` | Place one-page panel PDFs into a fixed-size vector-preserving figure. |

Every command uses the same interface:

```bash
as-plot-distributions --config examples/distribution_plot.yaml --dry-run
as-plot-distributions --config examples/distribution_plot.yaml
```

The module form works without installing entry points:

```bash
PYTHONPATH=src python -m as_mgr.distribution_plot \
  --config examples/distribution_plot.yaml --dry-run
```

## Recommended workflow

1. Put immutable raw inputs outside the result directory.
2. Convert raw counts or Cq values into documented analysis measurements.
3. Quantify continuous tracks, call/recenter signal peaks, and score motifs as
   required by the analysis design.
4. Aggregate regulatory links or test gene sets only after their universes and
   filters have been exported.
5. Assemble an analysis-ready feature table through validated ID-based joins.
6. Copy an example YAML file and edit only paths, column names, and declared
   analysis choices.
7. Run with `--dry-run`.
8. Run normally and retain the manifest and tabular outputs with the figure.
9. Review saved statistics separately from graphical annotations.
10. Assemble approved panel PDFs only after every source panel is final.

## Data conventions

### Genomic regions

BED-like input is zero-based and half-open: chromosome, start, end. A stable ID
column is strongly recommended. Optional group labels define contiguous visual
strata but do not create biological replicates.

### Experimental measurements

Tidy long-form tables are preferred: one row per observation, one group column,
one numeric value column, and an explicit biological-sample ID when observations
are paired. Wide tables are accepted for convenience.

### Independent units

The commands do not decide whether rows represent biological replicates,
technical replicates, enhancers, genes, or patients. The analyst must choose a
test whose unit and dependence assumptions match the experiment.

## End-to-end data flow

The toolkit now covers the formerly implicit transitions between common file
types:

```text
featureCounts + sample sheet
        |
        v
filtered counts + normalization factors + edgeR statistics
        |
        +--------------------------+
        |                          |
        v                          v
normalized feature table     scaled/averaged bigWigs
        |                          |
        |                          v
        |                matrices + signal-derived anchors
        |                          |
FASTA + PWMs                      v
        |                 peak calls / heatmaps / profiles
        v                          |
anchor-centered motif loads ------+
        |
        v
validated model table
        |
        +--> OLS/HC3 or nested elastic net
        +--> enhancer-gene aggregation
        +--> gene-set rotation/summary tests
        |
        v
statistics -> plots -> vector panel assembly
```

Read [docs/UPSTREAM_DATA_FLOW.md](docs/UPSTREAM_DATA_FLOW.md) for the rationale,
assumptions, and handoff files at each stage.

## Agentic use

Agents should read `AGENTS.md`, inspect the relevant example, call `--dry-run`,
and preserve all manifests. YAML configurations are intentionally declarative,
so agents can propose changes as small, reviewable diffs. Outputs never depend
on a hidden working directory.

## Validation

```bash
python -m compileall src
pytest -q
```

The test suite creates synthetic data and checks command outputs; it does not
contain or require biological data.
