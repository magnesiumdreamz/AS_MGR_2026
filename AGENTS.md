# Agent instructions

This repository contains reusable scientific-analysis commands. Agents should:

1. Run commands from the repository root in WSL.
2. Prefer YAML configuration files for multi-parameter plotting commands.
3. Never infer column names, experimental pairing, statistical direction, or
   reference groups. Read the supplied configuration and validate it.
4. Write new results to a new output directory. Do not overwrite raw inputs.
5. Preserve the JSON run manifest created by each command. It records the
   command, package versions, input hashes, configuration, and outputs.
6. Run `python -m compileall src` and `pytest` after changing code.
7. Use synthetic or de-identified data in examples and tests.
8. Keep biological interpretation outside these scripts. These commands report
   estimates and diagnostics; they do not decide what a result means.

For an unfamiliar task, start with `README.md`, then inspect the matching file
in `examples/`. Every public command supports `--help` and `--dry-run`.

When starting from raw experimental handoff files, prefer this dependency
order and do not skip a stage merely because a similarly named precomputed
table already exists:

1. `as-analyze-counts` or `as-transform-qpcr`.
2. `as-transform-bigwigs` when count-derived display scaling is required.
3. `as-build-signal-matrix`, followed by `as-call-signal-peaks` when classes or
   recentered peak sets are required.
4. `as-score-motifs` for sequence-derived features.
5. `as-build-feature-table` for validated joins and derived fields.
6. `as-aggregate-regulatory-links` before any gene-level aggregation.
7. `as-fit-linear-model`, `as-fit-elastic-net`, or
   `as-analyze-gene-sets` for declared inferential analyses.
8. Plotting and finally `as-assemble-panels`.

Before reusing an output, compare its manifest input hashes and configuration
against the requested analysis. A matching filename is not proof of matching
provenance.
