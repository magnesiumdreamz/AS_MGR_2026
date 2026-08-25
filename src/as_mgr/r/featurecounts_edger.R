#!/usr/bin/env Rscript

# General featureCounts-to-edgeR workflow.
#
# This file is called by `as-analyze-counts`; most users should edit the YAML
# configuration rather than this R code.  The comments below explain each
# substantive operation so readers unfamiliar with RNA-seq statistics can
# follow how raw counts become the reported analysis table.

suppressPackageStartupMessages({
  library(edgeR) # Negative-binomial count models and normalization.
  library(yaml)  # Reads the same declarative YAML used by the Python commands.
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1) stop("Usage: featurecounts_edger.R CONFIG.yaml")
cfg <- yaml::read_yaml(args[[1]])

# Read featureCounts without changing punctuation in sample names.  By default
# featureCounts has six annotation columns followed by one raw-count column per
# sample.  A different number can be declared for compatible count tables.
tab <- read.delim(cfg$input, check.names = FALSE, stringsAsFactors = FALSE,
                  comment.char = "")
nmeta <- if (is.null(cfg$metadata_columns)) 6L else as.integer(cfg$metadata_columns)
if (ncol(tab) <= nmeta) stop("The count table has no columns after metadata_columns")
metadata <- tab[, seq_len(nmeta), drop = FALSE]
feature_id_column <- if (is.null(cfg$feature_id_column)) names(metadata)[1] else cfg$feature_id_column
if (!(feature_id_column %in% names(metadata))) stop("feature_id_column is absent from metadata")

# The sample sheet makes experimental meaning explicit and avoids inferring
# conditions from filenames.  count_column is the input-table column;
# sample_id is the readable output name; group defines the model.
samples <- read.delim(cfg$sample_sheet, check.names = FALSE,
                      stringsAsFactors = FALSE)
needed <- c("count_column", "sample_id", "group")
if (!all(needed %in% names(samples))) stop("sample_sheet requires count_column, sample_id, group")
if (!all(samples$count_column %in% names(tab))) {
  stop("Missing count columns: ", paste(setdiff(samples$count_column, names(tab)), collapse = ", "))
}
counts <- as.matrix(tab[, samples$count_column, drop = FALSE])
storage.mode(counts) <- "numeric"
input_scale <- if (is.null(cfg$input_scale)) "raw_counts" else cfg$input_scale
if (!(input_scale %in% c("raw_counts", "pre_normalized_count_like"))) {
  stop("input_scale must be raw_counts or pre_normalized_count_like")
}
if (any(!is.finite(counts)) || any(counts < 0)) stop("count-like input must be finite and nonnegative")
if (input_scale == "raw_counts" && any(counts != floor(counts))) {
  stop("raw_counts input must contain integers")
}
colnames(counts) <- samples$sample_id
feature_id <- as.character(metadata[[feature_id_column]])
if (anyDuplicated(feature_id)) stop("feature_id_column must uniquely identify features")
rownames(counts) <- feature_id
group <- factor(samples$group, levels = unique(samples$group))

# When standard featureCounts coordinate names are available, write them first
# so the normalized product is directly usable as a BED-like table. Remaining
# metadata, including the stable feature ID, follow without information loss.
coordinate_names <- c("Chr", "Start", "End")
if (all(coordinate_names %in% names(metadata))) {
  metadata <- metadata[, c(coordinate_names, setdiff(names(metadata), coordinate_names)), drop = FALSE]
}

# Build an edgeR container before filtering.  filterByExpr uses library sizes,
# replicate structure, and group membership to identify features with enough
# information for reliable testing.  A simple minimum-count rule is also
# available when a transparent fixed threshold is preferred.
y0 <- DGEList(counts = counts, group = group)
filter_cfg <- cfg$filter
filter_method <- if (is.null(filter_cfg) || is.null(filter_cfg$method)) "filter_by_expr" else filter_cfg$method
if (filter_method == "filter_by_expr") {
  min_count <- if (is.null(filter_cfg$min_count)) 10 else as.numeric(filter_cfg$min_count)
  keep <- filterByExpr(y0, group = group, min.count = min_count)
} else if (filter_method == "minimum_count") {
  min_count <- if (is.null(filter_cfg$min_count)) 10 else as.numeric(filter_cfg$min_count)
  min_samples <- if (is.null(filter_cfg$min_samples)) 2L else as.integer(filter_cfg$min_samples)
  keep <- rowSums(counts >= min_count) >= min_samples
} else if (filter_method == "none") {
  keep <- rep(TRUE, nrow(counts))
} else stop("Unknown filter method: ", filter_method)
if (sum(keep) < 3) stop("Fewer than three features passed the declared filter")

# Subset before normalization so weak rows do not dominate composition-factor
# estimation.  keep.lib.sizes=FALSE recomputes library sizes on retained rows,
# matching the conventional edgeR workflow.
y <- y0[keep, , keep.lib.sizes = FALSE]
norm_method <- if (is.null(cfg$normalization)) "TMMwsp" else cfg$normalization
method_map <- c(TMM = "TMM", TMMwsp = "TMMwsp", upperquartile = "upperquartile", none = "none")
if (!(norm_method %in% names(method_map))) stop("Unknown normalization: ", norm_method)
if (input_scale == "pre_normalized_count_like" && norm_method != "none") {
  stop("pre_normalized_count_like requires normalization: none")
}
y <- calcNormFactors(y, method = unname(method_map[[norm_method]]))

# A no-intercept design gives one coefficient per group.  Contrasts can then be
# written naturally as numerator minus denominator.  Robust quasi-likelihood
# fitting reduces sensitivity to genes or regions with unusual dispersion.
design <- model.matrix(~0 + group)
colnames(design) <- levels(group)
use_robust <- if (is.null(cfg$robust)) TRUE else isTRUE(cfg$robust)
y <- estimateDisp(y, design, robust = use_robust)
fit <- glmQLFit(y, design, robust = use_robust)

# CPM values are normalized by the effective library size.  They are useful
# for plots and descriptive summaries; the QL model above is fit to counts,
# not to these CPM values.
norm_cpm <- cpm(y, normalized.lib.sizes = TRUE, log = FALSE)
colnames(norm_cpm) <- samples$sample_id
group_means <- sapply(levels(group), function(g) rowMeans(norm_cpm[, group == g, drop = FALSE]))
if (is.vector(group_means)) group_means <- matrix(group_means, ncol = 1,
                                                  dimnames = list(rownames(norm_cpm), levels(group)))

# Evaluate every declared contrast, retaining one tidy row per feature and
# contrast.  BH FDR is calculated by edgeR within each contrast.
de_parts <- list()
for (i in seq_along(cfg$contrasts)) {
  item <- cfg$contrasts[[i]]
  vector <- rep(0, ncol(design)); names(vector) <- colnames(design)
  vector[[item$numerator]] <- 1
  vector[[item$denominator]] <- -1
  test <- glmQLFTest(fit, contrast = vector)
  result <- topTags(test, n = Inf, sort.by = "none")$table
  result$feature_id <- rownames(result)
  result$contrast <- item$name
  result$numerator <- item$numerator
  result$denominator <- item$denominator
  de_parts[[i]] <- result[, c("feature_id", "contrast", "numerator", "denominator",
                              "logFC", "logCPM", "F", "PValue", "FDR")]
}
de <- do.call(rbind, de_parts)

# Write separate machine-readable products instead of forcing downstream plots
# to parse a single very wide table.
prefix <- cfg$output_prefix
dir.create(dirname(prefix), recursive = TRUE, showWarnings = FALSE)
write.table(cbind(metadata[keep, , drop = FALSE], as.data.frame(norm_cpm)),
            paste0(prefix, ".normalized_counts.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(data.frame(feature_id = rownames(group_means), group_means, check.names = FALSE),
            paste0(prefix, ".group_means.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
write.table(de, paste0(prefix, ".differential.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

# The analysis table is the convenient BED/table-like product used by many
# plots.  Contrast-specific fields receive the contrast name as a suffix.
analysis <- cbind(metadata[keep, , drop = FALSE], as.data.frame(group_means, check.names = FALSE))
for (contrast_name in unique(de$contrast)) {
  block <- de[de$contrast == contrast_name, c("feature_id", "logFC", "logCPM", "F", "PValue", "FDR")]
  block <- block[match(feature_id[keep], block$feature_id), ]
  for (field in c("logFC", "logCPM", "F", "PValue", "FDR")) {
    analysis[[paste0(field, "_", contrast_name)]] <- block[[field]]
  }
}
write.table(analysis, paste0(prefix, ".analysis_table.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

factor_table <- data.frame(sample_id = samples$sample_id, group = samples$group,
                           library_size = y$samples$lib.size,
                           normalization_factor = y$samples$norm.factors,
                           effective_library_size = y$samples$lib.size * y$samples$norm.factors,
                           normalization_method = norm_method)
write.table(factor_table, paste0(prefix, ".normalization_factors.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
audit <- data.frame(input_features = nrow(counts), retained_features = sum(keep),
                    removed_features = sum(!keep), filter_method = filter_method,
                    normalization = norm_method, robust_ql = use_robust,
                    input_scale = input_scale)
write.table(audit, paste0(prefix, ".filter_audit.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)

# Record the statistical runtime separately because the Python manifest cannot
# discover versions inside the R process that performed the fit.
r_session <- data.frame(component = c("R", "edgeR", "yaml"),
                        version = c(as.character(getRversion()),
                                    as.character(packageVersion("edgeR")),
                                    as.character(packageVersion("yaml"))))
write.table(r_session, paste0(prefix, ".r_session.tsv"),
            sep = "\t", quote = FALSE, row.names = FALSE)
