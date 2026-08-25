#!/usr/bin/env Rscript
# Replicate-aware gene-set rotation tests used by as-analyze-gene-sets.
# The Python wrapper validates file arguments and records provenance.  This R
# helper deliberately contains only the limma-specific calculation.
suppressPackageStartupMessages({library(limma); library(yaml)})
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 2) stop("usage: gene_set_rotation.R CONFIG.yaml OUTPUT.tsv")
cfg <- read_yaml(args[[1]])
sep_for <- function(path) ifelse(grepl("\\.(tsv|txt)$", path, ignore.case=TRUE), "\t", ",")
expr <- read.delim(cfg$expression_matrix, check.names=FALSE, sep=sep_for(cfg$expression_matrix))
samples <- read.delim(cfg$sample_sheet, check.names=FALSE, sep=sep_for(cfg$sample_sheet))
gene_col <- ifelse(is.null(cfg$gene_column), names(expr)[1], cfg$gene_column)
sample_col <- cfg$sample_column; condition_col <- cfg$condition_column
missing_samples <- setdiff(samples[[sample_col]], names(expr))
if (length(missing_samples)) stop(paste("expression columns absent:", paste(missing_samples, collapse=", ")))
y <- as.matrix(expr[, samples[[sample_col]], drop=FALSE]); storage.mode(y) <- "double"
rownames(y) <- as.character(expr[[gene_col]])
condition <- factor(samples[[condition_col]])
design <- model.matrix(~0 + condition); colnames(design) <- levels(condition)

# Read GMT or a two-column membership table.
if (grepl("\\.gmt$", cfg$gene_sets, ignore.case=TRUE)) {
  lines <- strsplit(readLines(cfg$gene_sets), "\t")
  sets <- lapply(lines, function(x) x[-c(1,2)]); names(sets) <- vapply(lines, `[[`, character(1), 1)
} else {
  membership <- read.delim(cfg$gene_sets, sep=sep_for(cfg$gene_sets), check.names=FALSE)
  set_col <- ifelse(is.null(cfg$set_column), "set", cfg$set_column)
  member_col <- ifelse(is.null(cfg$membership_gene_column), "gene", cfg$membership_gene_column)
  sets <- split(as.character(membership[[member_col]]), membership[[set_col]])
}
index <- ids2indices(sets, rownames(y), remove.empty=TRUE)
method <- ifelse(is.null(cfg$rotation_method), "fry", cfg$rotation_method)
rows <- list()
for (contrast_name in names(cfg$contrasts)) {
  contrast <- makeContrasts(contrasts=cfg$contrasts[[contrast_name]], levels=design)
  gene_fit <- contrasts.fit(lmFit(y, design), contrast)
  result <- if (method == "mroast") {
    mroast(y, index=index, design=design, contrast=contrast,
           nrot=ifelse(is.null(cfg$nrot), 9999, cfg$nrot), set.statistic="mean", seed=ifelse(is.null(cfg$seed), 1, cfg$seed))
  } else {
    fry(y, index=index, design=design, contrast=contrast, robust=TRUE)
  }
  result$gene_set <- rownames(result); result$contrast <- contrast_name
  result$median_response <- vapply(result$gene_set, function(name) {
    median(gene_fit$coefficients[index[[name]], 1], na.rm=TRUE)
  }, numeric(1))
  result$direction_score <- result$median_response
  rows[[contrast_name]] <- result
}
out <- do.call(rbind, rows); rownames(out) <- NULL
write.table(out, args[[2]], sep="\t", quote=FALSE, row.names=FALSE)
