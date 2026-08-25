#!/usr/bin/env Rscript
# Calculate edgeR composition factors for a numeric region-by-sample matrix.
suppressPackageStartupMessages(library(edgeR))
args <- commandArgs(trailingOnly=TRUE)
if (length(args) != 3) stop("usage: signal_calibration.R MATRIX METHOD OUTPUT")
x <- read.delim(args[[1]], check.names=FALSE)
m <- as.matrix(x); storage.mode(m) <- "double"
if (any(m < 0) || any(!is.finite(m))) stop("matrix must be finite and nonnegative")
d <- DGEList(counts=round(m))
d <- calcNormFactors(d, method=args[[2]])
# edgeR factors multiply library sizes.  Signal values are divided by the
# effective library sizes, so return factors on a geometric-mean-one scale.
effective <- d$samples$lib.size * d$samples$norm.factors
scale <- exp(mean(log(effective))) / effective
write.table(data.frame(sample=colnames(m), scale_factor=scale), args[[3]], sep="\t", quote=FALSE, row.names=FALSE)
