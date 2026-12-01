# Export Seurat v2 slots without loading Seurat or converting normalized assays.
# Invoked by prepare_replication.py; the binary buffers are temporary.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
out <- args[2L]
h1 <- readRDS(args[1L])
raw <- attr(h1, "raw.data", exact = TRUE)
stopifnot(identical(as.character(class(raw)), "dgCMatrix"))
dn <- attr(raw, "Dimnames", exact = TRUE)
dimensions <- attr(raw, "Dim", exact = TRUE)
meta <- attr(h1, "meta.data", exact = TRUE)
barcodes <- dn[[2L]]
stopifnot(length(dn[[1L]]) == dimensions[1L], length(barcodes) == dimensions[2L],
          !anyDuplicated(barcodes), !anyNA(barcodes), !anyDuplicated(rownames(meta)),
          all(rownames(meta) %in% barcodes), identical(rownames(meta), as.character(meta$barcode_check)),
          all(c("sampleid", "batch", "p3_dist_3", "K3", "timepoint", "nUMI", "total_counts",
                "joint_classification_global") %in% names(meta)),
          all(meta$timepoint == "d0"), all(meta$joint_classification_global == "SNG_Singlet"))
# Preserve source order, names, and all retained features, including zero columns.
write.csv(data.frame(gene = dn[[1L]]), file.path(out, "genes.csv"), row.names = FALSE)
write.csv(data.frame(cell = barcodes), file.path(out, "raw_cells.csv"), row.names = FALSE)
write.csv(data.frame(cell = rownames(meta), donor = as.character(meta$sampleid),
                     batch = as.character(meta$batch), cluster = as.character(meta$p3_dist_3),
                     K3 = as.character(meta$K3),
                     timepoint = as.character(meta$timepoint), nUMI = meta$nUMI,
                     total_counts = meta$total_counts), file.path(out, "metadata.csv"), row.names = FALSE)
i <- attr(raw, "i", exact = TRUE)
p <- attr(raw, "p", exact = TRUE)
x <- attr(raw, "x", exact = TRUE)
stopifnot(is.integer(i), is.integer(p), length(x) == length(i), length(p) == length(barcodes) + 1L,
          tail(p, 1L) == length(x), p[1L] == 0L, !is.unsorted(p),
          min(i) >= 0L, max(i) < dimensions[1L])
writeBin(i, file.path(out, "i.i32"), size = 4L, endian = "little")
writeBin(p, file.path(out, "p.i32"), size = 4L, endian = "little")
# Validate before integer conversion; avoid copying the entire double buffer.
con <- file(file.path(out, "x.i32"), "wb")
for (start in seq.int(1L, length(x), by = 1000000L)) {
    block <- x[start:min(start + 999999L, length(x))]
    stopifnot(all(is.finite(block)), min(block) >= 0, max(block) <= .Machine$integer.max,
              all(block == trunc(block)))
    writeBin(as.integer(block), con, size = 4L, endian = "little")
}
close(con)
