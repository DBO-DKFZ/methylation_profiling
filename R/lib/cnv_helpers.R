library(sesame)
library(conumee2)
library(BiocParallel)

# Total (methylated + unmethylated) intensities per probe, for the samples in `keep_keys`.
load_intensities <- function(idat_dir, keep_keys, workers = config$workers) {
  batch_mats <- list()
  for (d in list.dirs(idat_dir, full.names = TRUE, recursive = FALSE)) {
    cat("Processing batch:", basename(d), "...\n")
    grn <- list.files(d, pattern = "_Grn\\.idat$", recursive = TRUE, full.names = TRUE)
    prefixes <- sub("_Grn\\.idat$", "", grn)
    keep <- basename(prefixes) %in% keep_keys
    if (!any(keep)) {
      cat("  No samples in this batch pass QC/diagnosis filter, skipping\n")
      next
    }
    cat("  Loading", sum(keep), "of", length(prefixes), "samples\n")
    # openSesame with func returning a same-length vector per sample yields a probes x samples matrix.
    batch_mats[[basename(d)]] <- openSesame(prefixes[keep],
                                            prep = "QCDPB",
                                            BPPARAM = MulticoreParam(workers = workers),
                                            func = totalIntensities)
    cat("  Total so far:", sum(vapply(batch_mats, ncol, integer(1))), "\n")
  }

  # All EPICv1 (or all EPICv2) batches share the same probe set, so cbind directly.
  mat <- do.call(cbind, batch_mats)
  rm(batch_mats); gc(verbose = FALSE)
  cat("Intensity matrix:", nrow(mat), "probes x", ncol(mat), "samples\n")
  mat
}

run_cnv_analysis <- function(intensity_mat, array_type, nevus_keys) {
  # conumee2 only supports hg38 for EPICv2; EPIC v1 must use hg19.
  genome <- if (array_type == "EPICv2") "hg38" else "hg19"
  cat("Creating annotation for", array_type, "(", genome, ")...\n")
  anno <- CNV.create_anno(array_type = array_type, genome = genome, chrXY = FALSE)

  # CNV.load auto-strips EPICv2 probe suffixes (e.g. _TC21) only for single numeric vectors, not for matrices;
  # collapse here so the rownames match the annotation.
  if (array_type == "EPICv2") {
    intensity_mat <- betasCollapseToPfx(intensity_mat)
  }

  ref_idx <- which(colnames(intensity_mat) %in% nevus_keys)
  cat("Reference samples:", length(ref_idx), "\n")

  ref_data <- CNV.load(intensity_mat[, ref_idx, drop = FALSE])

  cat("Running CNV analysis for", ncol(intensity_mat), "samples...\n")
  results <- list()
  for (i in seq_len(ncol(intensity_mat))) {
    sample_id <- colnames(intensity_mat)[i]
    if (i %% 50 == 0) cat(sprintf("  [%d/%d]\n", i, ncol(intensity_mat)))

    tryCatch({
      query <- CNV.load(intensity_mat[, i, drop = FALSE])

      # Exclude current sample from reference if it's a nevus
      if (sample_id %in% nevus_keys) {
        ref_idx_excl <- ref_idx[colnames(intensity_mat)[ref_idx] != sample_id]
        ref_excl <- CNV.load(intensity_mat[, ref_idx_excl, drop = FALSE])
        x <- CNV.fit(query, ref_excl, anno)
      } else {
        x <- CNV.fit(query, ref_data, anno)
      }
      x <- CNV.bin(x)
      x <- CNV.segment(x)

      segs <- CNV.write(x, what = "segments")[[1]]
      segs$length <- segs$loc.end - segs$loc.start
      total_length <- sum(segs$length)

      threshold <- 0.1
      altered <- abs(segs$seg.mean) > threshold
      gained <- segs$seg.mean > threshold
      lost <- segs$seg.mean < -threshold

      results[[sample_id]] <- data.table(
        sample = sample_id,
        fga = sum(segs$length[altered]) / total_length,
        gain_fraction = sum(segs$length[gained]) / total_length,
        loss_fraction = sum(segs$length[lost]) / total_length,
        total_burden = sum(abs(segs$seg.mean) * segs$length) / total_length,
        n_events = sum(altered)
      )

    }, error = function(e) {
      cat("  FAILED", sample_id, ":", conditionMessage(e), "\n")
    })
  }

  rbindlist(results)
}

merge_meta <- function(dt, sample_map) {
  dt <- merge(dt, sample_map[, .(sentrix_key, slideId)],
              by.x = "sample", by.y = "sentrix_key", all.x = TRUE)
  attach_diagnosis(dt, id_col = "slideId")
}

# Run CNV analysis on both arrays against a given nevus reference, merge with metadata, and write the output CSV.
run_cnv_for_reference <- function(mat_v1, mat_v2, nevus_keys, sample_map, genome_csv) {
  res_v1 <- run_cnv_analysis(mat_v1, "EPIC",   nevus_keys)
  res_v1[, array := "EPICv1"]

  res_v2 <- run_cnv_analysis(mat_v2, "EPICv2", nevus_keys)
  res_v2[, array := "EPICv2"]

  burden <- merge_meta(rbind(res_v1, res_v2), sample_map)
  cat("Results:", nrow(burden), "genome-level rows\n")

  fwrite(burden, genome_csv)
  cat("Saved", genome_csv, "\n")
  invisible(burden)
}
