source("lib/utils.R")
source("lib/cnv_helpers.R")

meta <- get_meta()
sample_map <- fread(path("methylation_samples_cleaned"))

# Fold sets, each read from cv_folds__<set>.csv (written by python/ml/export_folds.py) and written with its own prefix:
#   * classification — the patient-stratified k-fold split (`--task classification`). Its sole purpose is to keep a
#     validation *nevus* out of its own nevus reference. The ordinal k-fold task (IM/NIM only) has no nevi among its
#     samples, so it never uses these files.
#   * loho — leave-one-hospital-out (`--cv loho`), task-independent. The reference holds the other hospitals' nevi only,
#     so no held-out sample — nevus or not, either task — is scored against its own hospital's nevi.
# Optional positional args pick a subset of sets (e.g. `Rscript analysis/cnv_burden_per_fold.R loho`), so adding one set
# does not recompute the others' (hours-long) files; with none, every set runs. A `set:folds` arg (e.g. `loho:4,5`) runs
# only those folds of the set, so its folds (~15 h each) can be split across parallel jobs.
FOLD_SETS <- c(classification = "", loho = "loho_")
cli <- commandArgs(trailingOnly = TRUE)
cli_sets <- sub(":.*", "", cli)
stopifnot(all(cli_sets %in% names(FOLD_SETS)))
if (length(cli_sets)) FOLD_SETS <- FOLD_SETS[cli_sets]
cli_folds <- setNames(lapply(cli, function(a) if (grepl(":", a)) as.integer(strsplit(sub("^[^:]*:", "", a), ",")[[1]])),
                      cli_sets)

folds_by_set <- lapply(names(FOLD_SETS), function(fold_set) {
  folds_path <- results_dir("classifier", "cv", sprintf("cv_folds__%s.csv", fold_set))
  folds <- fread(folds_path)
  folds[, slideId := as.character(slideId)]
  cat("Loaded", nrow(folds), "fold assignments across", length(unique(folds$val_fold)), "folds from", folds_path, "\n")
  folds
})
names(folds_by_set) <- names(FOLD_SETS)

# Union analysis set (all train+val slides across all folds of every selected set).
all_slides <- unique(unlist(lapply(folds_by_set, `[[`, "slideId")))
analysis_keys <- sample_map[as.character(slideId) %in% all_slides, sentrix_key]
cat("Analysis sample set:", length(analysis_keys), "sentrix keys (all fold slides)\n")

# Load IDAT intensities once per array type — reused across all folds of every set.
cat("=== Loading EPICv1 intensities (one-time) ===\n")
mat_v1 <- load_intensities(path("idat_v1_dir"), analysis_keys)
cat("=== Loading EPICv2 intensities (one-time) ===\n")
mat_v2 <- load_intensities(path("idat_v2_dir"), analysis_keys)

out_dir <- CNV_BURDEN_DIR
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Per-fold CNV analysis: rebuild nevus reference from training-fold nevi only.
for (fold_set in names(FOLD_SETS)) {
  folds <- folds_by_set[[fold_set]]
  n_folds <- length(unique(folds$val_fold))
  fold_ids <- cli_folds[[fold_set]]
  if (is.null(fold_ids)) fold_ids <- sort(unique(folds$val_fold))
  stopifnot(all(fold_ids %in% folds$val_fold))
  # Score only this set's slides (CNV is per sample against the reference, so the union adds nothing but runtime).
  set_keys <- sample_map[as.character(slideId) %in% folds$slideId, sentrix_key]
  set_v1 <- mat_v1[, colnames(mat_v1) %in% set_keys, drop = FALSE]
  set_v2 <- mat_v2[, colnames(mat_v2) %in% set_keys, drop = FALSE]
  for (k in fold_ids) {
    cat(sprintf("\n=== %s fold %d/%d ===\n", fold_set, k + 1, n_folds))

    train_slides_k <- folds[val_fold != k, slideId]
    nevus_slides_k <- meta[as.character(slideId) %in% train_slides_k &
                             groupedPrimaryDiagnosisPatho == "NV", as.character(slideId)]
    nevus_keys_k <- sample_map[as.character(slideId) %in% nevus_slides_k, sentrix_key]
    cat("Fold", k, "training-fold nevus reference:", length(nevus_keys_k), "samples\n")

    run_cnv_for_reference(
      set_v1, set_v2, nevus_keys_k, sample_map,
      genome_csv = file.path(out_dir, sprintf("cnv_burden_results_%sfold%d.csv", FOLD_SETS[[fold_set]], k))
    )
    gc(verbose = FALSE)
  }
  rm(set_v1, set_v2); gc(verbose = FALSE)
}

cat("Done.\n")
