library(data.table)
library(yaml)

config <- read_yaml("../config.yaml")

# Absolute paths are returned as-is; relative paths are resolved against project root.
# Assumes scripts are run with R/ as the working directory.
path <- function(key) {
  p <- config$paths[[key]]
  if (substr(p, 1, 1) == "/") p else paste0("../", p)
}

# Per-analysis subdirs are derived from the output roots (mirrors python/config.py),
# so the directory layout lives in one place rather than in per-analysis config keys.
results_dir <- function(...) file.path(path("results"), ...)
plots_dir   <- function(...) file.path(path("plots"), ...)

# Cross-language analysis dir (written here, also read by python/ml/features/markers.py and python/ml/correlation.py).
CNV_BURDEN_DIR <- results_dir("cnv_burden")

load_betas <- function(betas_path, keep_suffix = FALSE) {
  cat("Reading", betas_path, "...\n")
  betas <- fread(betas_path, header = TRUE)

  cpg_ids <- if (keep_suffix) betas[[1]] else sub("_.*", "", betas[[1]])

  drop_cols <- c(1)
  if ("genome_coordinates" %in% colnames(betas)) {
    drop_cols <- c(drop_cols, which(colnames(betas) == "genome_coordinates"))
  }
  betas <- betas[, -drop_cols, with = FALSE]

  if (anyDuplicated(cpg_ids)) {
    cat("Aggregating duplicate CpGs by mean...\n")
    betas <- as.data.table(betas)[, lapply(.SD, mean, na.rm = TRUE), by = .(cpg_id = cpg_ids)]
    cpg_ids <- betas$cpg_id
    betas[, cpg_id := NULL]
  }

  betas <- as.matrix(betas)
  rownames(betas) <- cpg_ids
  cat("Dimensions:", nrow(betas), "probes x", ncol(betas), "samples\n")
  return(betas)
}

# CpGs (genome coordinates) selected by a task's raw-CpG model, as exported from its checkpoint by
# `python -m python.ml.export_cpgs`.
load_selected_cpgs <- function(task) {
  cpgs <- fread(path(sprintf("selected_cpgs_%s", task)))$genome_coordinates
  stopifnot(length(cpgs) > 0)
  cat("Selected CpGs (", task, "):", length(cpgs), "\n")
  cpgs
}

# Lazily-loaded metadata table (read once, cached).
.meta_cache <- NULL
get_meta <- function() {
  if (is.null(.meta_cache)) {
    .meta_cache <<- fread(path("meta_data"))
  }
  .meta_cache
}

# Merge a sample-level table with metadata diagnosis, filter to chosen diagnoses, and apply the canonical factor order.
attach_diagnosis <- function(dt, id_col = "slideId",
                             keep = c("IM", "NIM", "NV"),
                             levels_order = keep) {
  meta <- get_meta()
  dt[[id_col]] <- as.character(dt[[id_col]])
  if ("diagnosis" %in% colnames(dt)) dt[, diagnosis := NULL]
  dt <- merge(dt,
              meta[, .(slideId = as.character(slideId),
                       diagnosis = groupedPrimaryDiagnosisPatho)],
              by.x = id_col, by.y = "slideId", all.x = TRUE)
  dt <- dt[diagnosis %in% keep]
  dt$diagnosis <- factor(dt$diagnosis, levels = levels_order)
  dt
}

# Add the covariates the DMR model adjusts for, keeping the row order of `dt`: age, sex and recruitment centre from
# the metadata, and array version from which per-platform beta matrix holds the sample.
attach_covariates <- function(dt, id_col = "slideId") {
  ids <- as.character(dt[[id_col]])
  meta <- get_meta()[match(ids, as.character(slideId))]
  v1_samples <- colnames(fread(path("betas_v1"), nrows = 0))[-1]
  v2_samples <- colnames(fread(path("betas_v2"), nrows = 0))[-1]
  stopifnot(all(ids %in% c(v1_samples, v2_samples)))
  dt[, `:=`(age    = meta$approxAge,
            sex    = factor(meta$gender),
            center = factor(meta$clinic),
            array  = factor(fifelse(ids %in% v2_samples, "EPICv2", "EPICv1")))]
  stopifnot(!anyNA(dt[, .(age, sex, center, array)]))
  dt
}

# Read a CSV that already has a `diagnosis` column written by a compute script and re-apply the factor levels (CSV strips them).
read_diagnosis_csv <- function(csv_path, levels_order = c("IM", "NIM", "NV")) {
  dt <- fread(csv_path)
  dt <- dt[diagnosis %in% levels_order]
  dt$diagnosis <- factor(dt$diagnosis, levels = levels_order)
  dt
}

# AJCC stage -> therapeutic group code. Mirrors AJCC_ORDER in python/ml/ajcc.py — keep the two in sync.
AJCC_ORDER <- c("0" = 0, "IA" = 1, "IB" = 2, "IIA" = 3, "IIB" = 4, "IIC" = 4,
                "IIIA" = 5, "IIIB" = 5, "IIIC" = 5)

# Combined AJCC-stage display label per therapeutic group code, ordered by code (4 -> "IIB/C", 5 -> "III").
# Sub-stages sharing a Roman numeral are shortened, since the spelled-out form does not fit a panel's tick labels:
# to the numeral alone when the group holds every sub-stage of it, otherwise to the numeral plus the letters.
# Mirrors grouped_ajcc_labels() in python/ml/ajcc.py — keep the two in sync.
grouped_ajcc_labels <- function() {
  tapply(names(AJCC_ORDER), AJCC_ORDER, function(stages) {
    numeral <- substr(stages[1], 1, nchar(stages[1]) - 1)
    if (length(stages) == 1 || !all(startsWith(stages, numeral))) {
      paste(stages, collapse = "/")
    } else if (all(AJCC_ORDER[startsWith(names(AJCC_ORDER), numeral)] == AJCC_ORDER[[stages[1]]])) {
      numeral
    } else {
      paste0(stages[1], paste0("/", substring(stages[-1], nchar(numeral) + 1), collapse = ""))
    }
  })
}

# Merge a sample-level table with its therapeutic group (grouped AJCC label from metadata), keeping only IM/NIM samples
# with a valid AJCC stadium and ordering the label factor by group code. R counterpart of load_ajcc_metadata() in
# python/ml/ajcc.py; used for the ordinal task, analogous to attach_diagnosis for the classification task.
attach_therapeutic_group <- function(dt, id_col = "slideId") {
  meta <- get_meta()
  dt[[id_col]] <- as.character(dt[[id_col]])
  if ("therapeutic_group" %in% colnames(dt)) dt[, therapeutic_group := NULL]

  labels <- grouped_ajcc_labels()
  code <- AJCC_ORDER[toupper(trimws(as.character(meta[["AJCC stadium"]])))]
  meta_tg <- data.table(slideId = as.character(meta$slideId),
                        diagnosis = meta$groupedPrimaryDiagnosisPatho,
                        therapeutic_group = labels[as.character(code)])
  meta_tg <- meta_tg[diagnosis %in% c("IM", "NIM") & !is.na(therapeutic_group),
                     .(slideId, therapeutic_group)]

  dt <- merge(dt, meta_tg, by.x = id_col, by.y = "slideId", all.x = FALSE)
  dt$therapeutic_group <- factor(dt$therapeutic_group, levels = unname(labels))
  dt
}

