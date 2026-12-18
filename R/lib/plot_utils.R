library(ggplot2)
library(ggpubr)
library(reshape2)
library(data.table)

cell_type_palette <- unlist(config$colors$cell_type)
diagnosis_palette <- unlist(config$colors$diagnosis)
# Keyed by display label ("Hospital 1"), not by the `hospital1` identifier.
hospital_palette  <- setNames(unlist(config$colors$hospital),
                              sub("^hospital", "Hospital ", names(config$colors$hospital)))
array_palette     <- unlist(config$colors$array)

# Therapeutic groups, keyed by the display label. Colors mirrors THERAPEUTIC_COLORS in python/config.py.
therapeutic_palette <- local({
  colors <- c(`0` = unname(diagnosis_palette[["NIM"]]), unlist(config$colors$therapeutic))
  labels <- grouped_ajcc_labels()
  setNames(unname(colors[names(labels)]), unname(labels))
})

# --- Shared manuscript style -------------------------------------------------
# Mirrors the style python/visualization.py applies from the same config$figure block, so panels drawn in either
# language composite into one figure without rescaling.
fig_cfg   <- config$figure
MM_PER_IN <- 25.4

# ggplot2 sizes line widths and text in mm, the guidelines in pt; `.pt` converts.
fig_lw         <- fig_cfg$line_width / .pt
fig_annot_size <- fig_cfg$small_size / .pt

# First family from the config list this machine can resolve; matplotlib picks from the same list, so the choice has
# to be one both toolchains see.
fig_font <- local({
  hit <- intersect(unlist(fig_cfg$font_family), unique(systemfonts::system_fonts()$family))
  if (length(hit) == 0) {
    warning("No family from config$figure$font_family is installed; using the device default sans.")
    return("sans")
  }
  hit[1]
})

# Size in inches for a figure destined for the `slot` column width of an assembled panel figure. `height_mm` overrides
# `aspect` for panels whose height grows with the number of rows plotted; the height is capped at a full page.
panel_size <- function(slot = "half", aspect = 0.75, height_mm = NULL) {
  width_mm <- fig_cfg$panel_mm[[slot]]
  if (is.null(width_mm)) {
    stop("Unknown panel slot '", slot, "'; config$figure$panel_mm has: ",
         paste(names(fig_cfg$panel_mm), collapse = ", "))
  }
  if (is.null(height_mm)) height_mm <- width_mm * aspect
  list(width  = width_mm / MM_PER_IN,
       height = min(height_mm, fig_cfg$max_height_mm) / MM_PER_IN)
}

# theme_classic in the shared typography.
theme_manuscript <- function(base_size = fig_cfg$base_size) {
  theme_classic(base_size = base_size, base_family = fig_font) +
    theme(
      axis.text        = element_text(color = "black", size = base_size),
      axis.line        = element_line(linewidth = fig_lw, color = "black"),
      axis.ticks       = element_line(linewidth = fig_lw, color = "black"),
      legend.key.size  = grid::unit(3, "mm"),
      legend.margin    = margin(0, 0, 0, 0),
      strip.background = element_blank(),
      strip.text       = element_text(size = base_size, face = "bold"),
      plot.title       = element_text(size = base_size, hjust = 0)
    )
}

# ggsave at a panel slot's size through cairo_pdf, which embeds `fig_font` instead of substituting at view time.
ggsave_panel <- function(filename, plot, slot = "half", aspect = 0.75, height_mm = NULL) {
  sz <- panel_size(slot, aspect, height_mm)
  ggsave(filename, plot, width = sz$width, height = sz$height, device = cairo_pdf)
  cat("Saved", filename, "\n")
}

# Boxplot of `y_col` by diagnosis, optionally faceted by `facet_col`. `df` must contain a `diagnosis` column plus the
# named y column (and the facet column, if used). For a wide-form helper, see make_facet_boxplot.
make_diagnosis_boxplot <- function(df, y_col, y_label, filename,
                                   facet_col = NULL, jitter = FALSE,
                                   test_method = "kruskal.test",
                                   slot = "half", aspect = 0.75) {
  p <- ggplot(df, aes(x = diagnosis, y = .data[[y_col]], fill = diagnosis)) +
    geom_boxplot(outlier.size = 0.3, linewidth = fig_lw) +
    scale_fill_manual(values = diagnosis_palette) +
    stat_compare_means(method = test_method, label = "p.format", size = fig_annot_size) +
    theme_manuscript() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1), legend.position = "none") +
    labs(x = NULL, y = y_label)
  if (jitter) p <- p + geom_jitter(width = 0.15, alpha = 0.3, size = 0.3)
  if (!is.null(facet_col)) {
    p <- p + facet_wrap(reformulate(facet_col), scales = "free_y")
  }
  ggsave_panel(filename, p, slot = slot, aspect = aspect)
}

# Wide-form convenience wrapper: melt `measure_cols` and facet by the variable.
make_facet_boxplot <- function(df, measure_cols, filename,
                               id_vars = c("slideId", "array", "diagnosis"),
                               facet_label = "cell_type", value_label = "fraction",
                               metric_labels = NULL,
                               slot = "full", aspect = 0.75) {
  df_long <- as.data.table(melt(df, id.vars = id_vars, measure.vars = measure_cols,
                                variable.name = facet_label, value.name = "value"))
  if (!is.null(metric_labels)) {
    df_long[[facet_label]] <- factor(df_long[[facet_label]],
                                     levels = measure_cols, labels = metric_labels)
  }
  make_diagnosis_boxplot(df_long, y_col = "value", y_label = value_label,
                         filename = filename, facet_col = facet_label,
                         slot = slot, aspect = aspect)
}

# Stacked mean cell-type fractions per group. `group_col` selects the x-axis grouping (a factor column on `df`, whose
# levels set the bar order): "diagnosis" for the classification task, "therapeutic_group" for the ordinal one.
make_stacked_bar <- function(df, cell_types, filename, group_col = "diagnosis",
                             slot = "half", aspect = 0.75, legend = TRUE) {
  means <- df[, lapply(.SD, mean, na.rm = TRUE), by = group_col, .SDcols = cell_types]
  df_long <- melt(means, id.vars = group_col, variable.name = "cell_type", value.name = "fraction")
  ordered_levels <- intersect(names(cell_type_palette), as.character(unique(df_long$cell_type)))
  df_long$cell_type <- factor(df_long$cell_type, levels = rev(ordered_levels))
  p <- ggplot(df_long, aes(x = .data[[group_col]], y = fraction, fill = cell_type)) +
    geom_bar(stat = "identity", position = "stack") +
    scale_fill_manual(values = cell_type_palette, breaks = ordered_levels) +
    theme_manuscript() +
    labs(x = NULL, y = "Mean fraction", fill = "Cell type")
  # `legend = FALSE` for the second of two bars sharing a figure: same cell types, so one legend serves both.
  if (!legend) p <- p + theme(legend.position = "none")
  ggsave_panel(filename, p, slot = slot, aspect = aspect)
}

# Scatter with regression line and a Spearman rho/p annotation. `color_col` colors points by a categorical column
# (e.g. "diagnosis"); if NULL, points are uniformly black. `abline` adds y=x for chronological-age plots.
make_correlation_scatter <- function(df, x_col, y_col, filename,
                                     x_label = x_col, y_label = y_col,
                                     title = NULL, color_col = NULL,
                                     abline = FALSE,
                                     slot = "half", aspect = 0.85) {
  rho <- cor.test(df[[x_col]], df[[y_col]], method = "spearman")
  aes_obj <- if (is.null(color_col))
    aes(x = .data[[x_col]], y = .data[[y_col]])
  else
    aes(x = .data[[x_col]], y = .data[[y_col]], color = .data[[color_col]])

  p <- ggplot(df, aes_obj) + geom_point(alpha = 0.7, size = 0.5)
  if (!is.null(color_col)) p <- p + scale_color_manual(values = diagnosis_palette)
  if (abline) p <- p + geom_abline(slope = 1, intercept = 0, linewidth = fig_lw,
                                   linetype = "dashed", color = "grey40")
  p <- p +
    geom_smooth(method = "lm", se = FALSE,
                color = if (is.null(color_col)) "firebrick" else "black",
                linewidth = fig_lw) +
    annotate("text", x = -Inf, y = Inf, hjust = -0.1, vjust = 1.5, size = fig_annot_size,
             label = sprintf("Spearman rho = %.3f\np = %.2e",
                             rho$estimate, rho$p.value)) +
    theme_manuscript() +
    labs(title = title, x = x_label, y = y_label)
  ggsave_panel(filename, p, slot = slot, aspect = aspect)
}
