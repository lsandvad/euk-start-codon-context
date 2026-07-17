#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(bayesplot)
  library(ggplot2)
  library(ggrepel)
})

analysis_root <- Sys.getenv("ANALYSIS_ROOT", unset = getwd())
results_dir <- Sys.getenv("RESULTS_DIR", unset = file.path(analysis_root, "results"))
out_dir <- file.path(results_dir, "figure_components")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

figure_font <- "Helvetica"
forest_label_size <- 12.3
forest_axis_title_size <- 14.5
forest_axis_text_size <- 12.0
combined_axis_title_size <- 24.0
combined_axis_text_size <- 18.0

group_order <- c(
  "Vertebrates", "Other animals", "Fungi", "Monocots",
  "Dicots", "Lycophyte", "Protists/other"
)
group_labels <- c(
  "Vertebrates" = "Vertebrates",
  "Other animals" = "Invertebrates",
  "Fungi" = "Fungi",
  "Monocots" = "Monocots",
  "Dicots" = "Dicots",
  "Lycophyte" = "Lycophyte",
  "Protists/other" = "Protists"
)
group_colors <- c(
  "Vertebrates" = "#d95f8d",
  "Other animals" = "#66a61e",
  "Fungi" = "#d73027",
  "Monocots" = "#1f9bcf",
  "Dicots" = "#253494",
  "Lycophyte" = "#41b6c4",
  "Protists/other" = "#f28e2b"
)

model_order <- c(
  "phase_null",
  "nucleotide_site",
  "amino_acid",
  "nucleotide_site_plus_amino_acid",
  "extended_xcg"
)
model_labels <- c(
  "phase_null" = "Null",
  "nucleotide_site" = "NT",
  "amino_acid" = "AA",
  "nucleotide_site_plus_amino_acid" = "NT+AA",
  "extended_xcg" = "NT+AA+XCG"
)
commonality_order <- c("unique_nucleotide_site", "unique_amino_acid", "shared_overlap")
commonality_labels <- c(
  "unique_nucleotide_site" = "Unique NT",
  "unique_amino_acid" = "Unique AA",
  "shared_overlap" = "Shared"
)
nme_compatible <- c("A", "G", "C", "S", "T", "P", "V")

bayesplot::color_scheme_set("blue")
base_theme <- bayesplot::bayesplot_theme_get() +
  theme(
    text = element_text(family = figure_font),
    plot.title = element_blank(),
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  )


# Read a generated CSV summary and stop with a clear message if it is missing.
read_required <- function(path) {
  if (!file.exists(path)) {
    stop("Missing required file: ", path)
  }
  read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}


# Read a posterior draw matrix written by the Python fitting scripts.
read_draw_matrix <- function(path) {
  if (!file.exists(path)) {
    stop("Missing posterior draw matrix: ", path)
  }
  as.matrix(read.csv(path, stringsAsFactors = FALSE, check.names = FALSE))
}


# Save one manuscript component figure in the shared output directory.
save_plot <- function(plot, filename, width, height) {
  ggsave(
    file.path(out_dir, filename),
    plot,
    width = width,
    height = height,
    dpi = 300,
    bg = "white"
  )
}


# Return display labels for taxonomic groups while preserving unknown labels.
display_group <- function(group) {
  group_chr <- as.character(group)
  labels <- group_labels[group_chr]
  labels[is.na(labels)] <- group_chr[is.na(labels)]
  unname(labels)
}


# Return the A/T/G/C plotting order used inside each nucleotide-position block.
block_parameter_order <- function(labels) {
  nts <- c("A", "T", "G", "C")
  unlist(lapply(labels, function(label) paste0(label, nts)), use.names = FALSE)
}


# Return compact nucleotide labels for repeated codon-position blocks.
block_nt_labels <- function(labels) {
  nts <- c("A", "T", "G", "C")
  unlist(lapply(labels, function(label) nts), use.names = FALSE)
}


# Draw a bayesplot interval forest from a posterior draw matrix.
mcmc_interval_plot <- function(
  draw_path,
  filename,
  xlab,
  width,
  height,
  separators_after = NULL,
  text_size = forest_label_size,
  top_to_bottom_order = NULL,
  top_to_bottom_labels = NULL,
  left_block_labels = NULL,
  nme_marker = FALSE,
  axis_text_x_size = forest_axis_text_size,
  axis_title_x_size = forest_axis_title_size,
  left_block_label_size = 4.3,
  separator_linewidth = 0.5,
  outer_size = 0.65,
  inner_size = 2.4,
  point_size = 3.8
) {
  draws <- read_draw_matrix(draw_path)
  axis_labels <- NULL

  if (!is.null(top_to_bottom_order)) {
    missing_cols <- setdiff(top_to_bottom_order, colnames(draws))
    if (length(missing_cols) > 0) {
      stop(
        "Requested parameters are missing from draws: ",
        paste(missing_cols, collapse = ", ")
      )
    }
    draws <- draws[, rev(top_to_bottom_order), drop = FALSE]
    if (!is.null(top_to_bottom_labels)) {
      axis_labels <- rev(top_to_bottom_labels)
    }
  }

  n_pars <- ncol(draws)
  p <- bayesplot::mcmc_intervals(
    draws,
    prob = 0.5,
    prob_outer = 0.9,
    point_est = "median",
    outer_size = outer_size,
    inner_size = inner_size,
    point_size = point_size
  ) +
    labs(x = xlab, y = NULL) +
    base_theme +
    theme(
      axis.text.y = element_text(size = text_size, family = figure_font),
      axis.text.x = element_text(size = axis_text_x_size, family = figure_font),
      axis.title.x = element_text(size = axis_title_x_size, family = figure_font),
      plot.margin = margin(8, 8, 8, 18)
    )

  parameter_levels <- levels(p$data$parameter)
  if (!is.null(axis_labels)) {
    if (length(axis_labels) != length(parameter_levels)) {
      stop("axis label count does not match number of plotted parameters.")
    }
    p <- p + scale_y_discrete(labels = setNames(axis_labels, parameter_levels))
  }

  if (!is.null(separators_after) && length(separators_after) > 0) {
    sep_data <- data.frame(yintercept = n_pars - separators_after + 0.5)
    p <- p +
      geom_hline(
        data = sep_data,
        aes(yintercept = yintercept),
        inherit.aes = FALSE,
        linetype = "dotted",
        linewidth = separator_linewidth,
        color = "#8c8c8c"
      )
  }

  x_min <- min(p$data$ll, na.rm = TRUE)
  x_max <- max(p$data$hh, na.rm = TRUE)
  x_span <- x_max - x_min
  left_limit <- x_min
  left_extension_needed <- FALSE

  if (!is.null(left_block_labels)) {
    missing_anchors <- setdiff(left_block_labels$parameter, parameter_levels)
    if (length(missing_anchors) > 0) {
      stop(
        "Block labels refer to parameters not found in plot levels: ",
        paste(missing_anchors, collapse = ", ")
      )
    }
    left_block_labels$parameter <- factor(
      left_block_labels$parameter,
      levels = parameter_levels
    )
    left_block_labels$x <- x_min - 0.15 * x_span
    left_limit <- min(left_limit, min(left_block_labels$x) - 0.04 * x_span)
    left_extension_needed <- TRUE
    p <- p +
      geom_text(
        data = left_block_labels,
        aes(x = x, y = parameter, label = label),
        inherit.aes = FALSE,
        hjust = 1,
        fontface = "bold",
        family = figure_font,
        size = left_block_label_size,
        color = "#3f3f3f"
      )
  }

  if (nme_marker) {
    marker_x <- x_min - 0.10 * x_span
    marker_data <- data.frame(
      parameter = factor(intersect(nme_compatible, parameter_levels), levels = parameter_levels),
      x = marker_x
    )
    left_limit <- min(left_limit, marker_x - 0.03 * x_span)
    left_extension_needed <- TRUE
    p <- p +
      geom_point(
        data = marker_data,
        aes(x = x, y = parameter),
        inherit.aes = FALSE,
        shape = 15,
        size = 2.4,
        color = "#222222"
      )
  }

  if (left_extension_needed) {
    p <- p +
      scale_x_continuous(limits = c(left_limit, x_max)) +
      coord_cartesian(clip = "off")
  }

  save_plot(p, filename, width, height)
}


# Return the simple manuscript theme used by non-bayesplot panels.
theme_manuscript <- function(base_size = 13) {
  theme_classic(base_size = base_size, base_family = figure_font) +
    theme(
      axis.text = element_text(color = "black", family = figure_font),
      axis.title = element_text(family = figure_font),
      legend.position = "none"
    )
}


# Write TIS position-model interval figures from posterior draw matrices.
plot_tis_figures <- function() {
  draw_dir <- file.path(results_dir, "tis_position", "mcmc_interval_draws")
  mcmc_interval_plot(
    file.path(draw_dir, "tis_neg3_purine_draws.csv"),
    "tis_neg3_purine_contrast.png",
    "R minus Y corrected clr tilt, log2 scale (90% HDI)",
    width = 7.6,
    height = 4.6,
    top_to_bottom_order = c("Global", group_order),
    top_to_bottom_labels = c("Global", display_group(group_order))
  )
  mcmc_interval_plot(
    file.path(draw_dir, "tis_universal_focal_tilts_draws.csv"),
    "tis_focal_universal_effects.png",
    "Corrected clr tilt, log2 scale (90% HDI)",
    width = 7.2,
    height = 3.5
  )
}


# Write codon-2 model-comparison and commonality component panels.
plot_codon2_model_summary_figures <- function() {
  codon_dir <- file.path(results_dir, "codon2_models")
  cv_dir <- file.path(results_dir, "codon2_cv")
  model_fit <- subset(
    read_required(file.path(codon_dir, "codon2_comp_model_comparison.csv")),
    quantity == "weighted_logratio_r2" & model %in% model_order
  )
  model_fit$model_label <- factor(
    model_labels[model_fit$model],
    levels = unname(model_labels[model_order])
  )
  p_r2 <- ggplot(model_fit, aes(x = median, y = model_label)) +
    geom_vline(xintercept = 0, color = "#c7c7c7", linewidth = 0.55) +
    geom_linerange(
      aes(xmin = hdi90_low, xmax = hdi90_high),
      linewidth = 1.25,
      color = "#5f93ad"
    ) +
    geom_point(size = 3.5, shape = 21, fill = "#c7dbef", color = "#064b8e") +
    labs(x = "Weighted log-ratio R2 (90% HDI)", y = NULL) +
    theme_manuscript() +
    theme(
      axis.text.y = element_text(size = combined_axis_text_size),
      axis.text.x = element_text(size = combined_axis_text_size),
      axis.title.x = element_text(size = combined_axis_title_size),
      panel.grid.major.x = element_line(color = "#e5e5e5", linewidth = 0.45)
    )
  save_plot(p_r2, "codon2_model_r2.png", 7.6, 4.0)

  pairwise <- read_required(file.path(cv_dir, "codon2_comp_cv_pairwise_differences.csv"))
  cv_rows <- lapply(model_order, function(model) {
    if (model == "phase_null") {
      return(data.frame(model = model, delta_elpd = 0, se = 0))
    }
    row <- pairwise[
      pairwise$model_a == model & pairwise$model_b == "phase_null",
      ,
      drop = FALSE
    ]
    if (nrow(row) != 1) {
      stop("Missing CV comparison against phase_null for model: ", model)
    }
    data.frame(model = model, delta_elpd = row$elpd_diff_a_minus_b[1], se = row$se[1])
  })
  cv <- do.call(rbind, cv_rows)
  cv$model_label <- factor(model_labels[cv$model], levels = unname(model_labels[model_order]))
  p_cv <- ggplot(cv, aes(x = delta_elpd, y = model_label)) +
    geom_vline(xintercept = 0, color = "#c7c7c7", linewidth = 0.55) +
    geom_linerange(
      aes(xmin = delta_elpd - se, xmax = delta_elpd + se),
      linewidth = 1.15,
      color = "#5f93ad"
    ) +
    geom_point(size = 3.5, shape = 21, fill = "#c7dbef", color = "#064b8e") +
    labs(x = "Delta ELPD relative to Null (mean +/- SE)", y = NULL) +
    theme_manuscript() +
    theme(
      axis.text.y = element_text(size = combined_axis_text_size),
      axis.text.x = element_text(size = combined_axis_text_size),
      axis.title.x = element_text(size = combined_axis_title_size),
      panel.grid.major.x = element_line(color = "#e5e5e5", linewidth = 0.45)
    )
  save_plot(p_cv, "codon2_cv_delta_elpd.png", 7.6, 4.0)

  common <- subset(
    read_required(file.path(codon_dir, "codon2_comp_commonality.csv")),
    component == "commonality_r2" & name %in% commonality_order
  )
  common$component_label <- factor(
    commonality_labels[common$name],
    levels = unname(commonality_labels[commonality_order])
  )
  p_common <- ggplot(common, aes(x = median, y = component_label)) +
    geom_vline(xintercept = 0, color = "#c7c7c7", linewidth = 0.55) +
    geom_linerange(
      aes(xmin = hdi90_low, xmax = hdi90_high),
      linewidth = 1.25,
      color = "#5f93ad"
    ) +
    geom_point(size = 3.5, shape = 21, fill = "#c7dbef", color = "#064b8e") +
    labs(x = "Contribution to weighted log-ratio R2 (90% HDI)", y = NULL) +
    theme_manuscript() +
    theme(
      axis.text.y = element_text(size = 12.6),
      axis.text.x = element_text(size = 12.2),
      axis.title.x = element_text(size = 15.0),
      panel.grid.major.x = element_line(color = "#e5e5e5", linewidth = 0.45)
    )
  save_plot(p_common, "codon2_commonality.png", 7.4, 3.2)
}


# Write codon-2 coefficient and phylogenetic bayesplot interval panels.
plot_codon2_interval_figures <- function() {
  codon_draw_dir <- file.path(results_dir, "codon2_models", "mcmc_interval_draws")
  phylo_dir <- file.path(results_dir, "codon2_phylo")
  phylo_draw_dir <- file.path(phylo_dir, "mcmc_interval_draws")

  position_labels <- c("+4", "+5", "+6")
  left_labels <- data.frame(
    label = position_labels,
    parameter = paste0(position_labels, "T"),
    stringsAsFactors = FALSE
  )
  mcmc_interval_plot(
    file.path(codon_draw_dir, "codon2_nucleotide_effects_draws.csv"),
    "codon2_nucleotide_effects.png",
    "Effect on codon-2 log enrichment (90% HDI)",
    width = 8.4,
    height = 7.0,
    separators_after = c(4, 8),
    text_size = 16.2,
    top_to_bottom_order = block_parameter_order(position_labels),
    top_to_bottom_labels = block_nt_labels(position_labels),
    left_block_labels = left_labels,
    axis_title_x_size = combined_axis_title_size,
    axis_text_x_size = combined_axis_text_size,
    left_block_label_size = 5.6,
    separator_linewidth = 0.9
  )
  mcmc_interval_plot(
    file.path(codon_draw_dir, "codon2_amino_acid_effects_draws.csv"),
    "codon2_amino_acid_effects.png",
    "Effect on codon-2 log enrichment (90% HDI)",
    width = 8.4,
    height = 7.0,
    text_size = 16.0,
    nme_marker = TRUE,
    axis_title_x_size = combined_axis_title_size,
    axis_text_x_size = combined_axis_text_size
  )
  mcmc_interval_plot(
    file.path(phylo_draw_dir, "codon2_phylo_effect_draws.csv"),
    "codon2_phylo_summary.png",
    "Weighted log-ratio R2 or R2 difference (90% HDI)",
    width = 8.4,
    height = 4.3,
    text_size = 12.0
  )

  phylo <- read_required(file.path(phylo_dir, "codon2_compositional_phylo_effect_summary.csv"))
  phylo <- phylo[order(phylo$lambda_median), ]
  phylo$plot_label <- factor(phylo$plot_label, levels = phylo$plot_label)
  p_lambda <- ggplot(phylo, aes(x = lambda_median, y = plot_label)) +
    geom_errorbar(
      aes(xmin = lambda_hdi90_low, xmax = lambda_hdi90_high),
      orientation = "y",
      width = 0.08,
      linewidth = 0.9,
      color = "#555555"
    ) +
    geom_point(size = 3.0, color = "#2b6cb0") +
    scale_x_continuous(limits = c(-0.02, 1.02)) +
    labs(x = "Pagel's lambda, posterior median and 90% HDI", y = NULL) +
    theme_bw(base_size = 13, base_family = figure_font)
  save_plot(p_lambda, "codon2_pagel_lambda.png", 7.4, 4.8)
}


# Return the legend grob from a ggplot object.
plot_legend <- function(plot) {
  grob <- ggplotGrob(plot)
  legend_index <- which(vapply(grob$grobs, function(x) x$name, character(1)) == "guide-box")
  if (length(legend_index) == 0) {
    return(NULL)
  }
  grob$grobs[[legend_index[1]]]
}


# Write the supplementary clr-PCA panel with labelled arthropod species.
plot_arthropod_pca <- function() {
  pca_dir <- file.path(results_dir, "tis_pca")
  scores <- read_required(file.path(pca_dir, "tis_context_clr_pca_scores.csv"))
  variance <- read_required(file.path(pca_dir, "tis_context_clr_pca_variance.csv"))
  arthropods <- c(
    "anopheles_gambiae", "apis_mellifera", "daphnia_carinata",
    "drosophila_melanogaster", "manduca_sexta", "tribolium_castaneum"
  )
  short_labels <- c(
    "anopheles_gambiae" = "A. gambiae",
    "apis_mellifera" = "A. mellifera",
    "daphnia_carinata" = "D. carinata",
    "drosophila_melanogaster" = "D. melanogaster",
    "manduca_sexta" = "M. sexta",
    "tribolium_castaneum" = "T. castaneum"
  )

  pc1 <- variance$variance_percent[variance$pc == "PC1"][1]
  pc2 <- variance$variance_percent[variance$pc == "PC2"][1]
  pc3 <- variance$variance_percent[variance$pc == "PC3"][1]

  arthropod_colors <- c(
    "Vertebrates" = "#4E79A7",
    "Other animals" = "#F28E2B",
    "Fungi" = "#59A14F",
    "Monocots" = "#B07AA1",
    "Dicots" = "#76B7B2",
    "Lycophyte" = "#E15759",
    "Protists/other" = "#9C755F",
    "Arthropods labeled" = "#EDC948"
  )
  legend_order <- c(group_order, "Arthropods labeled")
  legend_labels <- c(display_group(group_order), "Arthropods labeled")
  names(legend_labels) <- legend_order

  label_positions_pc2 <- data.frame(
    species = arthropods,
    label_x = c(-1.10, 0.16, -0.42, -1.25, -0.34, -1.24),
    label_y = c(0.68, 0.20, -0.18, 0.36, 0.55, 0.10),
    stringsAsFactors = FALSE
  )
  label_positions_pc3 <- data.frame(
    species = arthropods,
    label_x = c(-1.34, 0.22, -0.84, -1.38, -0.64, -1.22),
    label_y = c(0.07, 0.44, -0.37, 0.42, -0.20, 0.25),
    stringsAsFactors = FALSE
  )

  make_panel <- function(y_column, y_axis_label, y_limits, label_positions) {
    panel <- scores
    panel$group <- factor(panel$group, levels = group_order)
    panel$legend_group <- as.character(panel$group)
    panel$y_value <- panel[[y_column]]
    panel$is_arthropod <- panel$species %in% arthropods

    arthropod_panel <- panel[panel$is_arthropod, , drop = FALSE]
    labels <- merge(
      arthropod_panel,
      label_positions,
      by = "species",
      all.x = TRUE,
      sort = FALSE
    )
    labels$short_label <- short_labels[labels$species]

    ggplot(panel, aes(x = PC1, y = y_value)) +
      geom_hline(yintercept = 0, color = "#d5d5d5", linewidth = 0.6) +
      geom_vline(xintercept = 0, color = "#d5d5d5", linewidth = 0.6) +
      geom_point(
        aes(fill = legend_group),
        shape = 21,
        color = "white",
        size = 3.4,
        stroke = 0,
        alpha = 0.58
      ) +
      geom_segment(
        data = labels,
        aes(x = label_x, y = label_y, xend = PC1, yend = y_value),
        inherit.aes = FALSE,
        color = "#333333",
        linewidth = 0.45
      ) +
      geom_point(
        data = arthropod_panel,
        aes(fill = "Arthropods labeled"),
        shape = 21,
        color = "#222222",
        size = 3.7,
        stroke = 0.65,
        alpha = 1.0
      ) +
      geom_label(
        data = labels,
        aes(x = label_x, y = label_y, label = short_label),
        inherit.aes = FALSE,
        family = figure_font,
        size = 3.05,
        color = "black",
        fill = "white",
        linewidth = 0,
        label.padding = grid::unit(0.07, "lines"),
        label.r = grid::unit(0.04, "lines")
      ) +
      scale_fill_manual(
        values = arthropod_colors,
        breaks = legend_order,
        labels = legend_labels,
        drop = FALSE
      ) +
      coord_cartesian(xlim = c(-1.82, 1.18), ylim = y_limits, clip = "off") +
      labs(x = sprintf("PC1 (%.1f%%)", pc1), y = y_axis_label, fill = NULL) +
      theme_classic(base_size = 10, base_family = figure_font) +
      theme(
        axis.text = element_text(size = 8.5, color = "black", family = figure_font),
        axis.title = element_text(size = 12.5, family = figure_font),
        legend.position = "bottom",
        legend.title = element_blank(),
        legend.text = element_text(size = 9, family = figure_font),
        legend.key.width = grid::unit(1.05, "cm"),
        legend.margin = margin(0, 0, 0, 0),
        plot.margin = margin(5, 8, 5, 5)
      ) +
      guides(
        fill = guide_legend(
          nrow = 2,
          byrow = TRUE,
          override.aes = list(size = 3.7, alpha = 0.85, color = NA)
        )
      )
  }

  p_pc2 <- make_panel(
    "PC2",
    sprintf("PC2 (%.1f%%)", pc2),
    c(-2.05, 1.82),
    label_positions_pc2
  )
  p_pc3 <- make_panel(
    "PC3",
    sprintf("PC3 (%.1f%%)", pc3),
    c(-0.55, 1.25),
    label_positions_pc3
  )
  legend <- plot_legend(p_pc2)
  p_pc2 <- p_pc2 + theme(legend.position = "none")
  p_pc3 <- p_pc3 + theme(legend.position = "none")

  output_path <- file.path(out_dir, "tis_context_clr_pca_arthropod_labels.png")
  grDevices::png(output_path, width = 4619, height = 1954, res = 300)
  grid::grid.newpage()
  layout <- grid::grid.layout(
    nrow = 2,
    ncol = 2,
    heights = grid::unit(c(0.82, 0.18), "null"),
    widths = grid::unit(c(1, 1), "null")
  )
  grid::pushViewport(grid::viewport(layout = layout))
  print(p_pc2, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
  print(p_pc3, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
  if (!is.null(legend)) {
    grid::grid.draw(
      grid::editGrob(
        legend,
        vp = grid::viewport(layout.pos.row = 2, layout.pos.col = 1:2)
      )
    )
  }
  grid::popViewport()
  grDevices::dev.off()
}


plot_tis_figures()
plot_codon2_model_summary_figures()
plot_codon2_interval_figures()
plot_arthropod_pca()
message("Wrote our figure components to ", out_dir)
