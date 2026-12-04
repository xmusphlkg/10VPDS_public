#!/usr/bin/env Rscript
# Trimmed Main Figure 4 (Panels a-c only; Policy Control Panel d migrated to Supplementary Note 8)
# Output: revision/figures/fig4_unified_theory_trimmed.{pdf,png}

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(patchwork)
  library(grid)
})

root <- "/home/likangguo/10VPDS"
tbl_dir  <- file.path(root, "critical_transitions", "outputs", "tables")
spec_tbl <- file.path(root, "spectroscopy", "outputs", "tables")
out_dir  <- file.path(root, "critical_transitions", "nature_comms_submission", "revision", "figures")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

theme_sci <- function(base_size = 9.0) {
  theme_minimal(base_size = base_size, base_family = "sans") +
    theme(
      text = element_text(colour = "#0F172A"),
      plot.title = element_text(face = "bold", size = 12.5, colour = "#0F172A", margin = margin(b = 4)),
      plot.title.position = "plot",
      plot.subtitle = element_blank(),
      axis.title = element_text(size = base_size - 0.2, face = "bold", colour = "#1E293B"),
      axis.text = element_text(size = base_size - 0.8, colour = "#334155"),
      axis.line = element_line(colour = "#334155", linewidth = 0.35),
      axis.ticks = element_line(colour = "#334155", linewidth = 0.28),
      panel.grid.major = element_line(colour = "#E2E8F0", linewidth = 0.26),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "#F1F5F9", colour = NA),
      strip.text = element_text(face = "bold", size = base_size - 0.5, colour = "#0F172A"),
      legend.title = element_text(face = "bold", size = base_size - 0.6),
      legend.text = element_text(size = base_size - 0.8),
      legend.key.size = unit(0.36, "cm"),
      plot.margin = margin(6, 8, 6, 8)
    )
}

df_law  <- read.csv(file.path(tbl_dir, "ct4_asymmetric_transcritical_law.csv"), stringsAsFactors = FALSE)
df_sim  <- read.csv(file.path(tbl_dir, "ct4_76yr_simulated_paths.csv"), stringsAsFactors = FALSE)
df_grid <- read.csv(file.path(spec_tbl, "spec4_phase_diagram_2d.csv"), stringsAsFactors = FALSE)

# Panel a: Analytical (strictly subcritical R_eff < 1) & 31-Province Stochastic Asymmetric Transcritical Law
df_law_sub <- df_law %>% filter(!is.na(ar1_theory))

p_a <- ggplot(df_law, aes(x = reff)) +
  geom_vline(xintercept = 1.0, linetype = "dashed", colour = "#0F172A", linewidth = 0.55) +
  geom_ribbon(aes(ymin = ar1_sim_lo, ymax = ar1_sim_hi), fill = "#FCA5A5", alpha = 0.35) +
  geom_line(aes(y = ar1_sim_med, colour = "Simulated AR(1)"), linewidth = 1.05) +
  geom_line(data = df_law_sub, aes(x = reff, y = ar1_theory, colour = "Analytical AR(1)"), linetype = "dashed", linewidth = 0.80) +
  geom_ribbon(aes(ymin = spatial_sync_lo, ymax = spatial_sync_hi), fill = "#93C5FD", alpha = 0.35) +
  geom_line(aes(y = spatial_sync_med, colour = "Simulated spatial synchrony"), linewidth = 1.0) +
  scale_colour_manual(
    values = c(
      "Simulated AR(1)"             = "#DC2626",
      "Analytical AR(1)"            = "#0F172A",
      "Simulated spatial synchrony" = "#2563EB"
    ),
    name = NULL
  ) +
  scale_x_continuous(limits = c(0.10, 1.15), breaks = seq(0.2, 1.0, 0.2)) +
  scale_y_continuous(limits = c(-0.08, 1.06), breaks = seq(0, 1.0, 0.2)) +
  labs(
    title = "a",
    x = expression("Effective reproduction number, " * R[eff]),
    y = "Temporal AR(1) / Spatial synchrony"
  ) +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal") +
  guides(colour = guide_legend(nrow = 2))

# Panel b: Continuous 76-Year Simulated Trailing AR(1) Across Scenarios
df_b <- df_sim %>%
  filter(end_year >= 1980, !is.na(ar1_med)) %>%
  mutate(
    path_lbl = recode(
      path,
      "Path_A_TrueElimination_PolioDiphtheria" = "Path A",
      "Path_B_KnifeEdgeTrap_Measles"           = "Path B",
      "Path_C_FalseElimination_Pertussis"      = "Path C"
    ),
    path_lbl = factor(path_lbl, levels = c("Path C", "Path B", "Path A"))
  )

path_cols <- c(
  "Path C" = "#DC2626",
  "Path B" = "#7C3AED",
  "Path A" = "#2563EB"
)

p_b <- ggplot(df_b, aes(x = end_year, y = ar1_med, colour = path_lbl, fill = path_lbl)) +
  annotate("rect", xmin = 2008, xmax = 2016, ymin = 0.05, ymax = 1.02, fill = "#FEE2E2", alpha = 0.45) +
  geom_vline(xintercept = c(1990, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.38) +
  geom_ribbon(aes(ymin = ar1_lo, ymax = ar1_hi), alpha = 0.18, colour = NA) +
  geom_line(linewidth = 0.98) +
  scale_colour_manual(values = path_cols, name = NULL) +
  scale_fill_manual(values = path_cols, guide = "none") +
  scale_x_continuous(breaks = seq(1980, 2025, 10), limits = c(1980, 2025.5)) +
  scale_y_continuous(limits = c(0.05, 1.03), breaks = seq(0.2, 1.0, 0.2)) +
  labs(title = "b", x = "Window end year", y = "Simulated trailing AR(1)") +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel c: 2D Perturbation Phase Diagram (4,056 continental runs)
om_u <- sort(unique(df_grid$omega))
rf_u <- sort(unique(df_grid$reff0))
mat_dk <- matrix(NA, nrow = length(rf_u), ncol = length(om_u))
for (k in seq_len(nrow(df_grid))) {
  mat_dk[which(rf_u == df_grid$reff0[k]), which(om_u == df_grid$omega[k])] <- df_grid$delta_kuramoto[k]
}
bilerp <- function(xg, yg, zm, xn, yn) {
  out <- matrix(NA, nrow = length(xn), ncol = length(yn))
  for (ii in seq_along(xn)) {
    ix <- max(1, min(length(xg) - 1, findInterval(xn[ii], xg)))
    tx <- (xn[ii] - xg[ix]) / (xg[ix + 1] - xg[ix])
    for (jj in seq_along(yn)) {
      iy <- max(1, min(length(yg) - 1, findInterval(yn[jj], yg)))
      ty <- (yn[jj] - yg[iy]) / (yg[iy + 1] - yg[iy])
      out[ii, jj] <- (1-tx)*(1-ty)*zm[ix,iy] + tx*(1-ty)*zm[ix+1,iy] + (1-tx)*ty*zm[ix,iy+1] + tx*ty*zm[ix+1,iy+1]
    }
  }
  out
}
rf_f <- seq(min(rf_u), max(rf_u), length.out = 85)
om_f <- seq(min(om_u), max(om_u), length.out = 85)
df_fine <- expand.grid(reff0 = rf_f, omega = om_f) %>%
  mutate(delta_kuramoto = as.vector(bilerp(rf_u, om_u, mat_dk, rf_f, om_f)))

emp_pts <- data.frame(
  pathogen = factor(c("Measles", "Rubella", "Mumps", "Pertussis"),
                    levels = c("Measles", "Rubella", "Mumps", "Pertussis")),
  reff0    = c(1.30, 1.55, 2.25, 2.95),
  omega    = c(0.004, 0.008, 0.075, 0.26)
)

p_c <- ggplot(df_fine, aes(x = reff0, y = omega)) +
  geom_raster(aes(fill = delta_kuramoto), interpolate = TRUE) +
  geom_contour(aes(z = delta_kuramoto), breaks = 0, colour = "#0F172A", linewidth = 0.90) +
  geom_point(data = emp_pts, aes(x = reff0, y = omega, shape = pathogen),
             fill = "white", colour = "#0F172A", size = 3.2, stroke = 0.95) +
  scale_shape_manual(values = c("Measles" = 21, "Rubella" = 24, "Mumps" = 22, "Pertussis" = 23), name = "Pathogen") +
  scale_fill_gradient2(low = "#312E81", mid = "#F8FAFC", high = "#B91C1C", midpoint = 0, limits = c(-0.30, 0.45), oob = squish,
                       name = expression(Delta * R)) +
  scale_x_continuous(expand = c(0, 0), breaks = seq(1.5, 4.0, 0.5)) +
  scale_y_continuous(expand = c(0, 0), breaks = seq(0, 0.4, 0.1)) +
  labs(
    title = "c",
    x = expression("Pre-perturbation margin, " * R[eff*","*0]),
    y = expression("Immunity waning rate, " * omega ~ "(yr"^{-1}*")")
  ) +
  theme_sci(8.8)

fig4_trimmed <- (p_a | p_b | p_c) +
  plot_layout(widths = c(1.0, 1.0, 1.18)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

ggsave(file.path(out_dir, "fig4_unified_theory_trimmed.pdf"), fig4_trimmed, width = 15.6, height = 5.3, device = cairo_pdf)
ggsave(file.path(out_dir, "fig4_unified_theory_trimmed.png"), fig4_trimmed, width = 15.6, height = 5.3, dpi = 300, bg = "white")
cat("Saved trimmed Fig 4 (Panels a-c) to", file.path(out_dir, "fig4_unified_theory_trimmed.pdf"), "\n")
