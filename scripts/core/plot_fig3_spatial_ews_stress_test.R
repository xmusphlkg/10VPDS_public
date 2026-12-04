#!/usr/bin/env Rscript
# Figure 3: 46-Year Spatial Synchrony (1984-2025) & Continental Perturbation Analysis (2020-2025)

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
old_tbl  <- file.path(root, "outputs", "tables")
fig_dir  <- file.path(root, "critical_transitions", "outputs", "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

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

df_sp   <- read.csv(file.path(tbl_dir, "ct3_46yr_spatial_ews.csv"), stringsAsFactors = FALSE)
df_era  <- read.csv(file.path(spec_tbl, "spec2_era_synchrony_boot.csv"), stringsAsFactors = FALSE)
df_map  <- read.csv(file.path(old_tbl, "map_provinces_tidy.csv"), stringsAsFactors = FALSE)
df_wave <- read.csv(file.path(spec_tbl, "spec3_pertussis_wavefront_31prov.csv"), stringsAsFactors = FALSE)

df_map$adcode  <- sprintf("%06d", as.integer(df_map$adcode))
df_wave$adcode <- sprintf("%06d", as.integer(df_wave$adcode))

pal_5 <- c(
  "Pertussis"  = "#DC2626",
  "Measles"    = "#7C3AED",
  "ECM"        = "#D97706",
  "Diphtheria" = "#2563EB",
  "Polio"      = "#0F172A"
)

# Panel a: 46-Year Rolling 31-Province Spatial Synchrony (1984-2025, Strict)
df_a <- df_sp %>%
  filter(version == "strict", disease %in% names(pal_5)) %>%
  mutate(disease = factor(disease, levels = names(pal_5))) %>%
  complete(disease, end_year = 1984:2025)

p_a <- ggplot(df_a, aes(x = end_year, y = spatial_sync_gauss, colour = disease)) +
  annotate("rect", xmin = 2004, xmax = 2014, ymin = -0.06, ymax = 0.72, fill = "#FEE2E2", alpha = 0.45) +
  annotate("rect", xmin = 2020, xmax = 2025.3, ymin = -0.06, ymax = 0.72, fill = "#FEF3C7", alpha = 0.42) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.35) +
  geom_line(aes(linewidth = ifelse(disease %in% c("Pertussis", "Measles", "Diphtheria"), 0.95, 0.78)), alpha = 0.92, na.rm = TRUE) +
  scale_linewidth_identity() +
  scale_colour_manual(values = pal_5, name = NULL) +
  guides(colour = guide_legend(nrow = 1, override.aes = list(linewidth = 0.95))) +
  scale_x_continuous(breaks = seq(1985, 2025, 5), limits = c(1984, 2025.5), expand = c(0.01, 0)) +
  scale_y_continuous(limits = c(-0.06, 0.72), breaks = seq(0, 0.6, 0.2)) +
  labs(title = "a", x = "Window end year", y = "Inter-provincial synchrony") +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel b: 46-Year Provincial Fadeout Front (% Zero Province-Months)
df_b <- df_sp %>%
  filter(version == "augmented", disease %in% names(pal_5)) %>%
  mutate(disease = factor(disease, levels = names(pal_5))) %>%
  complete(disease, end_year = 1984:2025)

p_b <- ggplot(df_b, aes(x = end_year, y = zero_pm_pct, colour = disease)) +
  geom_vline(xintercept = c(1991, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.38) +
  geom_line(linewidth = 0.92, alpha = 0.92, na.rm = TRUE) +
  scale_colour_manual(values = pal_5, guide = "none") +
  scale_x_continuous(breaks = seq(1985, 2025, 5), limits = c(1984, 2025.5), expand = c(0.01, 0)) +
  scale_y_continuous(limits = c(0, 104), breaks = seq(0, 100, 25)) +
  labs(title = "b", x = "Window end year", y = "Zero province-months (%)") +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel c: 2020-2025 Continental Perturbation (Hep B-Adjusted Growth Synchrony)
df_c <- df_era %>%
  filter(disease %in% c("Pertussis", "Mumps", "Hepatitis A", "Measles", "Rubella"),
         era %in% c("2015-2019", "2020-2022", "2023-2025")) %>%
  mutate(
    disease = factor(disease, levels = c("Pertussis", "Mumps", "Hepatitis A", "Measles", "Rubella")),
    era = factor(era, levels = c("2015-2019", "2020-2022", "2023-2025"))
  )

era_pal <- c("2015-2019" = "#64748B", "2020-2022" = "#F59E0B", "2023-2025" = "#DC2626")

p_c <- ggplot(df_c, aes(x = disease, y = r_dd_hepb_adj, fill = era)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.35) +
  geom_col(position = position_dodge(width = 0.72), width = 0.62, alpha = 0.86, colour = "#0F172A", linewidth = 0.28) +
  geom_errorbar(aes(ymin = r_dd_adj_ci_lo, ymax = r_dd_adj_ci_hi),
                position = position_dodge(width = 0.72), width = 0.22, colour = "#0F172A", linewidth = 0.45) +
  scale_fill_manual(values = era_pal, name = NULL) +
  scale_y_continuous(limits = c(-0.08, 0.76), breaks = seq(0, 0.7, 0.2)) +
  labs(title = "c", x = NULL, y = expression("Adjusted growth synchrony, " * bar(r)[Delta*adj])) +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel d: Pertussis Wavefront Choropleth Map (2023-2025)
map_j <- df_map %>%
  left_join(df_wave %>% select(adcode, location, com_mo, peak_mo, urban_2023), by = "adcode")

p_d <- ggplot() +
  geom_polygon(data = map_j, aes(x = lon, y = lat, group = group_id, fill = com_mo),
               colour = "#334155", linewidth = 0.20) +
  scale_fill_gradientn(
    colours = c("#7F1D1D", "#DC2626", "#FB923C", "#FDE047", "#38BDF8", "#1D4ED8"),
    values = rescale(c(12.4, 15.0, 16.6, 18.2, 20.2, 22.3)),
    limits = c(12.2, 22.4), oob = squish,
    breaks = c(13, 16, 19, 22),
    labels = c("Jan 24", "Apr 24", "Jul 24", "Oct 24"),
    name = "Wave CoM"
  ) +
  coord_fixed(1.22, xlim = c(73.5, 135.5), ylim = c(17.5, 53.8)) +
  labs(title = "d", x = "Longitude (°E)", y = "Latitude (°N)") +
  theme_sci(8.8) +
  theme(
    panel.grid.major = element_line(colour = "#F1F5F9", linewidth = 0.25),
    legend.position = "inside",
    legend.position.inside = c(0.14, 0.26),
    legend.background = element_rect(fill = alpha("white", 0.90), colour = "#CBD5E1", linewidth = 0.25)
  )

top_row <- (p_a | p_b) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
bot_row <- (p_c | p_d) + plot_layout(widths = c(1.02, 1.0))

fig3 <- top_row / bot_row +
  plot_layout(heights = c(1.0, 1.06)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

ggsave(file.path(fig_dir, "fig3_spatial_ews_stress_test.pdf"), fig3, width = 14.4, height = 10.4, device = cairo_pdf)
ggsave(file.path(fig_dir, "fig3_spatial_ews_stress_test.png"), fig3, width = 14.4, height = 10.4, dpi = 300, bg = "white")
cat("Saved Fig 3 to", file.path(fig_dir, "fig3_spatial_ews_stress_test.pdf"), "\n")
