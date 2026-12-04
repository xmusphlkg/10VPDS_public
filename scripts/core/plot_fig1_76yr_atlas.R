#!/usr/bin/env Rscript
# Figure 1: 76-Year Multi-Pathogen Dynamical Atlas, Demographic Compression, & Wavelet Bifurcations (1950-2025)

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(patchwork)
  library(grid)
})

root <- "/home/likangguo/10VPDS"
tbl_dir <- file.path(root, "critical_transitions", "outputs", "tables")
fig_dir <- file.path(root, "critical_transitions", "outputs", "figures")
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
      strip.text = element_text(face = "bold", size = base_size - 0.4, colour = "#0F172A"),
      legend.title = element_text(face = "bold", size = base_size - 0.6),
      legend.text = element_text(size = base_size - 0.8),
      legend.key.size = unit(0.38, "cm"),
      plot.margin = margin(6, 8, 6, 8)
    )
}

df_ann <- read.csv(file.path(tbl_dir, "ct1_76yr_annual_atlas.csv"), stringsAsFactors = FALSE)
df_wav <- read.csv(file.path(tbl_dir, "ct1_wavelet_2d_grid.csv"), stringsAsFactors = FALSE)

pal_6 <- c(
  "Pertussis"  = "#DC2626",
  "Measles"    = "#7C3AED",
  "ECM"        = "#D97706",
  "JE"         = "#0D9488",
  "Diphtheria" = "#2563EB",
  "Polio"      = "#0F172A"
)

# Panel a (top): China 76-Year Crude Birth Rate
df_demo <- df_ann %>% filter(disease == "Measles") %>% select(year, cbr_per_1000, tfr)

p_demo <- ggplot(df_demo, aes(x = year, y = cbr_per_1000)) +
  geom_area(fill = "#CBD5E1", alpha = 0.55) +
  geom_line(colour = "#334155", linewidth = 0.85) +
  geom_vline(xintercept = c(1960, 1967, 1978, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.35) +
  scale_x_continuous(breaks = seq(1950, 2025, 10), limits = c(1950, 2026), expand = c(0.01, 0)) +
  scale_y_continuous(limits = c(0, 56), breaks = c(10, 30, 50)) +
  labs(title = "a", x = NULL, y = "Birth rate\n(per 1,000)") +
  theme_sci(8.8) +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(), plot.margin = margin(6, 8, 2, 8))

# Panel a (bottom): 76-Year Log-Case Trajectories
df_a2 <- df_ann %>%
  mutate(
    cases_plot = pmax(cases, 0.5),
    disease = factor(disease, levels = c("Measles", "Pertussis", "ECM", "JE", "Diphtheria", "Polio"))
  )

p_a2 <- ggplot(df_a2, aes(x = year, y = cases_plot, colour = disease)) +
  annotate("rect", xmin = 1950, xmax = 2025.5, ymin = 1000, ymax = 10000, fill = "#FEF3C7", alpha = 0.45) +
  geom_vline(xintercept = c(1960, 1967, 1978, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.38) +
  geom_line(aes(linewidth = ifelse(disease %in% c("Pertussis", "Polio", "Diphtheria", "Measles"), 0.88, 0.68)), alpha = 0.92) +
  scale_linewidth_identity() +
  scale_colour_manual(values = pal_6, name = NULL) +
  guides(colour = guide_legend(nrow = 1)) +
  scale_y_log10(
    breaks = c(1, 10, 100, 1000, 1e4, 1e5, 1e6, 1e7),
    labels = c("0/1", "10", "100", "1k", "10k", "100k", "1M", "10M"),
    limits = c(0.45, 2.0e7)
  ) +
  scale_x_continuous(breaks = seq(1950, 2025, 10), limits = c(1950, 2026), expand = c(0.01, 0)) +
  labs(x = "Year", y = "Annual reported cases\n(log scale)") +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal", plot.margin = margin(2, 8, 6, 8))

# Panel b: Continuous Morlet Wavelet Power Spectra
df_w_plot <- df_wav %>%
  filter(disease %in% c("Pertussis", "Diphtheria")) %>%
  mutate(
    disease = factor(disease, levels = c("Pertussis", "Diphtheria")),
    log_p = log1p(pmin(power, 12)),
    log_per = log10(period_yr)
  )

p_b <- ggplot(df_w_plot, aes(x = year, y = log_per, fill = log_p)) +
  geom_tile(width = 1.02, height = diff(range(df_w_plot$log_per)) / 53) +
  geom_hline(yintercept = log10(1.0), linetype = "dashed", colour = "white", linewidth = 0.45, alpha = 0.85) +
  geom_vline(xintercept = c(1978, 2008), linetype = "dotted", colour = "white", linewidth = 0.45, alpha = 0.85) +
  facet_wrap(~disease, ncol = 1) +
  scale_y_continuous(breaks = log10(c(0.5, 1, 2, 4, 8)), labels = c("0.5", "1", "2", "4", "8"), expand = c(0, 0)) +
  scale_x_continuous(breaks = seq(1950, 2025, 15), expand = c(0, 0)) +
  scale_fill_gradientn(
    colours = c("#0F172A", "#1E3A8A", "#0D9488", "#FACC15", "#DC2626"),
    name = "Wavelet\npower\nln(1+P)"
  ) +
  labs(title = "b", x = "Year", y = "Oscillation period (years, log)") +
  theme_sci(8.8) +
  theme(panel.grid = element_blank())

# Panel c: 76-Year Seasonal Concentration R1 (5-yr smoothed)
df_r1 <- df_ann %>%
  filter(disease %in% c("Pertussis", "Measles", "ECM", "Diphtheria", "Polio"), cases >= 10) %>%
  arrange(disease, year) %>%
  group_by(disease) %>%
  mutate(R1_sm = as.numeric(stats::filter(R1, rep(1/5, 5), sides = 2)),
         R1_sm = ifelse(is.na(R1_sm), R1, R1_sm)) %>%
  ungroup() %>%
  mutate(disease = factor(disease, levels = c("Pertussis", "Measles", "ECM", "Diphtheria", "Polio")))

p_c <- ggplot(df_r1, aes(x = year, y = R1_sm, colour = disease)) +
  geom_vline(xintercept = c(1978, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.38) +
  geom_line(linewidth = 0.92, alpha = 0.92) +
  scale_colour_manual(values = pal_6, guide = "none") +
  scale_x_continuous(breaks = seq(1950, 2025, 15), limits = c(1950, 2026), expand = c(0.01, 0)) +
  scale_y_continuous(limits = c(0.0, 0.85), breaks = seq(0, 0.8, 0.2)) +
  labs(title = "c", x = "Year", y = expression("Seasonal concentration, " * R[1])) +
  theme_sci(8.8)

fig1 <- p_demo / p_a2 / (p_b | p_c) +
  plot_layout(heights = c(0.32, 1.05, 1.05)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

ggsave(file.path(fig_dir, "fig1_76yr_dynamical_atlas.pdf"), fig1, width = 14.0, height = 10.4, device = cairo_pdf)
ggsave(file.path(fig_dir, "fig1_76yr_dynamical_atlas.png"), fig1, width = 14.0, height = 10.4, dpi = 300, bg = "white")
cat("Saved Fig 1 to", file.path(fig_dir, "fig1_76yr_dynamical_atlas.pdf"), "\n")
