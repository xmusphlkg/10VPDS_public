#!/usr/bin/env Rscript
# Figure 2: Asymmetric Critical Transitions — Temporal Early Warning Signals & ROC Classification (1980-2025)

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
      strip.text = element_text(face = "bold", size = base_size - 0.5, colour = "#0F172A"),
      legend.title = element_text(face = "bold", size = base_size - 0.6),
      legend.text = element_text(size = base_size - 0.8),
      legend.key.size = unit(0.36, "cm"),
      plot.margin = margin(6, 8, 6, 8)
    )
}

df_ews  <- read.csv(file.path(tbl_dir, "ct2_76yr_causal_ews.csv"), stringsAsFactors = FALSE)
df_ep   <- read.csv(file.path(tbl_dir, "ct2_episode_kendall_surrogate.csv"), stringsAsFactors = FALSE)
df_thin <- read.csv(file.path(tbl_dir, "ct2_temporal_poisson_thinning_1000.csv"), stringsAsFactors = FALSE)
df_rc   <- read.csv(file.path(tbl_dir, "ct2_roc_curves.csv"), stringsAsFactors = FALSE)

pal_5 <- c(
  "Pertussis"  = "#DC2626",
  "Measles"    = "#7C3AED",
  "Polio"      = "#0F172A",
  "Diphtheria" = "#2563EB",
  "ECM"        = "#D97706"
)

# Panel a: 60-Month Trailing-Window Spearman AR(1) (1980-2025)
df_a <- df_ews %>%
  filter(end_year >= 1980, disease %in% names(pal_5), !is.na(ar1_spearman)) %>%
  mutate(disease = factor(disease, levels = names(pal_5)))

p_a <- ggplot(df_a, aes(x = end_year, y = ar1_spearman, colour = disease)) +
  annotate("rect", xmin = 2004, xmax = 2014, ymin = -0.15, ymax = 1.03, fill = "#FEE2E2", alpha = 0.55) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.35) +
  geom_vline(xintercept = c(1991, 2008, 2020), linetype = "dotted", colour = "#64748B", linewidth = 0.38) +
  geom_line(aes(linewidth = ifelse(disease %in% c("Pertussis", "Diphtheria", "ECM"), 0.95, 0.80)), alpha = 0.92) +
  scale_linewidth_identity() +
  scale_colour_manual(values = pal_5, name = NULL) +
  scale_x_continuous(breaks = seq(1980, 2025, 5), limits = c(1980, 2025.5), expand = c(0.01, 0)) +
  scale_y_continuous(limits = c(-0.15, 1.04), breaks = seq(0, 1.0, 0.2)) +
  labs(title = "a", x = "Window end year", y = "Lag-1 autocorrelation, AR(1)") +
  theme_sci(8.8) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel b: Volume-Matched Comparison (1,000-10,000 cases/yr)
df_mv <- df_ews %>%
  filter(end_year >= 1980, ann_mean >= 1000, ann_mean <= 10000, !is.na(ar1_spearman)) %>%
  mutate(
    grp = case_when(
      disease == "Pertussis" & end_year >= 2004 & end_year <= 2019 ~ "Pertussis aP\n(2004-2018)",
      disease == "Polio"     & end_year >= 1984 & end_year <= 1990 ~ "Polio pre-outbk\n(1984-1990)",
      disease == "Pertussis" & end_year >= 1990 & end_year <= 1999 ~ "Pertussis wP\n(1990-1999)",
      disease == "Diphtheria"& end_year >= 1980 & end_year <= 1999 ~ "Diphtheria\n(1983-1988)",
      disease == "ECM"       & end_year >= 1988 & end_year <= 2019 ~ "ECM\n(1993-2009)",
      disease == "Polio"     & end_year >= 1991 & end_year <= 1999 ~ "Polio post-NID\n(1991-1994)",
      TRUE ~ NA_character_
    )
  ) %>%
  filter(!is.na(grp)) %>%
  mutate(
    fate = ifelse(grepl("Pertussis aP|Polio pre-outbk", grp), "Pre-resurgence", "Elimination / retreat"),
    grp = factor(grp, levels = c(
      "ECM\n(1993-2009)",
      "Diphtheria\n(1983-1988)",
      "Pertussis wP\n(1990-1999)",
      "Polio post-NID\n(1991-1994)",
      "Polio pre-outbk\n(1984-1990)",
      "Pertussis aP\n(2004-2018)"
    ))
  )

p_th_row <- df_thin %>% filter(test == "Pertussis_Thin_wP94_03_to_aP08_14")
ci_nums <- as.numeric(strsplit(gsub("\\[|\\]|\\s", "", p_th_row$null_ar1_ci[1]), ",")[[1]])
null_lo <- ci_nums[1]; null_hi <- ci_nums[2]; null_med <- p_th_row$null_ar1_med[1]

p_b <- ggplot(df_mv, aes(x = grp, y = ar1_spearman, fill = fate)) +
  annotate("rect", xmin = 5.55, xmax = 6.45, ymin = null_lo, ymax = null_hi, fill = "#94A3B8", alpha = 0.38) +
  annotate("segment", x = 5.55, xend = 6.45, y = null_med, yend = null_med, colour = "#334155", linetype = "dashed", linewidth = 0.55) +
  geom_boxplot(width = 0.52, alpha = 0.78, outlier.shape = NA, colour = "#0F172A", linewidth = 0.38) +
  geom_jitter(aes(colour = fate), width = 0.14, size = 1.9, alpha = 0.85) +
  scale_x_discrete() +
  scale_fill_manual(values = c("Elimination / retreat" = "#93C5FD", "Pre-resurgence" = "#FCA5A5"), name = NULL) +
  scale_colour_manual(values = c("Elimination / retreat" = "#1D4ED8", "Pre-resurgence" = "#B91C1C"), guide = "none") +
  guides(fill = guide_legend(override.aes = list(shape = NA))) +
  scale_y_continuous(limits = c(0.15, 1.00), breaks = seq(0.2, 1.0, 0.2)) +
  labs(title = "b", x = NULL, y = "Trailing-window Spearman AR(1)") +
  theme_sci(8.6) +
  theme(axis.text.x = element_text(size = 7.4), legend.position = "bottom", legend.direction = "horizontal")

# Panel c: ROC Classification Curves
df_rc_p <- df_rc %>%
  filter(
    benchmark %in% c("Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"),
    predictor %in% c("Spearman_AR1", "Spectral_Reddening", "EWS_5yr_Trend_Slope", "Naive_Annual_Cases")
  ) %>%
  mutate(
    bench_lbl = ifelse(benchmark == "Matched_Volume_1k_10k",
                       "Matched volume",
                       "Strictly pre-resurgence"),
    pred_lbl = recode(
      predictor,
      "Spearman_AR1"        = "Spearman AR(1)",
      "Spectral_Reddening"  = "Spectral reddening",
      "EWS_5yr_Trend_Slope" = "5-yr EWS slope",
      "Naive_Annual_Cases"  = "Annual cases"
    ),
    pred_lbl = factor(pred_lbl, levels = c("Spearman AR(1)", "Spectral reddening", "5-yr EWS slope", "Annual cases"))
  )

roc_pal <- c(
  "Spearman AR(1)"     = "#DC2626",
  "Spectral reddening" = "#2563EB",
  "5-yr EWS slope"     = "#D97706",
  "Annual cases"       = "#64748B"
)

p_c <- ggplot(df_rc_p, aes(x = fpr, y = tpr, colour = pred_lbl)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "#94A3B8", linewidth = 0.4) +
  geom_step(aes(linewidth = ifelse(pred_lbl == "Spearman AR(1)", 1.0, 0.80),
                linetype = ifelse(pred_lbl == "Annual cases", "dashed", "solid"))) +
  scale_linewidth_identity() +
  scale_linetype_identity() +
  facet_wrap(~bench_lbl, nrow = 1) +
  scale_colour_manual(values = roc_pal, name = NULL) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(title = "c", x = "False positive rate", y = "True positive rate") +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# Panel d: Episode-Level Kendall Tau Forest Plot
df_d <- df_ep %>%
  filter(!episode %in% c("JE_DeepRetreat_1990_2025")) %>%
  mutate(
    ep_short = recode(
      episode,
      "Pertussis_PostAP_2008_2019"     = "Pertussis aP (2008-2019)",
      "Pertussis_FullReem_1999_2019"   = "Pertussis (1999-2019)",
      "Polio_PreResurg_1983_1990"      = "Polio (1983-1990)",
      "Measles_KnifeEdge_1980_2019"    = "Measles (1980-2019)",
      "Pertussis_PreSurge_1999_2013"   = "Pertussis (1999-2013)",
      "Pertussis_wP_Retreat_1980_1999" = "Pertussis wP (1980-1999)",
      "Polio_TrueElim_1991_1999"       = "Polio post-NID (1991-1999)",
      "Diphtheria_TrueElim_1980_1999"  = "Diphtheria (1980-1999)",
      "ECM_DeepRetreat_1985_2019"      = "ECM (1985-2019)"
    )
  ) %>%
  arrange(tau_reddening) %>%
  mutate(ep_short = factor(ep_short, levels = ep_short)) %>%
  pivot_longer(cols = c(tau_ar1_spearman, tau_reddening), names_to = "metric", values_to = "tau") %>%
  mutate(
    p_surr = ifelse(metric == "tau_ar1_spearman", p_surrogate_ar1s, p_surrogate_red),
    sig = ifelse(p_surr < 0.05, "P < 0.05", "P >= 0.05"),
    metric_lbl = ifelse(metric == "tau_ar1_spearman", "Spearman AR(1)", "Spectral reddening"),
    y_pos = as.numeric(ep_short) + ifelse(metric == "tau_ar1_spearman", 0.14, -0.14)
  )

ep_lvls <- levels(df_d$ep_short)

p_d <- ggplot(df_d, aes(x = tau, y = y_pos, colour = metric_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.45) +
  geom_segment(aes(x = 0, xend = tau, y = y_pos, yend = y_pos), linewidth = 0.95, alpha = 0.78) +
  geom_point(aes(shape = sig), size = 3.0, fill = "white", stroke = 0.85) +
  scale_colour_manual(values = c("Spearman AR(1)" = "#DC2626", "Spectral reddening" = "#2563EB"), name = NULL) +
  scale_shape_manual(values = c("P < 0.05" = 16, "P >= 0.05" = 21), name = NULL) +
  scale_y_continuous(breaks = seq_along(ep_lvls), labels = ep_lvls, limits = c(0.5, length(ep_lvls) + 0.5)) +
  scale_x_continuous(
    limits = c(-0.80, 0.90),
    breaks = c(-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8),
    labels = c("-0.6", "-0.4", "-0.2", "0.0", "0.2", "0.4", "0.6", "0.8")
  ) +
  labs(title = "d", x = expression("Kendall's " * tau), y = NULL) +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.box = "horizontal")

fig2 <- (p_a | p_b) / (p_c | p_d) +
  plot_layout(widths = c(1.06, 1.0), heights = c(1.0, 1.02)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

ggsave(file.path(fig_dir, "fig2_temporal_ews_roc.pdf"), fig2, width = 14.4, height = 10.2, device = cairo_pdf)
ggsave(file.path(fig_dir, "fig2_temporal_ews_roc.png"), fig2, width = 14.4, height = 10.2, dpi = 300, bg = "white")
cat("Saved Fig 2 to", file.path(fig_dir, "fig2_temporal_ews_roc.pdf"), "\n")
