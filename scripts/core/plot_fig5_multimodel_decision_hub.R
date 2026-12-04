#!/usr/bin/env Rscript
# Figure 5: Multi-Model Surveillance Fusion, Structural Invariance (M1-M4), and 2025-2035 Immunization Policy Hub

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

theme_sci <- function(base_size = 8.8) {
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
      legend.title = element_text(face = "bold", size = base_size - 0.6),
      legend.text = element_text(size = base_size - 0.8),
      legend.key.size = unit(0.36, "cm"),
      plot.margin = margin(6, 8, 6, 8)
    )
}

df_surv <- read.csv(file.path(tbl_dir, "ct6_multimodel_surveillance_benchmark.csv"), stringsAsFactors = FALSE)
df_inv  <- read.csv(file.path(tbl_dir, "ct7_multimodel_structural_invariance.csv"), stringsAsFactors = FALSE)
df_pert <- read.csv(file.path(tbl_dir, "ct7_pertussis_2025_2035_multimodel.csv"), stringsAsFactors = FALSE)
df_mr   <- read.csv(file.path(tbl_dir, "ct7_measles_elimination_2025_2035_multimodel.csv"), stringsAsFactors = FALSE)

# ---------------------------------------------------------------------------
# Panel a: Multi-Model Surveillance Comparison & Prospective Fusion (ROC AUC)
# ---------------------------------------------------------------------------
keep_models <- c(
  "Annual_Cases",
  "Farrington_Exceedance_Z",
  "TSIR_Susceptible_Drift",
  "Cori_Renewal_Rt",
  "Equal_4Model_Ensemble",
  "LOPO_Stacked_4Model_Ensemble",
  "Spearman_AR1",
  "Hybrid_EWS_Rt_Farr_Ensemble"
)

df_a <- df_surv %>%
  filter(stratum %in% c("Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"),
         model %in% keep_models) %>%
  mutate(
    model_lbl = recode(
      model,
      "Annual_Cases"                 = "Annual cases",
      "Farrington_Exceedance_Z"      = "Farrington aberration",
      "TSIR_Susceptible_Drift"       = "TSIR susceptible drift",
      "Cori_Renewal_Rt"              = "Cori renewal Rt",
      "Equal_4Model_Ensemble"        = "Equal 4-model ensemble",
      "LOPO_Stacked_4Model_Ensemble" = "LOPO stacked ensemble",
      "Spearman_AR1"                 = "Spearman AR(1)",
      "Hybrid_EWS_Rt_Farr_Ensemble"  = "Hybrid prospective ensemble"
    ),
    model_lbl = factor(model_lbl, levels = c(
      "Annual cases",
      "Farrington aberration",
      "TSIR susceptible drift",
      "Cori renewal Rt",
      "Equal 4-model ensemble",
      "LOPO stacked ensemble",
      "Spearman AR(1)",
      "Hybrid prospective ensemble"
    )),
    stratum_lbl = ifelse(stratum == "Matched_Volume_1k_10k",
                         "Matched volume",
                         "Strictly pre-resurgence")
  )

p_a <- ggplot(df_a, aes(x = auc, y = model_lbl, colour = stratum_lbl, shape = stratum_lbl)) +
  geom_vline(xintercept = 0.5, linetype = "dashed", colour = "#64748B", linewidth = 0.45) +
  geom_errorbarh(aes(xmin = ci_lo, xmax = ci_hi),
                 position = position_dodge(width = 0.48), height = 0.22, linewidth = 0.55) +
  geom_point(position = position_dodge(width = 0.48), size = 2.8) +
  scale_colour_manual(values = c("Matched volume" = "#DC2626", "Strictly pre-resurgence" = "#2563EB"), name = NULL) +
  scale_shape_manual(values = c("Matched volume" = 16, "Strictly pre-resurgence" = 17), name = NULL) +
  scale_x_continuous(limits = c(0.15, 1.02), breaks = seq(0.2, 1.0, 0.2)) +
  labs(title = "a", x = "ROC area under the curve (AUC, 95% CI)", y = NULL) +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.direction = "horizontal")

# ---------------------------------------------------------------------------
# Panel b: Universal Structural Invariance Across 4 Mechanistic Model Families (M1-M4)
# ---------------------------------------------------------------------------
df_b <- df_inv %>%
  mutate(
    mod_lbl = recode(
      model,
      "M1_Spatial_Metapop"      = "M1: 31-province spatial",
      "M2_AgeContact_SEIRV"     = "M2: 16-age contact",
      "M3_LeakyAP_Asymptomatic" = "M3: Leaky-aP carriage",
      "M4_NegBin_Branching"     = "M4: NegBin branching"
    ),
    mod_lbl = factor(mod_lbl, levels = c(
      "M1: 31-province spatial",
      "M2: 16-age contact",
      "M3: Leaky-aP carriage",
      "M4: NegBin branching"
    ))
  )

df_th <- df_b %>% filter(!is.na(ar1_theory)) %>% distinct(reff, ar1_theory) %>% arrange(reff)

mod_pal <- c(
  "M1: 31-province spatial" = "#DC2626",
  "M2: 16-age contact"      = "#2563EB",
  "M3: Leaky-aP carriage"   = "#D97706",
  "M4: NegBin branching"    = "#0D9488"
)

p_b <- ggplot(df_b, aes(x = reff, y = ar1_med, colour = mod_lbl, fill = mod_lbl)) +
  geom_ribbon(aes(ymin = ar1_lo, ymax = ar1_hi), alpha = 0.12, colour = NA) +
  geom_line(linewidth = 0.92, alpha = 0.92) +
  geom_line(data = df_th, aes(x = reff, y = ar1_theory),
            inherit.aes = FALSE, linetype = "dashed", colour = "#0F172A", linewidth = 0.80) +
  scale_colour_manual(values = mod_pal, name = NULL) +
  scale_fill_manual(values = mod_pal, guide = "none") +
  scale_x_continuous(breaks = seq(0.2, 1.0, 0.2)) +
  scale_y_continuous(breaks = seq(0.0, 1.0, 0.2)) +
  coord_cartesian(xlim = c(0.10, 1.00), ylim = c(-0.08, 1.04)) +
  labs(title = "b", x = expression("Effective reproduction number, " * R[eff]), y = "Trailing-window Spearman AR(1)") +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.direction = "horizontal") +
  guides(colour = guide_legend(nrow = 2))

# ---------------------------------------------------------------------------
# Panel c: Multi-Model Policy Hub 1 — China Pertussis 2025-2035
# ---------------------------------------------------------------------------
df_c <- df_pert %>%
  mutate(
    scen_lbl = recode(
      scenario,
      "P1_China2025_6yr_DTaP"     = "2025 6-yr DTaP",
      "P3_6yr_Plus_Maternal_Tdap" = "6-yr + maternal Tdap",
      "P2_6yr_Plus_12yr_Adol"     = "6-yr + 12-yr booster",
      "P4_NextGen_TransBlocking"  = "Next-gen trans-blocking"
    ),
    scen_lbl = factor(scen_lbl, levels = c(
      "2025 6-yr DTaP",
      "6-yr + maternal Tdap",
      "6-yr + 12-yr booster",
      "Next-gen trans-blocking"
    )),
    mod_lbl = recode(
      model,
      "M1_Spatial_Metapop"      = "M1: Spatial",
      "M2_AgeContact_SEIRV"     = "M2: Age-contact",
      "M3_LeakyAP_Asymptomatic" = "M3: Leaky-aP",
      "MultiModel_LOP_Ensemble" = "Ensemble consensus"
    ),
    mod_lbl = factor(mod_lbl, levels = c("M1: Spatial", "M2: Age-contact", "M3: Leaky-aP", "Ensemble consensus")),
    is_ens = model == "MultiModel_LOP_Ensemble"
  )

pal_c <- c(
  "M1: Spatial"        = "#DC2626",
  "M2: Age-contact"    = "#2563EB",
  "M3: Leaky-aP"       = "#D97706",
  "Ensemble consensus" = "#0F172A"
)
shp_c <- c("M1: Spatial" = 16, "M2: Age-contact" = 17, "M3: Leaky-aP" = 15, "Ensemble consensus" = 18)

p_c <- ggplot(df_c, aes(x = cases_averted_med, y = scen_lbl, colour = mod_lbl, shape = mod_lbl)) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.40) +
  geom_errorbarh(aes(xmin = ci90_lo, xmax = ci90_hi, linewidth = ifelse(is_ens, 0.90, 0.50)),
                 position = position_dodge(width = 0.58), height = 0.18) +
  geom_point(aes(size = ifelse(is_ens, 3.6, 2.5)), position = position_dodge(width = 0.58)) +
  scale_linewidth_identity() +
  scale_size_identity() +
  scale_colour_manual(values = pal_c, name = NULL) +
  scale_shape_manual(values = shp_c, name = NULL) +
  scale_x_continuous(limits = c(0, 78), breaks = seq(0, 75, 15)) +
  labs(title = "c", x = "Cumulative 2025-2035 pertussis cases averted (%, 90% UI)", y = NULL) +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.direction = "horizontal") +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

# ---------------------------------------------------------------------------
# Panel d: Multi-Model Policy Hub 2 — Measles/Rubella Elimination 2025-2035
# ---------------------------------------------------------------------------
df_d <- df_mr %>%
  mutate(
    strat_lbl = recode(
      strategy,
      "MR0_StatusQuo"               = "Status quo",
      "MR1_Delayed_Endemic_2028"    = "Delayed catch-up (2028)",
      "MR2_PostDesync_Uniform_2025" = "Post-desync uniform (2025)",
      "MR3_PostDesync_Targeted_2025"= "Post-desync targeted (2025)"
    ),
    strat_lbl = factor(strat_lbl, levels = c(
      "Status quo",
      "Delayed catch-up (2028)",
      "Post-desync uniform (2025)",
      "Post-desync targeted (2025)"
    )),
    mod_lbl = recode(
      model,
      "M1_Spatial_Metapop"      = "M1: Spatial",
      "M2_AgeContact_SEIRV"     = "M2: Age-contact",
      "M4_NegBin_Branching"     = "M4: NegBin branching",
      "MultiModel_LOP_Ensemble" = "Ensemble consensus"
    ),
    mod_lbl = factor(mod_lbl, levels = c("M1: Spatial", "M2: Age-contact", "M4: NegBin branching", "Ensemble consensus")),
    is_ens = model == "MultiModel_LOP_Ensemble"
  )

pal_d <- c(
  "M1: Spatial"          = "#DC2626",
  "M2: Age-contact"      = "#2563EB",
  "M4: NegBin branching" = "#0D9488",
  "Ensemble consensus"   = "#0F172A"
)
shp_d <- c("M1: Spatial" = 16, "M2: Age-contact" = 17, "M4: NegBin branching" = 15, "Ensemble consensus" = 18)

p_d <- ggplot(df_d, aes(x = elim_prob_pct, y = strat_lbl, colour = mod_lbl, shape = mod_lbl)) +
  geom_errorbarh(aes(xmin = elim_ci90_lo, xmax = elim_ci90_hi, linewidth = ifelse(is_ens, 0.90, 0.50)),
                 position = position_dodge(width = 0.58), height = 0.18) +
  geom_point(aes(size = ifelse(is_ens, 3.6, 2.5)), position = position_dodge(width = 0.58)) +
  scale_linewidth_identity() +
  scale_size_identity() +
  scale_colour_manual(values = pal_d, name = NULL) +
  scale_shape_manual(values = shp_d, name = NULL) +
  scale_x_continuous(limits = c(-2, 104), breaks = seq(0, 100, 25)) +
  labs(title = "d", x = "Sustained 2026-2035 elimination probability (%, 90% UI)", y = NULL) +
  theme_sci(8.6) +
  theme(legend.position = "bottom", legend.direction = "horizontal") +
  guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2))

fig5 <- (p_a | p_b) / (p_c | p_d) +
  plot_layout(widths = c(1.04, 1.0), heights = c(1.02, 1.0)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

ggsave(file.path(fig_dir, "fig5_multimodel_decision_hub.pdf"), fig5, width = 14.4, height = 10.4, device = cairo_pdf)
ggsave(file.path(fig_dir, "fig5_multimodel_decision_hub.png"), fig5, width = 14.4, height = 10.4, dpi = 300, bg = "white")
cat("Saved Fig 5 to", file.path(fig_dir, "fig5_multimodel_decision_hub.pdf"), "\n")
