#!/usr/bin/env Rscript
# Upgraded Publication-Grade Main Fig. 6 (Nature Communications Style, 300 dpi)
# Synthesizes China 76-yr + US Project Tycho Century (51 states) + GlobalID2 (9 nations)
# + UK UKHSA Native-Resolution Boundary Audit + Pure-Synthetic Zero-Shot Meta-Learning
#
# Outputs:
#   revision/ext_validation/figures/Fig_External_Validation.pdf
#   revision/ext_validation/figures/Fig_External_Validation.png (300 dpi)

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(tidyr)
  library(scales)
  library(patchwork)
  library(grid)
})

rev_dir  <- "/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision"
ext_dir  <- file.path(rev_dir, "ext_validation")
meta_dir <- file.path(rev_dir, "meta_ews", "uk_us_locked_holdout")
uk_dir   <- file.path(ext_dir, "results", "uk_us_validation", "uk_native_resolution")
fig_dir  <- file.path(ext_dir, "figures")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

# Standard half-up 3-decimal formatting matching manuscript & meta_ews tables (e.g., 0.8035 -> 0.804)
fmt3 <- function(x) sprintf("%.3f", floor(x * 1000 + 0.5 + 1e-9) / 1000)

# Exact theme matching Main Figs. 2 & 3 (theme_sci)
theme_sci <- function(base_size = 8.6) {
  theme_minimal(base_size = base_size, base_family = "sans") +
    theme(
      text = element_text(colour = "#0F172A"),
      plot.title = element_text(face = "bold", size = 12.5, colour = "#0F172A", margin = margin(b = 3)),
      plot.title.position = "plot",
      plot.subtitle = element_text(size = base_size - 0.8, colour = "#475569", margin = margin(b = 4)),
      axis.title = element_text(size = base_size - 0.2, face = "bold", colour = "#1E293B"),
      axis.text = element_text(size = base_size - 0.8, colour = "#334155"),
      axis.line = element_line(colour = "#334155", linewidth = 0.35),
      axis.ticks = element_line(colour = "#334155", linewidth = 0.28),
      panel.grid.major = element_line(colour = "#E2E8F0", linewidth = 0.26),
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "#F1F5F9", colour = NA),
      strip.text = element_text(face = "bold", size = base_size - 0.8, colour = "#0F172A"),
      legend.title = element_text(face = "bold", size = base_size - 0.7),
      legend.text = element_text(size = base_size - 0.85),
      legend.key.size = unit(0.32, "cm"),
      plot.margin = margin(5, 8, 5, 8)
    )
}

# ==============================================================================
# Panel a: Cross-Archive 12/12 Large-Population Scaling Law
# Source: revision/meta_ews/uk_us_locked_holdout/elimination_scaling_law_ledger.csv
# ==============================================================================
df_scale <- read.csv(file.path(meta_dir, "elimination_scaling_law_ledger.csv"), stringsAsFactors = FALSE)

short_lbl_a <- c(
  "US_Diphtheria_City_Retreat_1922_1947" = "US Diphtheria",
  "CN_Pertussis_wP_Retreat_1990_1999"    = "CN Pertussis wP",
  "US_Mumps_ElimRetreat_1974_2002"       = "US Mumps",
  "US_Smallpox_Eradication_1934_1952"    = "US Smallpox",
  "CN_ECM_DeepRetreat_1988_2019"         = "CN ECM",
  "US_Polio_ElimRetreat_1958_1968"       = "US Polio",
  "US_Pertussis_wPTrough_1978_1989"      = "US Pertussis wP",
  "DEU_Measles_Control_2001_2020"        = "DE Measles (<100M)*",
  "CN_Polio_TrueElim_1991_1999"          = "CN Polio",
  "US_Rubella_ElimRetreat_1972_2002"     = "US Rubella",
  "US_Measles_Post1991_Elim_1991_2002"   = "US Measles 91-02",
  "CN_Diphtheria_TrueElim_1980_1999"     = "CN Diphtheria",
  "JPN_Measles_ElimRetreat_2012_2020"    = "JP Measles",
  "AUS_Measles_ElimRetreat_2000_2015"    = "AU Measles (<200/yr)",
  "KOR_Measles_ElimRetreat_2001_2014"    = "KR Measles (<200/yr)"
)

arch_pretty <- c(
  "China_76yr"           = "China 76-yr (>=100M)",
  "US_Tycho_Century"     = "US Century (>=100M)",
  "GlobalID2_9Countries" = "GlobalID2"
)

# Hand-tuned zero-overlap label anchors (log-x, y, hjust)
lbl_pos_a <- tibble::tribble(
  ~episode_id,                             ~lx,    ~ly,    ~hj,
  "US_Diphtheria_City_Retreat_1922_1947",  17500, -0.10,   1.0,
  "CN_Pertussis_wP_Retreat_1990_1999",      7642,  0.34,   0.5,
  "US_Mumps_ElimRetreat_1974_2002",         6600, -0.44,   0.0,
  "US_Smallpox_Eradication_1934_1952",      5100, -0.66,   0.0,
  "CN_ECM_DeepRetreat_1988_2019",           3300, -0.84,   0.0,
  "US_Polio_ElimRetreat_1958_1968",         1800, -0.40,   1.0,
  "US_Pertussis_wPTrough_1978_1989",        1280, -0.88,   1.0,
  "DEU_Measles_Control_2001_2020",           967,  0.40,   0.5,
  "CN_Polio_TrueElim_1991_1999",             800, -0.04,   0.5,
  "US_Rubella_ElimRetreat_1972_2002",        840, -0.52,   0.0,
  "US_Measles_Post1991_Elim_1991_2002",      410, -0.86,   1.0,
  "CN_Diphtheria_TrueElim_1980_1999",        305, -0.35,   1.0,
  "JPN_Measles_ElimRetreat_2012_2020",       265, -0.09,   0.0,
  "AUS_Measles_ElimRetreat_2000_2015",        95,  0.10,   0.0,
  "KOR_Measles_ElimRetreat_2001_2014",        42, -0.68,   0.0
)

df_a <- df_scale %>%
  mutate(
    tag = unname(short_lbl_a[episode_id]),
    archive_lbl = factor(
      unname(arch_pretty[archive]),
      levels = c("China 76-yr (>=100M)", "US Century (>=100M)", "GlobalID2")
    ),
    pop_grp = ifelse(pop_tier == "LargePop_>=100M", "Large-pop (>=100M)", "Small/Med-pop (<100M)")
  ) %>%
  left_join(lbl_pos_a, by = "episode_id")

arch_pal <- c(
  "China 76-yr (>=100M)" = "#DC2626",
  "US Century (>=100M)"  = "#2563EB",
  "GlobalID2"            = "#7C3AED"
)

p_a <- ggplot(df_a, aes(x = med_ann_cases)) +
  # Shaded regions
  annotate("rect", xmin = 30, xmax = 200, ymin = -0.98, ymax = 0.99, fill = "#FEF3C7", alpha = 0.55) +
  annotate("rect", xmin = 200, xmax = 32000, ymin = -0.98, ymax = 0, fill = "#ECFDF5", alpha = 0.55) +
  geom_vline(xintercept = 200, linetype = "dashed", colour = "#D97706", linewidth = 0.55) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.45) +
  # Region annotations (zero overlap)
  annotate("text", x = 34, y = 0.96, label = "Sparse inversion zone\n(<200/yr; AR(1) flips +)",
           hjust = 0, vjust = 1, size = 2.40, fontface = "bold", colour = "#92400E", lineheight = 1.06) +
  annotate("label", x = 29500, y = 0.96,
           label = "Large-pop (>=100M, >=215/yr): 12/12 multilag & Persist5 neg (100%)\n11/12 AR(1) neg | 10/10 spatial AR(1) neg\nFilled = multilag recovery | Open = AR(1) | *DE: incomplete control",
           hjust = 1, vjust = 1, size = 2.15, fontface = "bold", colour = "#065F46",
           fill = alpha("white", 0.94), label.size = 0.25, lineheight = 1.12) +
  # Vertical connector between multilag_recovery and classical AR(1)
  geom_segment(
    aes(xend = med_ann_cases, y = tau_csd_multilag_recovery, yend = tau_csd_ar1_spearman, colour = archive_lbl),
    linewidth = 0.55, alpha = 0.55, show.legend = FALSE
  ) +
  # Thin pointer segments from multilag point to label
  geom_segment(
    aes(x = med_ann_cases, xend = lx, y = tau_csd_multilag_recovery, yend = ly),
    colour = "#94A3B8", linewidth = 0.25, alpha = 0.70
  ) +
  # Open circles = classical AR(1)
  geom_point(
    aes(y = tau_csd_ar1_spearman, colour = archive_lbl),
    shape = 21, fill = "white", size = 2.1, stroke = 0.75, show.legend = FALSE
  ) +
  # Filled points = csd_multilag_recovery (shape = pop tier)
  geom_point(
    aes(y = tau_csd_multilag_recovery, fill = archive_lbl, shape = pop_grp),
    colour = "#0F172A", size = 3.1, stroke = 0.55, alpha = 0.95
  ) +
  geom_text(
    aes(x = lx, y = ly, label = tag, hjust = hj, colour = archive_lbl),
    size = 2.20, fontface = "bold", show.legend = FALSE
  ) +
  scale_x_log10(
    limits = c(30, 32000),
    breaks = c(50, 200, 500, 1000, 5000, 15000),
    labels = c("50", "200", "500", "1,000", "5,000", "15,000"),
    expand = c(0.01, 0)
  ) +
  scale_y_continuous(limits = c(-0.98, 0.99), breaks = seq(-0.8, 0.8, 0.4)) +
  scale_fill_manual(values = arch_pal, name = "Archive") +
  scale_colour_manual(values = arch_pal) +
  scale_shape_manual(values = c("Large-pop (>=100M)" = 21, "Small/Med-pop (<100M)" = 23), name = "Population") +
  guides(
    fill  = guide_legend(override.aes = list(shape = 21, size = 2.7), nrow = 1, order = 1),
    shape = guide_legend(override.aes = list(fill = "#94A3B8", size = 2.6), nrow = 1, order = 2)
  ) +
  labs(
    title = "a",
    subtitle = "Cross-continental 12/12 population-scale law across 15 historical eliminations",
    x = "Median annual reported cases (log scale)",
    y = expression("Elimination Kendall's " * tau * " (expect < 0)")
  ) +
  theme_sci(8.5) +
  theme(
    legend.position = "bottom",
    legend.box = "vertical",
    legend.spacing.y = unit(0.05, "cm"),
    legend.margin = margin(t = -3)
  )

# ==============================================================================
# Panel b: Pre-Pandemic Century-Scale Bidirectional Spatial Symmetry + GlobalID2
# Sources: us_tycho_spatial_synchrony_trends.csv & ext_val_spatial_synchrony_trends.csv
# ==============================================================================
us_sp <- read.csv(file.path(ext_dir, "results", "uk_us_validation", "us_tycho_spatial_synchrony_trends.csv"), stringsAsFactors = FALSE)
gl_sp <- read.csv(file.path(ext_dir, "results", "globalid_subnational", "ext_val_spatial_synchrony_trends.csv"), stringsAsFactors = FALSE)

pick_row <- function(df, id_col, id_val, use_fixed, label, group_lbl) {
  r <- df[df[[id_col]] == id_val, ][1, ]
  tibble::tibble(
    label = label,
    group = group_lbl,
    tau   = if (use_fixed) r$tau_fixed else r$tau_active,
    lo    = if (use_fixed) r$boot_ci_fixed_lo else r$boot_ci_active_lo,
    hi    = if (use_fixed) r$boot_ci_fixed_hi else r$boot_ci_active_hi,
    p     = if (use_fixed) r$p_boot_fixed else r$p_boot_active
  )
}

df_b <- bind_rows(
  # Group 1: US 51-State Pre-Pandemic Elimination Decoupling (6/6 negative)
  pick_row(us_sp, "episode_id", "US_Polio_Elim_1958_1968",        TRUE,  "US Polio (1958-68, 44 st.)",          "Pre-pandemic elimination (US 51-state)"),
  pick_row(us_sp, "episode_id", "US_Pertussis_wP_1978_1989",      FALSE, "US Pertussis wP (1978-89, active)",   "Pre-pandemic elimination (US 51-state)"),
  pick_row(us_sp, "episode_id", "US_Mumps_Retreat_1974_2002",     TRUE,  "US Mumps (1974-2002, 38 st.)",        "Pre-pandemic elimination (US 51-state)"),
  pick_row(us_sp, "episode_id", "US_Rubella_Elim_1972_2002",      TRUE,  "US Rubella (1972-2002, 8 st.)",       "Pre-pandemic elimination (US 51-state)"),
  pick_row(us_sp, "episode_id", "US_Measles_Post91_Elim_1991_2002",TRUE, "US Measles (1991-2002, 39 st.)",      "Pre-pandemic elimination (US 51-state)"),
  pick_row(us_sp, "episode_id", "US_Smallpox_Erad_1934_1952",     TRUE,  "US Smallpox (1934-52, 47 st.)",       "Pre-pandemic elimination (US 51-state)"),
  # Group 2: Pre-Pandemic Endogenous Re-Synchronization (no COVID-NPI)
  pick_row(us_sp, "episode_id", "US_Pertussis_FullPost78_1978_2011",TRUE,"US Pertussis (1978-2011, 41 st.)",    "Pre-pandemic endogenous re-sync"),
  pick_row(us_sp, "episode_id", "US_Pertussis_Pre2012_1997_2011", TRUE,  "US Pertussis (1997-2011, 41 st.)",    "Pre-pandemic endogenous re-sync"),
  pick_row(gl_sp, "window_spec","Australia_Pertussis_2004_2008",  TRUE,  "Australia Pertussis (2004-08, 8 st.)","Pre-pandemic endogenous re-sync"),
  pick_row(gl_sp, "window_spec","Brazil_Pertussis_2011_2015",     TRUE,  "Brazil Pertussis wP (2011-15, 27 st.)","Pre-pandemic endogenous re-sync"),
  # Group 3: Post-COVID-NPI Re-Synchronization (GlobalID2)
  pick_row(gl_sp, "window_spec","Sweden_Pertussis_2020_2026",     TRUE,  "Sweden Pertussis (2020-26, 21 cty.)", "Post-COVID-NPI re-sync (GlobalID2)"),
  pick_row(gl_sp, "window_spec","Germany_Pertussis_2013_2023",    TRUE,  "Germany Pertussis (2013-23, 16 st.)", "Post-COVID-NPI re-sync (GlobalID2)"),
  pick_row(gl_sp, "window_spec","Japan_Pertussis_2022_2026",      TRUE,  "Japan Pertussis (2022-26, 47 pref.)", "Post-COVID-NPI re-sync (GlobalID2)"),
  pick_row(gl_sp, "window_spec","United States_Pertussis_2018_2026",FALSE,"US Pertussis (2018-26, 51 jurisd.)", "Post-COVID-NPI re-sync (GlobalID2)")
) %>%
  mutate(
    group = factor(group, levels = c(
      "Pre-pandemic elimination (US 51-state)",
      "Pre-pandemic endogenous re-sync",
      "Post-COVID-NPI re-sync (GlobalID2)"
    )),
    sig = p < 0.05,
    p_lbl = ifelse(p <= 0.001, "P = 0.001", sprintf("P = %.3f", p)),
    y_order = rev(row_number())
  )

grp_pal_b <- c(
  "Pre-pandemic elimination (US 51-state)" = "#2563EB",
  "Pre-pandemic endogenous re-sync"        = "#DC2626",
  "Post-COVID-NPI re-sync (GlobalID2)"     = "#D97706"
)

p_b <- ggplot(df_b, aes(x = tau, y = y_order, colour = group)) +
  geom_hline(yintercept = c(4.5, 8.5), linetype = "dotted", colour = "#94A3B8", linewidth = 0.45) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "#475569", linewidth = 0.45) +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.25, linewidth = 0.65, alpha = 0.85) +
  geom_point(aes(fill = ifelse(sig, as.character(group), "ns")),
             shape = 21, size = 2.8, stroke = 0.75) +
  geom_text(aes(x = 1.04, label = p_lbl), hjust = 0, size = 2.15, fontface = "bold", colour = "#334155") +
  annotate("text", x = -0.98, y = 14.42, label = "6/6 US pre-pandemic eliminations decouple",
           hjust = 0, size = 2.25, fontface = "bold", colour = "#1D4ED8") +
  annotate("text", x = -0.98, y = 8.15, label = "Pre-pandemic re-sync",
           hjust = 0, size = 2.25, fontface = "bold", colour = "#991B1B") +
  annotate("text", x = -0.98, y = 4.15, label = "Post-NPI re-sync",
           hjust = 0, size = 2.25, fontface = "bold", colour = "#B45309") +
  scale_colour_manual(values = grp_pal_b, name = NULL) +
  scale_fill_manual(
    values = c(grp_pal_b, "ns" = "white"),
    guide = "none"
  ) +
  scale_y_continuous(breaks = df_b$y_order, labels = df_b$label, limits = c(0.4, 14.75)) +
  scale_x_continuous(
    limits = c(-1.00, 1.38),
    breaks = c(-1.0, -0.5, 0.0, 0.5, 1.0),
    labels = c("-1.0", "-0.5", "0.0", "0.5", "1.0")
  ) +
  labs(
    title = "b",
    subtitle = "Century-scale bidirectional spatial symmetry (1,000-rep state-network bootstrap)",
    x = expression("Subnational spatial synchrony Kendall's " * tau * " (95% bootstrap CI)"),
    y = NULL
  ) +
  theme_sci(8.3) +
  theme(
    axis.text.y = element_text(size = 7.15),
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.margin = margin(t = -3)
  ) +
  guides(colour = guide_legend(nrow = 2))

# ==============================================================================
# Panel c: Pure-Synthetic Zero-Shot Meta-Learning Two-Regime Duality & Minimax
# Source: revision/meta_ews/uk_us_locked_holdout/three_archive_minimax_summary.csv
# ==============================================================================
df_mm <- read.csv(file.path(meta_dir, "three_archive_minimax_summary.csv"), stringsAsFactors = FALSE)

c_specs <- tibble::tribble(
  ~stratum,                        ~model,                        ~model_lbl,
  "All_Labeled_Temporal",          "ann_mean",                    "Naive annual cases",
  "All_Labeled_Temporal",          "csd_ar1_spearman",            "Classical AR(1)",
  "All_Labeled_Temporal",          "csd_multilag_recovery",       "Multilag recovery",
  "All_Labeled_Temporal",          "MonoLogistic_Temp20",         "MonoLogistic Temp20 (full)",
  "All_Labeled_Temporal",          "Locked_MonoLog_Persist5",     "Locked MonoLog Persist5",
  "All_Labeled_Temporal",          "Locked_epiFFORMA_Persist5",   "Locked epiFFORMA Persist5",
  "Subnational_Overlap_SpatioTemp","EqualWeight_SpatioTemp24",    "EqualWt SpatioTemp24 (subnat)*"
)

df_c <- c_specs %>%
  left_join(df_mm, by = c("stratum", "model")) %>%
  select(model_lbl, auc_china, auc_us_specB, auc_globalid2, pooled_3archive, min_3archive) %>%
  pivot_longer(-model_lbl, names_to = "col_key", values_to = "auc") %>%
  mutate(
    model_lbl = factor(model_lbl, levels = rev(c_specs$model_lbl)),
    col_lbl = factor(
      col_key,
      levels = c("auc_china", "auc_us_specB", "auc_globalid2", "pooled_3archive", "min_3archive"),
      labels = c("China 76-yr\n(n = 84)", "US Non-NPI\n(Locked, 169)", "GlobalID2\n(NPI, 130)", "3-Archive\nPooled (383)", "3-Archive\nMinimax Floor")
    ),
    txt = fmt3(auc),
    txt_col = ifelse(auc >= 0.80 | auc <= 0.52, "white", "#0F172A")
  )

p_c <- ggplot(df_c, aes(x = col_lbl, y = model_lbl, fill = auc)) +
  geom_tile(colour = "white", linewidth = 0.9) +
  geom_text(aes(label = txt, colour = txt_col), size = 2.75, fontface = "bold") +
  # Subtle divider before summary columns (Pooled & Minimax)
  geom_vline(xintercept = 3.5, colour = "#0F172A", linewidth = 0.75) +
  scale_colour_identity() +
  scale_fill_gradient2(
    low = "#B91C1C", mid = "#FEF9C3", high = "#0F766E",
    midpoint = 0.67, limits = c(0.45, 0.92), oob = squish,
    name = "ROC AUC",
    breaks = c(0.50, 0.65, 0.80, 0.90)
  ) +
  labs(
    title = "c",
    subtitle = "Pure-synthetic zero-shot two-regime duality & 3-archive minimax (*subnational overlap N = 269)",
    x = NULL,
    y = NULL,
    caption = "China pre-2004 frozen threshold -> US blind transfer: MonoLogistic Temp20 78.4% & epiFFORMA ST24 79.1% bal. acc. vs Classical AR(1) 50.9%"
  ) +
  theme_sci(8.4) +
  theme(
    panel.grid = element_blank(),
    axis.line = element_blank(),
    axis.ticks = element_blank(),
    axis.text.x = element_text(size = 7.4, face = "bold", colour = "#0F172A", lineheight = 1.05),
    axis.text.y = element_text(size = 7.6, face = "bold", colour = "#0F172A"),
    plot.caption = element_text(size = 7.1, face = "bold", colour = "#1E3A8A", hjust = 0, margin = margin(t = 5)),
    legend.position = "bottom",
    legend.key.width = unit(1.15, "cm"),
    legend.key.height = unit(0.24, "cm"),
    legend.margin = margin(t = -2)
  )

# ==============================================================================
# Panel d: Sim-to-Real Variance Inversion & UK Native-Resolution Boundary Audit
# Composite: d_top (csd_variance sign flip) + d_bot (UK Pertussis Q + UK Measles 9-Region Sync)
# ==============================================================================
df_var <- df_mm %>%
  filter(model == "csd_variance", stratum %in% c("All_Labeled_Temporal", "Matched_1k_10k_Temporal")) %>%
  select(stratum, auc_globalid2, auc_china, auc_us_specB) %>%
  pivot_longer(-stratum, names_to = "archive", values_to = "auc") %>%
  mutate(
    archive_lbl = factor(
      archive,
      levels = c("auc_globalid2", "auc_china", "auc_us_specB"),
      labels = c("GlobalID2\n(Sparse/NPI)", "China 76-yr\n(Large-pop)", "US Century\n(Non-NPI, Locked)")
    ),
    stratum_lbl = factor(
      stratum,
      levels = c("All_Labeled_Temporal", "Matched_1k_10k_Temporal"),
      labels = c("All labeled", "Matched 1k-10k")
    ),
    sign_grp = ifelse(auc < 0.50, "Inverted (<0.50)", "Theoretical (>0.50)")
  )

p_d_top <- ggplot(df_var, aes(x = archive_lbl, y = auc, fill = sign_grp, alpha = stratum_lbl)) +
  annotate("rect", xmin = 0.45, xmax = 3.55, ymin = 0, ymax = 0.50, fill = "#FEE2E2", alpha = 0.45) +
  geom_hline(yintercept = 0.50, linetype = "dashed", colour = "#DC2626", linewidth = 0.50) +
  geom_col(position = position_dodge(width = 0.68), width = 0.58, colour = "#0F172A", linewidth = 0.35) +
  geom_text(
    aes(label = fmt3(auc), group = stratum_lbl),
    position = position_dodge(width = 0.68),
    vjust = -0.35, size = 2.35, fontface = "bold", colour = "#0F172A", alpha = 1
  ) +
  annotate("text", x = 0.50, y = 0.46, label = "Sim-to-real variance\ninversion (<0.50)",
           hjust = 0, vjust = 1, size = 2.25, fontface = "bold", colour = "#991B1B", lineheight = 1.05) +
  scale_fill_manual(values = c("Inverted (<0.50)" = "#DC2626", "Theoretical (>0.50)" = "#2563EB"), name = NULL) +
  scale_alpha_manual(values = c("All labeled" = 0.92, "Matched 1k-10k" = 0.48), name = NULL) +
  guides(
    alpha = guide_legend(override.aes = list(fill = "#475569"), order = 1),
    fill  = guide_legend(order = 2)
  ) +
  scale_y_continuous(limits = c(0, 0.84), breaks = c(0.0, 0.25, 0.50, 0.75)) +
  labs(
    title = "d",
    subtitle = "Sim-to-real variance sign inversion (top) & UK UKHSA native-resolution boundary audit (bottom)",
    x = NULL,
    y = "Variance AUC"
  ) +
  theme_sci(8.2) +
  theme(
    legend.position = "top",
    legend.margin = margin(b = -4, t = -2),
    axis.text.x = element_text(size = 7.4, face = "bold"),
    plot.margin = margin(5, 8, 2, 8)
  )

# UK Bottom-Left: UKHSA Quarterly Pertussis (2016Q4-2026Q2 trailing 4q annual cases vs 200/yr floor)
df_uk_q <- read.csv(file.path(uk_dir, "uk_pertussis_quarterly_20q_ews.csv"), stringsAsFactors = FALSE) %>%
  filter(method == "causal_within_gauss") %>%
  mutate(yr_dec = year + (quarter - 0.5) / 4.0)

p_d_ukq <- ggplot(df_uk_q, aes(x = yr_dec, y = trailing_4q_cases)) +
  annotate("rect", xmin = 2020.4, xmax = 2023.4, ymin = 30, ymax = 25000, fill = "#FEF3C7", alpha = 0.65) +
  geom_hline(yintercept = 200, linetype = "dashed", colour = "#D97706", linewidth = 0.50) +
  geom_line(colour = "#0F172A", linewidth = 0.75) +
  geom_point(aes(fill = below_200_yr_floor == "True"), shape = 21, size = 1.75, colour = "#0F172A", stroke = 0.35) +
  annotate("text", x = 2021.9, y = 21500, label = "COVID NPI trough\n10/24 wins <200/yr\n(2021=49, 2022=68)",
           hjust = 0.5, vjust = 1, size = 2.00, fontface = "bold", colour = "#92400E", lineheight = 1.04) +
  annotate("text", x = 2016.5, y = 48, label = "Pre-24 Q-AR(1):\nIAAFT P=0.06-0.89",
           hjust = 0, vjust = 0, size = 1.95, fontface = "bold", colour = "#334155", lineheight = 1.04) +
  annotate("text", x = 2026.5, y = 140, label = "200/yr floor",
           hjust = 1, vjust = 1, size = 1.85, fontface = "bold", colour = "#B45309") +
  scale_fill_manual(values = c("FALSE" = "#2563EB", "TRUE" = "#DC2626"), guide = "none") +
  scale_y_log10(
    limits = c(30, 25000),
    breaks = c(50, 200, 1000, 10000),
    labels = c("50", "200", "1k", "10k")
  ) +
  scale_x_continuous(breaks = c(2017, 2020, 2023, 2026)) +
  labs(
    title = NULL,
    subtitle = "UK quarterly pertussis (58 qtrs)",
    x = "Quarter end year",
    y = "Trailing 4-qtr cases"
  ) +
  theme_sci(7.8) +
  theme(
    plot.subtitle = element_text(size = 7.4, face = "bold", colour = "#0F172A", margin = margin(b = 2)),
    plot.margin = margin(2, 5, 4, 8)
  )

# UK Bottom-Right: UKHSA Weekly 9-Region Measles Spatial Synchrony (2024-09 to 2026-10)
df_uk_m <- read.csv(file.path(uk_dir, "uk_measles_9region_weekly_synchrony.csv"), stringsAsFactors = FALSE) %>%
  mutate(date = as.Date(week_start_date))

p_d_ukm <- ggplot(df_uk_m, aes(x = date)) +
  annotate("rect", xmin = as.Date("2024-09-16"), xmax = as.Date("2025-10-27"), ymin = -0.10, ymax = 0.44,
           fill = "#EFF6FF", alpha = 0.70) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#64748B", linewidth = 0.35) +
  geom_line(aes(y = mean_r_detrended), colour = "#94A3B8", linetype = "dotted", linewidth = 0.75) +
  geom_line(aes(y = mean_r_raw_log1p), colour = "#7C3AED", linewidth = 0.85) +
  annotate("text", x = as.Date("2024-10-01"), y = 0.425,
           label = "Post-24 retreat:\ntau=-0.717, P=0.032\n(dotted: detrended, P=0.85)",
           hjust = 0, vjust = 1, size = 1.90, fontface = "bold", colour = "#5B21B6", lineheight = 1.04) +
  annotate("text", x = as.Date("2026-10-01"), y = -0.09,
           label = "Pre-26 wave: P=0.318\n0/3 UK mo CSVs >=48m",
           hjust = 1, vjust = 0, size = 1.90, fontface = "bold", colour = "#334155", lineheight = 1.04) +
  scale_y_continuous(limits = c(-0.10, 0.44), breaks = c(0.0, 0.2, 0.4)) +
  scale_x_date(date_breaks = "8 months", date_labels = "%Y-%m") +
  labs(
    title = NULL,
    subtitle = "UK weekly measles (9 regions)",
    x = "52-wk window end",
    y = "Mean 9-region r"
  ) +
  theme_sci(7.8) +
  theme(
    plot.subtitle = element_text(size = 7.4, face = "bold", colour = "#0F172A", margin = margin(b = 2)),
    axis.text.x = element_text(size = 6.8),
    plot.margin = margin(2, 8, 4, 4)
  )

p_d <- p_d_top / (p_d_ukq | p_d_ukm) + plot_layout(heights = c(1.08, 1.0))

# ==============================================================================
# Combine All 4 Panels & Export PDF + 300 dpi PNG
# ==============================================================================
top_row <- (p_a | p_b) + plot_layout(widths = c(1.05, 1.05))
bot_row <- (p_c | p_d) + plot_layout(widths = c(1.06, 1.04))

fig_ext <- top_row / bot_row +
  plot_layout(heights = c(1.06, 1.02)) +
  plot_annotation(theme = theme(plot.margin = margin(6, 6, 6, 6)))

pdf_path <- file.path(fig_dir, "Fig_External_Validation.pdf")
png_path <- file.path(fig_dir, "Fig_External_Validation.png")

ggsave(pdf_path, fig_ext, width = 15.6, height = 11.6, device = cairo_pdf)
ggsave(png_path, fig_ext, width = 15.6, height = 11.6, dpi = 300, bg = "white")
cat("Saved:", pdf_path, "\nSaved:", png_path, "\n")
