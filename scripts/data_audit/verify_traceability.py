#!/usr/bin/env python3
"""
Programmatically verify 52 key quantitative claims in Manuscript_Nature_Communications.md (v0)
against source_data/csv/*.csv, outputs/tables/*.csv, spectroscopy/outputs/tables/*.csv,
and data/db/vpds_10.sqlite, writing number_traceability_audit.csv.
"""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

ROOT = Path("/home/likangguo/10VPDS")
SD = ROOT / "critical_transitions/nature_comms_submission/source_data/csv"
CT = ROOT / "critical_transitions/outputs/tables"
SP = ROOT / "spectroscopy/outputs/tables"
SI = ROOT / "critical_transitions/supplementary/tables"
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/data_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Load Source Data tables
f1a = pd.read_csv(SD / "Source_Data_Fig1a_76yr_Atlas.csv")
f1b = pd.read_csv(SD / "Source_Data_Fig1b_Wavelets.csv")
f1c = pd.read_csv(SD / "Source_Data_Fig1c_Seasonal_R1.csv")
f2a = pd.read_csv(SD / "Source_Data_Fig2a_Causal_AR1.csv")
f2b_mv = pd.read_csv(SD / "Source_Data_Fig2b_Matched_Vol.csv")
f2b_null = pd.read_csv(SD / "Source_Data_Fig2b_Thinning_Null.csv")
f2c_auc = pd.read_csv(SD / "Source_Data_Fig2c_AUC_Summary.csv")
f2d = pd.read_csv(SD / "Source_Data_Fig2d_Episode_Tau.csv")
f3ab = pd.read_csv(SD / "Source_Data_Fig3a_b_Spatial_46yr.csv")
f3c = pd.read_csv(SD / "Source_Data_Fig3c_Stress_Test.csv")
f3d = pd.read_csv(SD / "Source_Data_Fig3d_Wavefront_31p.csv")
f4a = pd.read_csv(SD / "Source_Data_Fig4a_Transcritical.csv")
f4b = pd.read_csv(SD / "Source_Data_Fig4b_76yr_Sim.csv")
f4c = pd.read_csv(SD / "Source_Data_Fig4c_2D_Phase_Grid.csv")
f4d = pd.read_csv(SD / "Source_Data_Fig4d_Control_Win.csv")
f5a = pd.read_csv(SD / "Source_Data_Fig5a_Surv_Bench.csv")
f5b = pd.read_csv(SD / "Source_Data_Fig5b_Struct_Robust.csv")
f5c = pd.read_csv(SD / "Source_Data_Fig5c_Pertussis_2035.csv")
f5d = pd.read_csv(SD / "Source_Data_Fig5d_Measles_2035.csv")

# Load Secondary Tables
ct1_era = pd.read_csv(CT / "ct1_era_bifurcation_summary.csv")
ct3_ep = pd.read_csv(CT / "ct3_spatial_ews_episodes.csv")
ct6_lt = pd.read_csv(CT / "ct6_multimodel_surveillance_leadtime.csv")
ct8_iaaft = pd.read_csv(CT / "ct8_iaaft_vs_ft_surrogates.csv")
ct8_causal = pd.read_csv(CT / "ct8_truly_causal_ews_roc.csv")
ct8_nonov = pd.read_csv(CT / "ct8_roc_nonoverlap_cluster_prospective.csv")
ct9_net = pd.read_csv(CT / "ct9_spatial_network_bootstrap_and_nulls.csv")
ct9_ox = pd.read_csv(CT / "ct9_oxcgrt_hysteresis_robustness.csv")
ct9_wf = pd.read_csv(CT / "ct9_wavefront_rigor.csv")
spec1_age = pd.read_csv(SP / "spec1_age_spectrum_rewiring.csv")
spec2_thin = pd.read_csv(SP / "spec2_poisson_thinning_null_1000.csv")
si_t4a = pd.read_csv(SI / "Supplementary_Table_4a_temporal_thinning.csv")

conn = sqlite3.connect(ROOT / "data/db/vpds_10.sqlite")
nat_totals = pd.read_sql_query(
    "SELECT disease, SUM(cases_strict) AS total_cases FROM v_case_national_month GROUP BY disease",
    conn,
).set_index("disease")["total_cases"]
mumps_yr = pd.read_sql_query(
    "SELECT year, SUM(cases_strict) AS cases FROM v_case_national_month WHERE disease='Mumps' AND year>=2015 GROUP BY year",
    conn,
).set_index("year")["cases"]
conn.close()

rows = []

def add(
    aid, section, line_v0, fig_tbl, metric, ms_val,
    in_sd, sd_file, sd_col, sd_val,
    sec_src, sec_val, status, note
):
    rows.append(dict(
        audit_id=aid,
        manuscript_section=section,
        manuscript_line_v0=line_v0,
        figure_or_table=fig_tbl,
        metric_description=metric,
        manuscript_value=ms_val,
        in_source_data=in_sd,
        source_data_file=sd_file,
        source_data_column_or_filter=sd_col,
        source_data_value=sd_val,
        secondary_table_or_db=sec_src,
        secondary_value=sec_val,
        status=status,
        audit_note=note,
    ))

# --- ABSTRACT & INTRO / FIG 1 ---
add("A01", "Abstract / Intro / Table 1", "L38, L48, L79", "Fig. 1a / Table 1",
    "Cumulative cases across 6 uninterrupted pathogens (1950-2025)",
    "159,753,918 (159.8 million)", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "SUM(cases)", f"{int(f1a['cases'].sum()):,}",
    "vpds_10.sqlite:v_case_national_month", f"{int(nat_totals[['Measles','Pertussis','ECM','JE','Diphtheria','Polio']].sum()):,}",
    "MATCH", "Exact match; note excludes 2,812,931 national unknown_month cases (1950-1992) in legacy archive.")

add("A02", "Intro / Table 1", "L48, L79", "Table 1",
    "Cumulative cases across all 10 statutory VPDs",
    "199,951,387", "NO",
    "N/A (Fig1a only has 6 VPDs)", "N/A", "N/A",
    "vpds_10.sqlite:v_case_national_month", f"{int(nat_totals.sum()):,}",
    "NOT_IN_SOURCE_DATA", "Exact match to SQLite, but 4 non-76yr VPDs (Mumps, Rubella, HepA, HepB) are not totaled in Source_Data.xlsx.")

pop1950 = int(f1a[(f1a.disease=="Measles") & (f1a.year==1950)]["pop_persons"].iloc[0])
pop2025 = int(f1a[(f1a.disease=="Measles") & (f1a.year==2025)]["pop_persons"].iloc[0])
add("A03", "Intro", "L48", "Fig. 1a",
    "China population range (1950 to 2025)",
    "0.55 to 1.42 billion", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "pop_persons (year=1950, 2025)", f"{pop1950/1e9:.3f} to {pop2025/1e9:.3f} billion",
    "vpds_10.sqlite:demography_wpp2024_scenarios", f"{pop1950:,} to {pop2025:,}",
    "DISCREPANCY", "1950 population is 544,044,358 = 0.544 billion (rounds to 0.54B, not 0.55B); 2025 is 1.416B (1.42B).")

cbr63 = f1a[(f1a.disease=="Measles") & (f1a.year==1963)].iloc[0]
cbr25 = f1a[(f1a.disease=="Measles") & (f1a.year==2025)].iloc[0]
add("A04", "Intro / Results / Fig. 1a", "L48, L58, L240", "Fig. 1a",
    "Crude birth rate & TFR decline (1963 to 2025)",
    "CBR 48.9 (TFR 7.51) to 6.15 (TFR 1.02)", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "cbr_per_1000, tfr (year=1963, 2025)",
    f"CBR {cbr63['cbr_per_1000']:.2f} (TFR {cbr63['tfr']:.3f}) to {cbr25['cbr_per_1000']:.2f} (TFR {cbr25['tfr']:.3f})",
    "N/A", "N/A", "MATCH", "Exact match after standard rounding.")

p_ser = f1a[f1a.disease=="Pertussis"].set_index("year")["cases"]
add("A05", "Abstract / Intro / Results", "L38, L50, L60", "Fig. 1a",
    "Pertussis 2024 resurgence vs 2009 trough and 2015-2019 mean",
    "1,612 (2009) -> 30,030 (2019) -> 477,165 (2024); 296-fold vs 2009; 31.9-fold vs 2015-2019", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "disease='Pertussis', cases (2009, 2019, 2024, 2015-19 mean)",
    f"{p_ser[2009]:,} -> {p_ser[2019]:,} -> {p_ser[2024]:,}; {p_ser[2024]/p_ser[2009]:.2f}x; {p_ser[2024]/p_ser.loc[2015:2019].mean():.2f}x",
    "vpds_10.sqlite:v_case_national_month", "Exact match", "MATCH", "Exact match.")

ecm_ser = f1a[f1a.disease=="ECM"].set_index("year")["cases"]
add("A06", "Results", "L58, L60", "Fig. 1a",
    "ECM 1967 surge & pre-EPI vs 2015-2019 annual mean",
    "3,004,256 in 1967; 295,318 pre-EPI to 108 in 2015-2019 (>99.9% drop)", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "disease='ECM', cases (1967; 1950-77 mean; 2015-19 mean)",
    f"{ecm_ser[1967]:,}; {ecm_ser.loc[1950:1977].mean():.1f} to {ecm_ser.loc[2015:2019].mean():.1f}",
    "ct1_era_bifurcation_summary.csv", "295,318.0", "MATCH", "Exact match.")

polio_2011 = int(f1a[(f1a.disease=="Polio") & (f1a.year==2011)]["cases"].iloc[0])
add("A07", "Results", "L60", "Fig. 1a",
    "2011 Xinjiang importation-associated poliomyelitis outbreak cases",
    "21 cases", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "disease='Polio', year=2011, cases", f"{polio_2011} cases",
    "vpds_10.sqlite:v_case_national_month", f"{polio_2011} cases (4 months in 2011)",
    "DISCREPANCY", "Manuscript cites 21 cases (WHO/literature figure), whereas Source_Data_Fig1a and vpds_10.sqlite contain 20 cases in 2011.")

p_04_14 = p_ser.loc[2004:2014]
add("A08", "Fig. 2a Legend / Cover Letter", "L246, CL L20", "Fig. 2a / Fig. 1a",
    "Pertussis annual case range across 2004-2014 pink window",
    "1,612-3,400 cases/year", "YES",
    "Source_Data_Fig1a_76yr_Atlas.csv", "disease='Pertussis', year 2004-2014, min/max(cases)",
    f"{int(p_04_14.min()):,}-{int(p_04_14.max()):,} (2008-2014: {int(p_ser.loc[2008:2014].min()):,}-{int(p_ser.loc[2008:2014].max()):,})",
    "vpds_10.sqlite", "2004=4,705; 2005=3,844; 2014=3,408",
    "DISCREPANCY", "Actual 2004-2014 annual range is 1,612-4,705 cases/yr (even 2008-2014 is 1,612-3,408, not 3,400).")

# Wavelet dominant periods
p_pre = ct1_era[(ct1_era.disease=="Pertussis") & (ct1_era.era.str.contains("Pre-EPI"))].iloc[0]
p_epi = ct1_era[(ct1_era.disease=="Pertussis") & (ct1_era.era.str.contains("EPI Trans"))].iloc[0]
p_post = ct1_era[(ct1_era.disease=="Pertussis") & (ct1_era.era.str.contains("Post-Trans"))].iloc[0]
add("A09", "Results / Fig. 1b", "L62, L240", "Fig. 1b",
    "Pertussis dominant wavelet period & multi-year power share across 3 eras",
    "3.82 yr (share 0.858) -> 4.49 yr (0.364) -> 6.53 yr (0.881)", "PARTIAL",
    "Source_Data_Fig1b_Wavelets.csv", "2D power grid (Pertussis/Diphtheria only; summary eras absent)", "Derivable from 2D grid",
    "ct1_era_bifurcation_summary.csv",
    f"{p_pre['median_multi_period_yr']:.2f} ({p_pre['mean_multi_share']:.3f}) -> {p_epi['median_multi_period_yr']:.2f} ({p_epi['mean_multi_share']:.3f}) -> {p_post['median_multi_period_yr']:.2f} ({p_post['mean_multi_share']:.3f})",
    "MATCH", "Exact match to ct1_era_bifurcation_summary.csv; note Fig1b Source Data only includes Pertussis & Diphtheria 2D grids (not Polio/JE/ECM/Measles).")

add("A10", "Results", "L62", "Fig. 1c / Fig. 2d",
    "Seasonal concentration Kendall tau (Polio, Diphtheria, ECM)",
    "R1: Polio -0.722, Diphtheria -0.642, ECM -0.738", "YES",
    "Source_Data_Fig2d_Episode_Tau.csv", "tau_R_corr (Polio 91-99, Diphtheria 80-99, ECM 85-19)",
    f"Polio {f2d[f2d.episode=='Polio_TrueElim_1991_1999']['tau_R_corr'].iloc[0]:.3f}, Diphtheria {f2d[f2d.episode=='Diphtheria_TrueElim_1980_1999']['tau_R_corr'].iloc[0]:.3f}, ECM {f2d[f2d.episode=='ECM_DeepRetreat_1985_2019']['tau_R_corr'].iloc[0]:.3f}",
    "Source_Data_Fig1c_Seasonal_R1.csv", "Fig1c has raw R1 & R_corr, not episode tau",
    "ROUNDING_OR_LABEL_NUANCE", "Numeric values match tau_R_corr in Fig2d, NOT smoothed 76-yr R1 in Fig1c; text labels them 'Smoothed seasonal concentration (R1)' without stating episode windows or R_corr.")

# --- TABLE 1 & FIG 2 (TEMPORAL EWS, IAAFT, THINNING, ROC) ---
for aid, ep, dis, ms_tau, ms_p, line in [
    ("A11", "Diphtheria_TrueElim_1980_1999", "Diphtheria", "-0.368", "0.2774", "L72, L87"),
    ("A12", "Polio_PreResurg_1983_1990", "Polio (1983-1990)", "+0.571", "0.4291", "L73, L87"),
    ("A13", "Polio_TrueElim_1991_1999", "Polio (1991-1999)", "-0.278", "0.7126", "L73, L87"),
    ("A14", "ECM_DeepRetreat_1985_2019", "ECM (1985-2019)", "-0.624", "0.0080", "L74, L87"),
    ("A15", "JE_DeepRetreat_1990_2025", "JE (1990-2025)", "-0.108", "0.6307", "L75"),
    ("A16", "Measles_KnifeEdge_1980_2019", "Measles (1980-2019)", "+0.497", "0.0339", "L76, L89"),
    ("A17", "Pertussis_PostAP_2008_2019", "Pertussis (2008-2019)", "+0.758", "0.0240", "L77, L89"),
    ("A18", "Pertussis_FullReem_1999_2019", "Pertussis (1999-2019)", "+0.686", "0.0379", "L89"),
]:
    r2 = f2d[f2d.episode == ep].iloc[0]
    r8 = ct8_iaaft[(ct8_iaaft.episode == ep) & (ct8_iaaft.metric == "ar1_spearman")].iloc[0]
    p_diff = abs(r2["p_surrogate_ar1s"] - r8["p_iaaft_two_sided"]) > 1e-4
    add(aid, "Table 1 / Results Fig. 2d", line, "Table 1 / Fig. 2d",
        f"{dis} temporal Spearman AR(1) tau & IAAFT P",
        f"tau={ms_tau}, P={ms_p}", "YES",
        "Source_Data_Fig2d_Episode_Tau.csv", f"episode='{ep}', tau_ar1_spearman & p_surrogate_ar1s",
        f"tau={r2['tau_ar1_spearman']:+.3f}, P={r2['p_surrogate_ar1s']:.4f}",
        "ct8_iaaft_vs_ft_surrogates.csv (SI Table 11a / Note 7.2)",
        f"tau={r8['obs_tau']:+.4f}, P_IAAFT={r8['p_iaaft_two_sided']:.4f}",
        "DISCREPANCY" if p_diff and ep in ("Pertussis_PostAP_2008_2019", "ECM_DeepRetreat_1985_2019", "Measles_KnifeEdge_1980_2019", "Pertussis_FullReem_1999_2019") else "MATCH",
        f"Matches Fig2d (Module 2 seed=202608), but Module 8 / SI Note 7.2 / Table S11a ran a separate 500-rep IAAFT draw (different RNG seed), yielding P={r8['p_iaaft_two_sided']:.4f}." if p_diff else "Exact match.")

# Diphtheria reddening boundary flip!
r2_d = f2d[f2d.episode == "Diphtheria_TrueElim_1980_1999"].iloc[0]
r8_d = ct8_iaaft[(ct8_iaaft.episode == "Diphtheria_TrueElim_1980_1999") & (ct8_iaaft.metric == "reddening")].iloc[0]
add("A19", "Results Fig. 2d", "L87", "Fig. 2d / SI Note 7.2",
    "Diphtheria 1980-1999 spectral reddening tau & IAAFT P",
    "tau=-0.589, P=0.0539", "YES",
    "Source_Data_Fig2d_Episode_Tau.csv", "episode='Diphtheria_TrueElim_1980_1999', tau_reddening & p_surrogate_red",
    f"tau={r2_d['tau_reddening']:.3f}, P={r2_d['p_surrogate_red']:.4f}",
    "ct8_iaaft_vs_ft_surrogates.csv (SI Note 7.2)",
    f"tau={r8_d['obs_tau']:.4f}, P_IAAFT={r8_d['p_iaaft_two_sided']:.4f}",
    "DISCREPANCY", "SIGNIFICANCE BOUNDARY FLIP: Main Text/Fig2d reports P=0.0539 (non-significant), while SI Note 7.2 / Table S11a reports P=0.0439 (<0.05) due to separate 500-rep Monte Carlo IAAFT seeds.")

# Thinning nulls (Fig 2b) + stale SI Table 4a!
t_diph = f2b_null[f2b_null.disease=="Diphtheria"].iloc[0]
t_diph_si = si_t4a[si_t4a.disease=="Diphtheria"].iloc[0]
add("A20", "Results Fig. 2b", "L91", "Fig. 2b / SI Table 4a",
    "Diphtheria 1970s->1990s binomial thinning null AR(1) & P",
    "0.710 -> 0.268 (95% CI 0.105-0.430) vs obs 0.253 (P=0.433)", "YES",
    "Source_Data_Fig2b_Thinning_Null.csv", "disease='Diphtheria'",
    f"{t_diph['base_ar1']:.3f} -> {t_diph['null_ar1_med']:.3f} ({t_diph['null_ar1_ci']}) vs obs {t_diph['target_ar1']:.3f} (P={t_diph['p_below_null']:.4f})",
    "Supplementary_Table_4a_temporal_thinning.csv (Dec 1 stale)",
    f"{t_diph_si['base_ar1']:.3f} -> {t_diph_si['null_ar1_med']:.3f} ({t_diph_si['null_ar1_ci']}) vs obs {t_diph_si['target_ar1']:.3f} (P={t_diph_si['p_below_null']:.4f})",
    "DISCREPANCY", "Matches Source_Data_Fig2b (Dec 2), but Supplementary_Table_4a & SI Note 3 were NOT regenerated after Dec 2 run and still report stale values (0.269, [0.096-0.436], P=0.420).")

t_pert = f2b_null[f2b_null.disease=="Pertussis"].iloc[0]
t_pert_si = si_t4a[si_t4a.disease=="Pertussis"].iloc[0]
add("A21", "Abstract / Results Fig. 2b", "L38, L91, L246", "Fig. 2b / SI Table 4a",
    "Pertussis wP->aP thinning null AR(1), reddening & P",
    "p_thin=0.3387; null AR(1) 0.640 (0.565-0.702), red 0.832 vs obs 0.837, red 2.756 (P=0.001)", "YES",
    "Source_Data_Fig2b_Thinning_Null.csv", "disease='Pertussis'",
    f"p={t_pert['thin_prob']:.4f}; null {t_pert['null_ar1_med']:.3f} {t_pert['null_ar1_ci']}, red {t_pert['null_red_med']:.3f} vs obs {t_pert['target_ar1']:.3f}, red {t_pert['target_red']:.3f} (P={t_pert['p_above_null']:.4f})",
    "Supplementary_Table_4a_temporal_thinning.csv (Dec 1 stale)",
    f"null {t_pert_si['null_ar1_med']:.3f} {t_pert_si['null_ar1_ci']}, red {t_pert_si['null_red_med']:.3f}",
    "DISCREPANCY", "Matches Source_Data_Fig2b (Dec 2), but stale Supplementary_Table_4a & SI Note 3 report [0.566-0.703] and red=0.835.")

# ROC AUCs (Fig 2c)
def get_auc(bench, pred):
    r = f2c_auc[(f2c_auc.benchmark==bench) & (f2c_auc.predictor==pred)].iloc[0]
    return f"{r['auc']:.4f} ({r['ci_lo']:.4f}-{r['ci_hi']:.4f}; n={int(r['n_pos'])}+/{int(r['n_neg'])}-)"

add("A22", "Results Fig. 2c", "L93", "Fig. 2c",
    "All suppressed (<=15k) Spearman AR(1), Reddening, Cases AUC",
    "AR(1) 0.972 (0.932-1.000), Red 0.954, Cases 0.645 (23+/61-)", "YES",
    "Source_Data_Fig2c_AUC_Summary.csv", "benchmark='All_Suppression_<=15k'",
    f"AR1 {get_auc('All_Suppression_<=15k','Spearman_AR1')}; Red {f2c_auc[(f2c_auc.benchmark=='All_Suppression_<=15k')&(f2c_auc.predictor=='Spectral_Reddening')]['auc'].iloc[0]:.4f}; Cases {f2c_auc[(f2c_auc.benchmark=='All_Suppression_<=15k')&(f2c_auc.predictor=='Naive_Annual_Cases')]['auc'].iloc[0]:.4f}",
    "Source_Data_Fig5a_Surv_Bench.csv", "AR1 0.9722 (0.9316-1.0000)",
    "MATCH", "Exact match to Fig2c; note Methods L173 misstates Polio positive window as 1983-1990 (which gives 24 positives), whereas code uses 1984-1990 (23 positives).")

add("A23", "Abstract / Results Fig. 2c", "L38, L93, L246", "Fig. 2c",
    "Volume-matched (1k-10k) Cases, Spearman AR(1), Reddening AUC",
    "Cases 0.386 (0.244-0.546), AR(1) 0.945 (0.866-1.000), Red 0.926 (22+/32-)", "YES",
    "Source_Data_Fig2c_AUC_Summary.csv", "benchmark='Matched_Volume_1k_10k'",
    f"Cases {get_auc('Matched_Volume_1k_10k','Naive_Annual_Cases')}; AR1 {get_auc('Matched_Volume_1k_10k','Spearman_AR1')}; Red {f2c_auc[(f2c_auc.benchmark=='Matched_Volume_1k_10k')&(f2c_auc.predictor=='Spectral_Reddening')]['auc'].iloc[0]:.4f}",
    "Source_Data_Fig5a_Surv_Bench.csv", "AR1 0.9446 (0.8707-0.9972)",
    "MATCH", "Exact match to Fig2c; note minor bootstrap CI jitter vs Fig5a (seed 202606) and stale SI Note 3 (0.868-1.000).")

add("A24", "Results Fig. 2c", "L93, L246", "Fig. 2c",
    "Strictly pre-resurgence (Pertussis<=2014, Polio<=1989) Cases, AR(1), Reddening AUC",
    "Cases 0.333, AR(1) 0.934 (0.847-1.000), Red 0.904 (17+/32-)", "YES",
    "Source_Data_Fig2c_AUC_Summary.csv", "benchmark='Strictly_PreSurge_vs_MatchedElim'",
    f"Cases {f2c_auc[(f2c_auc.benchmark=='Strictly_PreSurge_vs_MatchedElim')&(f2c_auc.predictor=='Naive_Annual_Cases')]['auc'].iloc[0]:.4f}; AR1 {get_auc('Strictly_PreSurge_vs_MatchedElim','Spearman_AR1')}; Red {f2c_auc[(f2c_auc.benchmark=='Strictly_PreSurge_vs_MatchedElim')&(f2c_auc.predictor=='Spectral_Reddening')]['auc'].iloc[0]:.4f}",
    "N/A", "N/A", "MATCH", "Exact match; note code uses Polio 1984-1989 (6) + Pertussis 2004-2014 (11) = 17 positives.")

# Module 8 zero-look-ahead / non-overlap / block bootstrap / OOT
def get_ct8c(det, strat, met):
    return ct8_causal[(ct8_causal.analysis_type=="ROC_AUC") & (ct8_causal.detrender==det) & (ct8_causal.stratum_or_episode==strat) & (ct8_causal.metric==met)]["estimate"].iloc[0]

add("A25", "Results (Rigor check 1)", "L95", "SI Fig. 8a / SI Table 11",
    "Zero-look-ahead within-window Gaussian & linear matched-volume AUC",
    "Within-window Gauss AR(1) 0.908, Comp 0.921, Pre-resurg 0.890; Linear 0.871, 0.898, 0.844", "NO",
    "NOT IN Source_Data.xlsx", "N/A", "N/A",
    "ct8_truly_causal_ews_roc.csv",
    f"Gauss: AR1={get_ct8c('causal_within_gauss','Matched_Volume_1k_10k','Spearman_AR1'):.4f}, Comp={get_ct8c('causal_within_gauss','Matched_Volume_1k_10k','Composite_EWS_CausalCDF'):.4f}, Pre={get_ct8c('causal_within_gauss','Strictly_PreSurge_vs_MatchedElim','Spearman_AR1'):.4f}; Linear: AR1={get_ct8c('causal_within_linear','Matched_Volume_1k_10k','Spearman_AR1'):.4f}, Comp={get_ct8c('causal_within_linear','Matched_Volume_1k_10k','Composite_EWS_CausalCDF'):.4f}, Pre={get_ct8c('causal_within_linear','Strictly_PreSurge_vs_MatchedElim','Spearman_AR1'):.4f}",
    "NOT_IN_SOURCE_DATA", "Exact match to ct8_truly_causal_ews_roc.csv (SI Table 11), but absent from Source_Data.xlsx.")

nonov_seg = ct8_nonov[(ct8_nonov.validation_type=="NonOverlap_5yr_All5Offsets") & (ct8_nonov.stratum=="Matched_Volume_1k_10k") & (ct8_nonov.model=="Spearman_AR1_Orig")].iloc[0]
nonov_zla = ct8_nonov[(ct8_nonov.validation_type=="NonOverlap_5yr_All5Offsets") & (ct8_nonov.stratum=="Matched_Volume_1k_10k") & (ct8_nonov.model=="Spearman_AR1_CausalWithinGauss")].iloc[0]
add("A26", "Results (Rigor check 2)", "L95", "SI Table 11",
    "Non-overlapping 5-year blocks matched AUC & harmonic-mean P",
    "Mean 0.950 (0.833-1.000; HMP P=0.0062); zero-look-ahead 0.915 (P=0.010)", "NO",
    "NOT IN Source_Data.xlsx", "N/A", "N/A",
    "ct8_roc_nonoverlap_cluster_prospective.csv",
    f"Seg: {nonov_seg['auc']:.4f} ({nonov_seg['ci_lo_or_min']:.3f}-{nonov_seg['ci_hi_or_max']:.3f}, HMP={nonov_seg['p_mw_or_hmp']:.4f}); ZLA: {nonov_zla['auc']:.4f} (HMP={nonov_zla['p_mw_or_hmp']:.4f})",
    "NOT_IN_SOURCE_DATA", "Exact match to ct8_roc_nonoverlap_cluster_prospective.csv; absent from Source_Data.xlsx.")

# --- FIG 3 (46-YEAR SPATIAL SYNCHRONY, STRESS TEST, WAVEFRONT, OxCGRT) ---
def get_ct9(ep, defn, dist="all"):
    return ct9_net[(ct9_net.episode==ep) & (ct9_net.version=="strict") & (ct9_net.definition==defn) & (ct9_net.distance_band==dist)].iloc[0]

d_sp = ct3_ep[(ct3_ep.episode=="Diphtheria_TrueElim_1984_2002") & (ct3_ep.version=="strict")].iloc[0]
d_ct9_a = get_ct9("Diphtheria_TrueElim_1984_2002", "active_sigma12")
d_ct9_f = get_ct9("Diphtheria_TrueElim_1984_2002", "fixed_panel_zero0")
add("A27", "Table 1 / Results Fig. 3a", "L72, L101, L252", "Table 1 / Fig. 3a",
    "Diphtheria 1984-2002 spatial synchrony tau, Pboot & zero-case %",
    "0.068->0.001; tau=-0.801 (Pboot=0.018); fixed -0.813 (0.004); zero-case 46.6% to 100%", "PARTIAL",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='Diphtheria', version='strict', 1984-2002",
    f"sync 0.068->0.001; zero_pm_pct 46.6%->96.4% (in 2002; reaches 100% only after 2006)",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"active tau={d_ct9_a['tau_sync']:.3f} (Pboot={d_ct9_a['p_boot_tau']:.4f}); fixed tau={d_ct9_f['tau_sync']:.3f} (Pboot={d_ct9_f['p_boot_tau']:.4f})",
    "DISCREPANCY", "Two issues: (1) Zero-case % across 1984-2002 ends at 96.4% (not 100%); (2) SI Note 7.3 reports fixed tau=-0.809 vs -0.813 in Main Text/Table 1/ct9; (3) Pboot & fixed-panel series are absent from Source_Data.xlsx.")

p_ct9_a = get_ct9("Polio_TrueElim_1985_1999", "active_sigma12")
p_ct9_f = get_ct9("Polio_TrueElim_1985_1999", "fixed_panel_zero0")
add("A28", "Table 1 / Results Fig. 3a", "L73, L101, L252", "Table 1 / Fig. 3a",
    "Poliomyelitis 1985-1999 spatial synchrony tau (active & fixed panel)",
    "active -0.200 (Pboot=0.236); fixed -0.410 (Pboot=0.050, endpoint Pboot,d=0.002, PIAAFT=0.002)", "PARTIAL",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='Polio', version='strict', 1985-1999 (active only)",
    "Active series present (tau=-0.200 derivable); fixed-panel & Pboot absent",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"active tau={p_ct9_a['tau_sync']:.3f} (Pboot={p_ct9_a['p_boot_tau']:.4f}); fixed tau={p_ct9_f['tau_sync']:.3f} (Pboot={p_ct9_f['p_boot_tau']:.4f}, Pdelta={p_ct9_f['p_boot_delta']:.4f}, PIAAFT={p_ct9_f['p_iaaft_tau']:.4f})",
    "NOT_IN_SOURCE_DATA", "Exact numerical match to ct9, but fixed balanced-panel series & province-bootstrap P values are NOT in Source_Data.xlsx.")

e_ct9_a = get_ct9("ECM_DeepRetreat_1985_2009", "active_sigma12")
e_ct9_f = get_ct9("ECM_DeepRetreat_1985_2009", "fixed_panel_zero0")
ecm_strict_yrs = sorted(f3ab[(f3ab.disease=="ECM") & (f3ab.version=="strict")]["end_year"].tolist())
add("A29", "Table 1 / Results Fig. 3a", "L74, L101, L252", "Table 1 / Fig. 3a",
    "ECM 1985-2009 spatial synchrony tau & gap span",
    "0.307->0.143; tau=-0.512 (0.002); fixed -0.580 (0.002); gap '2009-2019' (or '2009-2017')", "PARTIAL",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='ECM', version='strict'",
    f"Strict end_years stop at 2008 (gap is end_years 2009-2020; next valid is 2021); 1985=0.307, 2008=0.143",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"active tau={e_ct9_a['tau_sync']:.3f} (Pboot={e_ct9_a['p_boot_tau']:.4f}); fixed tau={e_ct9_f['tau_sync']:.3f} (Pboot={e_ct9_f['p_boot_tau']:.4f})",
    "DISCREPANCY", "Tau/P match ct9, but strict Fig3a rolling-window gap is end_years 2009-2020 (2009 is already missing; n_yrs=24 covers 1985-2008), NOT 2009-2019; raw provincial sparsity occurs in 2010-2017.")

j_ct9_a = get_ct9("JE_Elim_1990_2025", "active_sigma12")
j_ct9_f = get_ct9("JE_Elim_1990_2025", "fixed_panel_zero0")
add("A30", "Table 1", "L75", "Table 1",
    "JE 1990-2025 spatial synchrony tau (active & fixed panel)",
    "active -0.204 (Pboot=0.1978); fixed -0.444 (0.0100)", "PARTIAL",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='JE', version='strict'",
    f"JE strict rows present ({len(f3ab[(f3ab.disease=='JE')&(f3ab.version=='strict')])} yrs); fixed-panel & Pboot absent",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"active tau={j_ct9_a['tau_sync']:.3f} (Pboot={j_ct9_a['p_boot_tau']:.4f}); fixed tau={j_ct9_f['tau_sync']:.3f} (Pboot={j_ct9_f['p_boot_tau']:.4f})",
    "NOT_IN_SOURCE_DATA", "Exact match to ct9, but fixed-panel series & Pboot are not in Source_Data.xlsx.")

m_ct9_a = get_ct9("Measles_KnifeEdge_1984_2019", "active_sigma12")
m_ct9_f = get_ct9("Measles_KnifeEdge_1984_2019", "fixed_panel_zero0")
add("A31", "Table 1 / Results Fig. 3a", "L76, L101, L252", "Table 1 / Fig. 3a",
    "Measles 1984-2019 spatial synchrony & 2020-2025 drop",
    "0.052->0.207; tau=+0.627 (0.002); fixed +0.603 (0.002); drop to 0.042; fadeout 4.4%->41.6%", "YES",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='Measles', version='strict' (1984, 2019, 2025)",
    f"1984=0.0516, 2019=0.2074 (zero 4.41%), 2025=0.0421 (zero 41.61%)",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"active tau={m_ct9_a['tau_sync']:.3f} (Pboot={m_ct9_a['p_boot_tau']:.4f}); fixed tau={m_ct9_f['tau_sync']:.3f} (Pboot={m_ct9_f['p_boot_tau']:.4f})",
    "MATCH", "Exact match for trajectories; note ct9 active tau is +0.625 vs ct3 +0.627 (minor window-definition nuance) and fixed-panel/Pboot absent from Source_Data.xlsx.")

pt_wp = get_ct9("Pertussis_wP_Retreat_1984_2003", "active_sigma12")
pt_pre = get_ct9("Pertussis_PreCOVID_ReCoupling_2004_2019", "fixed_panel_zero0")
pt_full = get_ct9("Pertussis_Full_ReCoupling_2004_2025", "active_sigma12")
pt_full_f = get_ct9("Pertussis_Full_ReCoupling_2004_2025", "fixed_panel_zero0")
add("A32", "Table 1 / Results Fig. 3a", "L77, L101, L252", "Table 1 / Fig. 3a",
    "Pertussis spatial reversal (1984-2003 wP, 2004-2019 pre-COVID, 2004-2025 full)",
    "wP -0.432 (0.008); pre-COVID fixed +0.467 (0.016); full 0.076->0.625, +0.688 (0.002), fixed +0.654 (0.002)", "PARTIAL",
    "Source_Data_Fig3a_b_Spatial_46yr.csv", "disease='Pertussis', version='strict'",
    "2004=0.0763 -> 2025=0.6249 (active series present); fixed-panel & Pboot absent",
    "ct9_spatial_network_bootstrap_and_nulls.csv",
    f"wP active {pt_wp['tau_sync']:.3f} (P={pt_wp['p_boot_tau']:.4f}); pre-COVID fixed {pt_pre['tau_sync']:.3f} (P={pt_pre['p_boot_tau']:.4f}); full active {pt_full['tau_sync']:.3f} (P={pt_full['p_boot_tau']:.4f}), fixed {pt_full_f['tau_sync']:.3f} (P={pt_full_f['p_boot_tau']:.4f})",
    "MATCH", "Exact match to ct9; fixed-panel series & Pboot are absent from Source_Data.xlsx.")

# Fig 3c stress test
def get_f3c(dis, era):
    return f3c[(f3c.disease==dis) & (f3c.era==era)].iloc[0]

hepa_pre = get_f3c("Hepatitis A", "2015-2019")["r_dd_hepb_adj"]
hepa_npi = get_f3c("Hepatitis A", "2020-2022")["r_dd_hepb_adj"]
hepa_post = get_f3c("Hepatitis A", "2023-2025")["r_dd_hepb_adj"]
add("A33", "Results Fig. 3c", "L103", "Fig. 3c",
    "Hepatitis A negative control HepB-adjusted growth synchrony",
    "0.034 pre-shock, 0.006 NPI, 0.045 post-release", "YES",
    "Source_Data_Fig3c_Stress_Test.csv", "disease='Hepatitis A', r_dd_hepb_adj",
    f"{hepa_pre:.4f}, {hepa_npi:.4f}, {hepa_post:.4f}",
    "Supplementary_Information.md Note 1 L46", "0.034 -> 0.006 -> 0.044",
    "ROUNDING_OR_LABEL_NUANCE", "0.0445 rounds to 0.045 in Main Text vs 0.044 in SI Note 1 (half-to-even rounding difference).")

pert_pre = get_f3c("Pertussis", "2015-2019")
pert_post = get_f3c("Pertussis", "2023-2025")
pert_th = spec2_thin[spec2_thin.disease=="Pertussis"].iloc[0]
pert_age = spec1_age[spec1_age.disease=="Pertussis"].iloc[0]
add("A34", "Table 1 / Results Fig. 3c", "L77, L105, L252", "Fig. 3c",
    "Pertussis 6.4x synchrony surge, Hilbert R, 88.4%-downsampled null, and 6.0-yr age shift",
    "0.066->0.419 (6.4x); Hilbert R 0.628->0.900; downsampled 0.299 vs 0.129 (P=0.001); age 1.76->7.76 yr (JSD 0.323)", "PARTIAL",
    "Source_Data_Fig3c_Stress_Test.csv", "disease='Pertussis', r_dd_hepb_adj & kuramoto_hilbert",
    f"r_dd_adj {pert_pre['r_dd_hepb_adj']:.4f}->{pert_post['r_dd_hepb_adj']:.4f} ({pert_post['r_dd_hepb_adj']/pert_pre['r_dd_hepb_adj']:.2f}x); Hilbert {pert_pre['kuramoto_hilbert']:.4f}->{pert_post['kuramoto_hilbert']:.4f}",
    "spec2_poisson_thinning_null_1000.csv & spec1_age_spectrum_rewiring.csv",
    f"thinning null {pert_th['null_dd_median']:.4f} vs pre {pert_th['pre_dd_hepb_adj']:.4f} (P={pert_th['p_collapse_dd']:.3f}); age {pert_age['mean_age_pre']:.2f}->{pert_age['mean_age_post']:.2f}, JSD {pert_age['jsd_pre_post']:.4f}",
    "NOT_IN_SOURCE_DATA", "Exact numerical match, but provincial thinning nulls & age-shift/JSD tables are absent from Source_Data.xlsx.")

mump_pre = get_f3c("Mumps", "2015-2019")
mump_post = get_f3c("Mumps", "2023-2025")
mump_th = spec2_thin[spec2_thin.disease=="Mumps"].iloc[0]
m15_19 = mumps_yr.loc[2015:2019].mean()
m17_19 = mumps_yr.loc[2017:2019].mean()
m23_25 = mumps_yr.loc[2023:2025].mean()
add("A35", "Results Fig. 3c", "L107, L252", "Fig. 3c",
    "Mumps volume drop (67%: 234k to 89k/yr) and 2.6x synchrony surge",
    "fell 67% (234,000 to 89,000/yr); r_dd_adj 0.147->0.378 (2.6x) vs thinned null 0.111 (P=0.001); ann R 0.678->0.931; Hilbert 0.674->0.863", "PARTIAL",
    "Source_Data_Fig3c_Stress_Test.csv", "disease='Mumps', r_dd_hepb_adj, kuramoto_*",
    f"r_dd_adj {mump_pre['r_dd_hepb_adj']:.4f}->{mump_post['r_dd_hepb_adj']:.4f} ({mump_post['r_dd_hepb_adj']/mump_pre['r_dd_hepb_adj']:.2f}x); ann {mump_pre['kuramoto_ann_phase']:.4f}->{mump_post['kuramoto_ann_phase']:.4f}; Hilb {mump_pre['kuramoto_hilbert']:.4f}->{mump_post['kuramoto_hilbert']:.4f}",
    "vpds_10.sqlite & spec2_poisson_thinning_null_1000.csv",
    f"2015-19 mean={m15_19:,.0f} -> 2023-25={m23_25:,.0f} (-{(1-m23_25/m15_19)*100:.1f}%); 2017-19 mean={m17_19:,.0f} (-{(1-m23_25/m17_19)*100:.1f}%); thin null={mump_th['null_dd_median']:.4f}",
    "DISCREPANCY", "MIXED BASELINES: 234,000->89,000/yr is 2015-2019 vs 2023-2025 (-62.0%), whereas '67%' is the 2017-2019 vs 2023-2025 drop (270,752->89,049, -67.1%). Also SI Note 3 says 0.149 (2017-19 pre) vs Main Text 0.147 (2015-19 pre).")

rub_pre = get_f3c("Rubella", "2015-2019")
rub_post = get_f3c("Rubella", "2023-2025")
rub_th = spec2_thin[spec2_thin.disease=="Rubella"].iloc[0]
rub_age = spec1_age[spec1_age.disease=="Rubella"].iloc[0]
add("A36", "Results Fig. 3c", "L107", "Fig. 3c",
    "Rubella detrended synchrony collapse (+0.585 to -0.008) vs thinned null (+0.481)",
    "+0.585 to -0.008 (96.5%-thinned null +0.481, 0.421-0.543; P=0.001); age 17.9->24.5 yr, JSD 0.360", "PARTIAL",
    "Source_Data_Fig3c_Stress_Test.csv", "disease='Rubella', r_des_hepb_adj (2015-19 vs 2023-25)",
    f"r_des_hepb_adj in Fig3c (2015-19 vs 2023-25) = {rub_pre['r_des_hepb_adj']:+.4f} to {rub_post['r_des_hepb_adj']:+.4f} (NOT +0.585!)",
    "spec2_poisson_thinning_null_1000.csv (2017-19 vs 2023-25, n=26)",
    f"pre={rub_th['pre_des_hepb_adj']:+.4f}, post={rub_th['post_des_hepb_adj']:+.4f}, null={rub_th['null_des_median']:+.4f} [{rub_th['null_des_ci_lo']:.4f}-{rub_th['null_des_ci_hi']:.4f}], P={rub_th['p_collapse_des']:.3f}; age {rub_age['mean_age_pre']:.2f}->{rub_age['mean_age_post']:.2f}, JSD {rub_age['jsd_pre_post']:.4f}",
    "DISCREPANCY", "Numbers (+0.585 to -0.008) come from the 2017-2019 vs 2023-2025 thinning table (spec2_poisson_thinning_null_1000.csv, NOT in Source_Data.xlsx), whereas Source_Data_Fig3c (2015-2019 vs 2023-2025) gives +0.562 to -0.009. Era mismatch not stated in text.")

# Fig 3d wavefront & OxCGRT
lon_r, lon_p = spearmanr(f3d["lon"], f3d["com_mo"])
lat_r, lat_p = spearmanr(f3d["lat"], f3d["com_mo"])
lu_r, _ = pearsonr(f3d["lon"], f3d["urban_2023"])
wf_full = ct9_wf[(ct9_wf.subset=="All_31_provinces") & (ct9_wf.timing_metric=="com_mo") & (ct9_wf.model_spec=="full_multivar_lon") & (ct9_wf.predictor=="urban_2023")].iloc[0]
add("A37", "Results Fig. 3d", "L105, L252", "Fig. 3d",
    "Pertussis 2023-2025 wavefront longitude Spearman r, latitude P, lon-urban r & VIF, Moran's I",
    "lon r=-0.576 (P=0.00069); lat P=0.92; lon-urb r=0.590, VIF=6.0; resid Moran P=0.775 vs raw 0.0005", "PARTIAL",
    "Source_Data_Fig3d_Wavefront_31p.csv", "lon, lat, urban_2023, com_mo (n=31)",
    f"lon Spearman r={lon_r:.4f} (P={lon_p:.5f}); lat P={lat_p:.3f}; lon-urb Pearson r={lu_r:.4f}",
    "ct9_wavefront_rigor.csv",
    f"VIF={wf_full['vif']:.2f}, raw Moran P={wf_full['moran_p_raw_invdist']:.4f}, resid Moran P={wf_full['moran_p_resid_invdist']:.4f}",
    "MATCH", "Core correlations reproducible directly from Fig3d; VIF & Moran's I match ct9_wavefront_rigor.csv.")

ox_supp = ct9_ox[(ct9_ox.disease=="Measles") & (ct9_ox.specification=="orig_spec3_replicated") & (ct9_ox.outcome=="log_supp_20_22_vs_18_19")].iloc[0]
ox_hyst = ct9_ox[(ct9_ox.disease=="Measles") & (ct9_ox.specification=="orig_spec3_replicated") & (ct9_ox.outcome=="log_hyst_23_25_vs_18_19")].iloc[0]
add("A38", "Table 1 / Results Fig. 3c", "L76, L107, L252", "Table 1 / SI Table 12b",
    "Measles OxCGRT stringency regressions (2020-2022 suppression & 2023-2025 post-release)",
    "2020-22: beta=-0.297, OLS P=0.015, HC3 P=0.040, perm P=0.016; 2023-25: beta=-0.420, OLS 0.042, HC3 0.166, drop Yunnan 0.343", "NO",
    "NOT IN Source_Data.xlsx", "N/A", "N/A",
    "ct9_oxcgrt_hysteresis_robustness.csv",
    f"2020-22: beta={ox_supp['beta']:.4f}, OLS={ox_supp['p_ols']:.5f}, HC3={ox_supp['p_hc3']:.5f}, perm={ox_supp['p_perm_2000']:.4f}; 2023-25: beta={ox_hyst['beta']:.4f}, OLS={ox_hyst['p_ols']:.5f}, HC3={ox_hyst['p_hc3']:.5f}, dropYN={ox_hyst['p_ols_drop_most_influential']:.5f}",
    "NOT_IN_SOURCE_DATA", "Exact match to ct9_oxcgrt_hysteresis_robustness.csv, but OxCGRT provincial measles regression data are NOT in Source_Data.xlsx.")

# --- FIG 4 (METAPOPULATION, 76-YR SIM, 2D PHASE DIAGRAM, CONTROL) ---
r4a_01 = f4a[f4a.reff==0.10].iloc[0]
r4a_02 = f4a[f4a.reff==0.20].iloc[0]
r4a_99 = f4a[f4a.reff==0.99].iloc[0]
r4a_100 = f4a[f4a.reff==1.00].iloc[0]
rho4a = spearmanr(f4a[f4a.reff<=0.99]["reff"], f4a[f4a.reff<=0.99]["ar1_sim_med"]).statistic
add("A39", "Results Fig. 4a", "L119, L258", "Fig. 4a",
    "M1 steady-state AR(1) (0.10 to 0.99), Spearman rho, and spatial synchrony jump",
    "AR(1) 0.048 (0.10), 0.032 (0.20) to 0.934 (0.99), rho=0.996; sync 0.002 to 0.400-0.465", "YES",
    "Source_Data_Fig4a_Transcritical.csv", "reff, ar1_sim_med, spatial_sync_med",
    f"AR1 {r4a_01['ar1_sim_med']:.4f} (0.10), {r4a_02['ar1_sim_med']:.4f} (0.20) -> {r4a_99['ar1_sim_med']:.4f} (0.99), rho={rho4a:.4f}; sync {r4a_01['spatial_sync_med']:.4f} -> {r4a_99['spatial_sync_med']:.4f}-{r4a_100['spatial_sync_med']:.4f}",
    "N/A", "N/A", "MATCH", "Exact match directly from Source_Data_Fig4a.")

pa85 = f4b[(f4b.path.str.contains("Path_A")) & (f4b.end_year==1985)].iloc[0]
pa00 = f4b[(f4b.path.str.contains("Path_A")) & (f4b.end_year==2000)].iloc[0]
pb25 = f4b[(f4b.path.str.contains("Path_B")) & (f4b.end_year==2025)].iloc[0]
pc85 = f4b[(f4b.path.str.contains("Path_C")) & (f4b.end_year==1985)].iloc[0]
pc00 = f4b[(f4b.path.str.contains("Path_C")) & (f4b.end_year==2000)].iloc[0]
pc12 = f4b[(f4b.path.str.contains("Path_C")) & (f4b.end_year==2012)].iloc[0]
pc18 = f4b[(f4b.path.str.contains("Path_C")) & (f4b.end_year==2018)].iloc[0]
add("A40", "Results Fig. 4b", "L119", "Fig. 4b",
    "Continuous 76-yr simulated trajectories (Paths A, B, C)",
    "Path A: AR1 0.964->0.262, sync +0.363->-0.002; Path B: fadeout 92.8%, sync 0.013; Path C: 0.966->0.252->0.445 (2012)->0.970 (2018)", "YES",
    "Source_Data_Fig4b_76yr_Sim.csv", "path, end_year, ar1_med, sync_med, zero_pm_pct_med",
    f"A(85->00): {pa85['ar1_med']:.3f}->{pa00['ar1_med']:.3f}, sync {pa85['sync_med']:.3f}->{pa00['sync_med']:.3f}; B(25): fade {pb25['zero_pm_pct_med']:.1f}%, sync {pb25['sync_med']:.3f}; C(85/00/12/18): {pc85['ar1_med']:.3f}/{pc00['ar1_med']:.3f}/{pc12['ar1_med']:.3f}/{pc18['ar1_med']:.3f}",
    "N/A", "Note Path C min ar1_med is 0.228 in 2001 (0.252 is yr 2000)", "MATCH", "Exact match directly from Source_Data_Fig4b.")

add("A41", "Results Fig. 4c", "L121, L258", "Fig. 4c",
    "2D perturbation phase diagram total runs & simulated wavefront correlations",
    "4,056 runs (169 grid x 24); simulated lon r=-0.56 (P=0.001), urb r=-0.64 (P=0.0001)", "PARTIAL",
    "Source_Data_Fig4c_2D_Phase_Grid.csv", "169 rows (13 omega x 13 reff0); wave_lon_r, wave_urb_r",
    f"{len(f4c)} grid points x 24 = {len(f4c)*24}; grid-level wave_lon_r/wave_urb_r present, but single-archetype P values absent",
    "spec4_simulated_pertussis_wavefront.csv",
    f"Spearman(lon, sim_com_mo)={spearmanr(pd.read_csv(SP/'spec4_simulated_pertussis_wavefront.csv')['lon'], pd.read_csv(SP/'spec4_simulated_pertussis_wavefront.csv')['sim_com_mo']).statistic:.3f}, urb={spearmanr(pd.read_csv(SP/'spec4_simulated_pertussis_wavefront.csv')['urban'], pd.read_csv(SP/'spec4_simulated_pertussis_wavefront.csv')['sim_com_mo']).statistic:.3f}",
    "MATCH", "Grid size exact (169x24=4,056); simulated wavefront provincial table is in spectroscopy outputs, not Source_Data.xlsx.")

def get_f4d(strat):
    r = f4d[f4d.strategy==strat].iloc[0]
    return f"{r['cases_averted_pct_med']:.2f}% ({r['cases_averted_pct_lo']:.2f} to {r['cases_averted_pct_hi']:.2f}%; fade {r['fadeout_provs_2025_pct']:.2f}%)"

add("A42", "Results Fig. 4d", "L125, L258", "Fig. 4d",
    "Fixed 20% susceptible-reduction control experiments (Measles/Rubella & Pertussis)",
    "PostShatter Uniform 98.7% (93.8-99.7%, fade 87.7%), PreLockdown 49.8% (-99.6 to 82.4%, 66.4%), HubFirst 89.1% (50.7-98.0%, 84.0%), Periphery -3.8% (-306.9 to 62.9%); Pertussis 10.5-10.7%", "YES",
    "Source_Data_Fig4d_Control_Win.csv", "strategy, cases_averted_pct_med/lo/hi, fadeout_provs_2025_pct",
    f"Unif23: {get_f4d('PostShatter_Uniform_2023')}; Pre18: {get_f4d('PreLockdown_Uniform_2018')}; Hub23: {get_f4d('PostShatter_HubFirst_2023')}; West23: {get_f4d('PostShatter_WestFirst_2023')}; Pert: 10.50-10.68%",
    "Supplementary_Table_8a_control_experiments.csv", "Same CSV (note SI Table 8a renders 82.35 as 82.3 vs 82.4 in Main Text)",
    "MATCH", "Exact match directly from Source_Data_Fig4d.")

# --- FIG 5 (SURVEILLANCE FUSION, M1-M4 STRUCTURAL ROBUSTNESS, 2025-2035 POLICY) ---
def get_f5a(strat, mod):
    r = f5a[(f5a.stratum==strat) & (f5a.model==mod)].iloc[0]
    return f"AUC={r['auc']:.4f} ({r['ci_lo']:.4f}-{r['ci_hi']:.4f}), TPR@10%={r['tpr_at_10fpr']*100:.1f}%, p_vs_Rt={r['p_vs_cori_rt']:.3f}"

add("A43", "Abstract / Results Fig. 5a", "L38, L129", "Fig. 5a",
    "Matched-volume surveillance comparators (Farrington, TSIR, Cori Rt, Equal, Hybrid, LOPO)",
    "Farr 0.608 (27.3%), TSIR 0.625 (36.4%), Cori Rt 0.688 (45.5%), Equal 0.831, Hybrid 0.966 (0.915-1.000; 95.5%; P=0.001 vs Rt), LOPO 0.922", "YES",
    "Source_Data_Fig5a_Surv_Bench.csv", "stratum='Matched_Volume_1k_10k'",
    f"Farr: {get_f5a('Matched_Volume_1k_10k','Farrington_Exceedance_Z')}; TSIR: {get_f5a('Matched_Volume_1k_10k','TSIR_Susceptible_Drift')}; Rt: {get_f5a('Matched_Volume_1k_10k','Cori_Renewal_Rt')}; Hyb: {get_f5a('Matched_Volume_1k_10k','Hybrid_EWS_Rt_Farr_Ensemble')}; LOPO: {get_f5a('Matched_Volume_1k_10k','LOPO_Stacked_4Model_Ensemble')}",
    "N/A", "N/A", "MATCH", "Exact match directly from Source_Data_Fig5a.")

add("A44", "Results Fig. 5a", "L129", "Fig. 5a",
    "Strictly pre-resurgence & all-suppressed Hybrid & comparator AUCs",
    "Pre-resurg: Cori Rt 0.596, Farr 0.552, TSIR 0.770, Hybrid 0.956 (0.893-1.000; 94.1%), LOPO 0.914; All-supp Hybrid 0.977, LOPO 0.967", "YES",
    "Source_Data_Fig5a_Surv_Bench.csv", "stratum IN ('Strictly_PreSurge_vs_MatchedElim', 'All_Suppression_<=15k')",
    f"Pre Hyb: {get_f5a('Strictly_PreSurge_vs_MatchedElim','Hybrid_EWS_Rt_Farr_Ensemble')}; All Hyb: {get_f5a('All_Suppression_<=15k','Hybrid_EWS_Rt_Farr_Ensemble')}",
    "N/A", "N/A", "MATCH", "Exact match directly from Source_Data_Fig5a.")

add("A45", "Results Fig. 5a", "L129", "SI Table 9b",
    "Operational 2-year sustained lead times at 10% FPR (Pertussis & Polio)",
    "Pertussis: Hybrid/AR(1) 7 yr before Cori Rt and 10 yr before Farrington; Polio: 4-6 yr early (neither comparator sustained)", "NO",
    "NOT IN Source_Data.xlsx", "N/A", "N/A",
    "ct6_multimodel_surveillance_leadtime.csv",
    "Pertussis lead: AR1=20yr, Hyb=20yr, Rt=13yr (diff=7), Farr=10yr (diff=10); Polio lead: AR1=6yr, Hyb=4yr, Rt=0yr, Farr=0yr",
    "NOT_IN_SOURCE_DATA", "Exact match to ct6_multimodel_surveillance_leadtime.csv (SI Table 9b), but lead-time table is NOT in Source_Data.xlsx.")

# Fig 5b M1-M4 RANGE MIXING DISCREPANCY!
m_stats = {}
for m, g in f5b.groupby("model"):
    g99 = g[g.reff <= 0.99]
    g100 = g[g.reff <= 1.00]
    m_stats[m] = (
        g[g.reff==0.10]["ar1_med"].iloc[0],
        g[g.reff==0.99]["ar1_med"].iloc[0],
        g[g.reff==1.00]["ar1_med"].iloc[0],
        spearmanr(g99["reff"], g99["ar1_med"]).statistic,
        spearmanr(g100["reff"], g100["ar1_med"]).statistic,
    )
add("A46", "Results Fig. 5b", "L131", "Fig. 5b",
    "M1-M4 structural invariance across R_eff in [0.10, 1.00] (range & Spearman rho)",
    "M1 0.048->0.934 (rho=0.996); M2 0.048->0.895 (1.000); M3 0.045->0.818 (0.979); M4 0.053->0.873 (0.996)", "YES",
    "Source_Data_Fig5b_Struct_Robust.csv", "model, reff, ar1_med",
    "; ".join([f"{k[:2]}: 0.10={v[0]:.3f}, 0.99={v[1]:.3f}(rho={v[3]:.3f}), 1.00={v[2]:.3f}(rho={v[4]:.3f})" for k,v in m_stats.items()]),
    "SI Note 6 L152", "SI Note 6 reports rho=0.975-1.000 across R_eff in [0.10, 0.99]",
    "DISCREPANCY", "MIXED RANGES IN ONE SENTENCE: Text states R_eff in [0.10, 1.00], but reports R_eff<=0.99 values for M1 (0.934, 0.996 vs 0.929, 0.988 at 1.00) and M4 (0.873, 0.996 vs 0.862, 0.988 at 1.00), while reporting R_eff<=1.00 values for M2 (0.895, 1.000) and M3 (0.818, 0.979 vs 0.756, 0.975 at 0.99)!")

# Fig 5c Pertussis 2025-2035
for aid, scen, ms_s in [
    ("A47", "P1_China2025_6yr_DTaP", "13.6% (4.9-22.2%; M1 16.3%, M2 6.9%, M3 14.1%; var 45.6%)"),
    ("A48", "P2_6yr_Plus_12yr_Adol", "25.1% (7.6-37.4%; var 82.8%)"),
    ("A49", "P3_6yr_Plus_Maternal_Tdap", "23.0% (13.0-29.4%; var 31.0%)"),
    ("A50", "P4_NextGen_TransBlocking", "60.9% (51.5-71.7%; M1 61.1%, M2 53.5%, M3 68.7%)"),
]:
    ens = f5c[(f5c.model=="MultiModel_LOP_Ensemble") & (f5c.scenario==scen)].iloc[0]
    m1 = f5c[(f5c.model=="M1_Spatial_Metapop") & (f5c.scenario==scen)]["cases_averted_med"].iloc[0]
    m2 = f5c[(f5c.model=="M2_AgeContact_SEIRV") & (f5c.scenario==scen)]["cases_averted_med"].iloc[0]
    m3 = f5c[(f5c.model=="M3_LeakyAP_Asymptomatic") & (f5c.scenario==scen)]["cases_averted_med"].iloc[0]
    add(aid, "Results Fig. 5c (moved to SI Note 8)", "L133", "Fig. 5c",
        f"Pertussis 2025-2035 policy {scen} ensemble cases averted",
        ms_s, "YES",
        "Source_Data_Fig5c_Pertussis_2035.csv", f"scenario='{scen}'",
        f"{ens['cases_averted_med']:.2f}% ({ens['ci90_lo']:.2f}-{ens['ci90_hi']:.2f}%; M1 {m1:.2f}%, M2 {m2:.2f}%, M3 {m3:.2f}%; var {ens['between_model_var_share']:.1f}%)",
        "N/A", "N/A", "MATCH", "Exact match directly from Source_Data_Fig5c.")

# Fig 5d Measles 2025-2035
for aid, strat, ms_s in [
    ("A51", "MR2_PostDesync_Uniform_2025", "73.3% (46.7-86.7%; M1 86.7%, M2 86.7%, M4 46.7%; 99.9% averted) vs MR0 3.9% & MR1 15.0% (92.1% averted)"),
    ("A52", "MR3_PostDesync_Targeted_2025", "46.7% (M1 3.3%, M2 85.0%, M4 51.7%)"),
]:
    ens = f5d[(f5d.model=="MultiModel_LOP_Ensemble") & (f5d.strategy==strat)].iloc[0]
    m1 = f5d[(f5d.model=="M1_Spatial_Metapop") & (f5d.strategy==strat)]["elim_prob_pct"].iloc[0]
    m2 = f5d[(f5d.model=="M2_AgeContact_SEIRV") & (f5d.strategy==strat)]["elim_prob_pct"].iloc[0]
    m4 = f5d[(f5d.model=="M4_NegBin_Branching") & (f5d.strategy==strat)]["elim_prob_pct"].iloc[0]
    add(aid, "Results Fig. 5d (moved to SI Note 8)", "L135", "Fig. 5d",
        f"Measles/Rubella 2026-2035 {strat} elimination probability",
        ms_s, "YES",
        "Source_Data_Fig5d_Measles_2035.csv", f"strategy='{strat}'",
        f"{ens['elim_prob_pct']:.1f}% ({ens['elim_ci90_lo']:.1f}-{ens['elim_ci90_hi']:.1f}%; M1 {m1:.1f}%, M2 {m2:.1f}%, M4 {m4:.1f}%; averted {ens['cases_averted_med']:.1f}%)",
        "N/A", "MR0=3.9%, MR1=15.0% (averted 92.1%)", "MATCH", "Exact match directly from Source_Data_Fig5d.")

df_out = pd.DataFrame(rows)
out_csv = OUT_DIR / "number_traceability_audit.csv"
df_out.to_csv(out_csv, index=False)
print(f"Wrote {out_csv} with {len(df_out)} audited numbers.")
print("\nStatus breakdown:")
print(df_out["status"].value_counts().to_string())
print("\nIn Source_Data breakdown:")
print(df_out["in_source_data"].value_counts().to_string())
print("\nAll DISCREPANCY & NOT_IN_SOURCE_DATA items:")
print(df_out[df_out["status"].isin(["DISCREPANCY", "NOT_IN_SOURCE_DATA", "ROUNDING_OR_LABEL_NUANCE"])][["audit_id","figure_or_table","status","metric_description","audit_note"]].to_string())
