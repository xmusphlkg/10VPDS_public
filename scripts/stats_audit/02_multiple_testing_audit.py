"""
Statistical Robustness Audit — Part (b):
Unified Multiple-Testing Strategy (Holm-Bonferroni & Benjamini-Hochberg FDR)
across ALL key hypothesis tests reported in the Manuscript & Supplementary Tables.

Outputs written strictly to:
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/stats_audit/
    - audit_b1_multiple_testing_by_family.csv
    - audit_b2_multiple_testing_global_primary.csv
    - audit_b3_fragile_claims_summary.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
TAB_DIR = ROOT / "critical_transitions/outputs/tables"
SUPP_DIR = ROOT / "critical_transitions/supplementary/tables"
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/stats_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def bh_fdr_adjust(pvals: np.ndarray) -> np.ndarray:
    """Exact Benjamini-Hochberg FDR step-up adjusted p-values (q-values)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = (m / float(rank + 1)) * p[idx]
        running_min = min(running_min, val)
        adj[idx] = min(1.0, running_min)
    return adj


def apply_mtc(df_fam: pd.DataFrame) -> pd.DataFrame:
    df = df_fam.copy()
    p = df["p_raw"].values.astype(float)
    df["m_tests"] = len(p)
    df["p_holm"] = np.round(holm_adjust(p), 5)
    df["q_bh_fdr"] = np.round(bh_fdr_adjust(p), 5)
    df["sig_raw_05"] = p < 0.05
    df["sig_bh_10"] = df["q_bh_fdr"] < 0.10
    df["sig_bh_05"] = df["q_bh_fdr"] < 0.05
    df["sig_holm_05"] = df["p_holm"] < 0.05
    df["verdict"] = np.where(
        ~df["sig_raw_05"],
        "Non-significant even unadjusted",
        np.where(
            df["sig_holm_05"],
            "Survives Holm & BH-FDR (p<0.05)",
            np.where(
                df["sig_bh_05"],
                "Survives BH-FDR (q<0.05) only; fails Holm",
                np.where(
                    df["sig_bh_10"],
                    "Borderline (BH-FDR 0.05<=q<0.10); fails Holm",
                    "FAILS both Holm & BH-FDR (q>=0.10)",
                ),
            ),
        ),
    )
    return df


def run_audit_b():
    print("=== Statistical Audit Part (b): Unified Multiple-Testing Strategy (Holm & BH-FDR) ===")
    families = []

    # ------------------------------------------------------------------
    # Load authoritative source CSV tables
    # ------------------------------------------------------------------
    df_ep2 = pd.read_csv(TAB_DIR / "ct2_episode_kendall_surrogate.csv")
    df_iaaft8 = pd.read_csv(TAB_DIR / "ct8_iaaft_vs_ft_surrogates.csv")
    df_thin2 = pd.read_csv(TAB_DIR / "ct2_temporal_poisson_thinning_1000.csv")
    df_obs8 = pd.read_csv(TAB_DIR / "ct8_observation_process_nulls.csv")
    df_prov_thin = pd.read_csv(SUPP_DIR / "Supplementary_Table_4b_provincial_thinning.csv")
    df_roc8 = pd.read_csv(TAB_DIR / "ct8_roc_nonoverlap_cluster_prospective.csv")
    df_sp9 = pd.read_csv(TAB_DIR / "ct9_spatial_network_bootstrap_and_nulls.csv")
    df_ox9 = pd.read_csv(TAB_DIR / "ct9_oxcgrt_hysteresis_robustness.csv")
    df_wf7 = pd.read_csv(SUPP_DIR / "Supplementary_Table_7.csv")
    df_wf9 = pd.read_csv(TAB_DIR / "ct9_wavefront_rigor.csv")

    # ------------------------------------------------------------------
    # FAMILY 1A: Table 1 Primary Temporal AR(1) IAAFT Tests (m=7, ct2)
    # ------------------------------------------------------------------
    t1_eps = [
        "Diphtheria_TrueElim_1980_1999",
        "Polio_PreResurg_1983_1990",
        "Polio_TrueElim_1991_1999",
        "ECM_DeepRetreat_1985_2019",
        "JE_DeepRetreat_1990_2025",
        "Measles_KnifeEdge_1980_2019",
        "Pertussis_PostAP_2008_2019",
    ]
    rows = []
    for ep in t1_eps:
        r = df_ep2[df_ep2.episode == ep].iloc[0]
        rows.append(dict(
            family="F1A_Table1_Temporal_AR1_IAAFT_ct2",
            test_id=f"{ep}|AR1_IAAFT",
            manuscript_loc="Table 1 / Fig 2d",
            statistic=f"tau={r.tau_ar1_spearman:.3f}",
            p_raw=float(r.p_surrogate_ar1s),
            primary_global=True,
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # ------------------------------------------------------------------
    # FAMILY 1B: All 10 Episodes x 2 Metrics (AR1 + Reddening) IAAFT (m=20, ct2 & ct8)
    # ------------------------------------------------------------------
    rows_ct2, rows_ct8 = [], []
    for r in df_ep2.itertuples():
        rows_ct2.append(dict(
            family="F1B_All10Episodes_AR1_Red_IAAFT_ct2",
            test_id=f"{r.episode}|AR1_IAAFT",
            manuscript_loc="Results Sec 2 / Supp Table 3",
            statistic=f"tau={r.tau_ar1_spearman:.3f}",
            p_raw=float(r.p_surrogate_ar1s),
            primary_global=False,
        ))
        rows_ct2.append(dict(
            family="F1B_All10Episodes_AR1_Red_IAAFT_ct2",
            test_id=f"{r.episode}|Reddening_IAAFT",
            manuscript_loc="Results Sec 2 / Supp Table 3",
            statistic=f"tau={r.tau_reddening:.3f}",
            p_raw=float(r.p_surrogate_red),
            primary_global=(r.episode in ("ECM_DeepRetreat_1985_2019", "Diphtheria_TrueElim_1980_1999", "Measles_KnifeEdge_1980_2019", "Pertussis_PostAP_2008_2019")),
        ))
    families.append(apply_mtc(pd.DataFrame(rows_ct2)))

    for r in df_iaaft8.itertuples():
        rows_ct8.append(dict(
            family="F1C_All10Episodes_AR1_Red_IAAFT_ct8_seed2",
            test_id=f"{r.episode}|{r.metric}_IAAFT_ct8",
            manuscript_loc="Supp Table 11a",
            statistic=f"tau={r.obs_tau:.3f}",
            p_raw=float(r.p_iaaft_two_sided),
            primary_global=False,
        ))
    families.append(apply_mtc(pd.DataFrame(rows_ct8)))

    # ------------------------------------------------------------------
    # FAMILY 2A: Temporal Binomial-Thinning Nulls (m=8)
    # ------------------------------------------------------------------
    rows = []
    for r in df_thin2.itertuples():
        # Directional hypothesis: Pertussis rises above null; Diphtheria/ECM/Polio fall below null
        is_pert = r.disease == "Pertussis"
        p_ar1 = float(r.p_above_null) if is_pert else float(r.p_below_null)
        p_red = float(r.p_red_above) if is_pert else float(r.p_red_below)
        rows.append(dict(
            family="F2A_Temporal_Thinning_Nulls",
            test_id=f"{r.test}|AR1_{'above' if is_pert else 'below'}",
            manuscript_loc="Results Sec 2 / Fig 2b / Supp Table 4a",
            statistic=f"obs={r.target_ar1:.3f}_vs_null={r.null_ar1_med:.3f}",
            p_raw=p_ar1,
            primary_global=(r.disease in ("Pertussis", "Diphtheria")),
        ))
        rows.append(dict(
            family="F2A_Temporal_Thinning_Nulls",
            test_id=f"{r.test}|Red_{'above' if is_pert else 'below'}",
            manuscript_loc="Results Sec 2 / Supp Table 4a",
            statistic=f"obs={r.target_red:.3f}_vs_null={r.null_red_med:.3f}",
            p_raw=p_red,
            primary_global=(r.disease == "Pertussis"),
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # ------------------------------------------------------------------
    # FAMILY 2B: Pertussis Extended Observation-Process Nulls (m=20, orig; m=20, causal)
    # ------------------------------------------------------------------
    for det_lbl, fam_name in [
        ("original_twosided_gauss", "F2B_Pertussis_Extended_ObsNulls_Orig"),
        ("causal_within_linear", "F2C_Pertussis_Extended_ObsNulls_CausalLin"),
    ]:
        sub = df_obs8[(df_obs8.transition == "Pertussis_wP94_03_to_aP08_14") & (df_obs8.detrender == det_lbl)]
        rows = []
        for r in sub.itertuples():
            rows.append(dict(
                family=fam_name,
                test_id=f"{r.obs_model}|AR1_above",
                manuscript_loc="Results Sec 2 / Supp Table 11c",
                statistic=f"obs={r.obs_target_ar1:.3f}_vs_null={r.null_ar1_med:.3f}",
                p_raw=float(r.p_ar1_above_null),
                primary_global=False,
            ))
            rows.append(dict(
                family=fam_name,
                test_id=f"{r.obs_model}|Red_above",
                manuscript_loc="Results Sec 2 / Supp Table 11c",
                statistic=f"obs={r.obs_target_red:.3f}_vs_null={r.null_red_med:.3f}",
                p_raw=float(r.p_red_above_null),
                primary_global=False,
            ))
        families.append(apply_mtc(pd.DataFrame(rows)))

    # ------------------------------------------------------------------
    # FAMILY 2D: Provincial Post-2020 Thinning Nulls (m=6 primary dd/des directional)
    # ------------------------------------------------------------------
    rows = []
    for r in df_prov_thin.itertuples():
        # Pertussis: thin post to pre -> test if thinned post > pre (p_collapse_dd = P(null <= pre) = 0.001)
        # Mumps: thin pre to post -> test if post > null (p_surge_dd = 0.001)
        # Rubella/Measles/HepA: thin pre to post -> test if post < null (p_collapse_des or p_collapse_dd)
        if r.disease == "Pertussis":
            p_use, metric_lbl = float(r.p_collapse_dd), "dd_thinned_post_gt_pre"
        elif r.disease == "Mumps":
            p_use, metric_lbl = float(r.p_surge_dd), "dd_post_gt_thinned_pre"
        else:
            p_use, metric_lbl = float(r.p_collapse_des), "des_post_lt_thinned_pre"
        rows.append(dict(
            family="F2D_Provincial_Post2020_Thinning_Nulls",
            test_id=f"{r.disease}_{r.comparison}|{metric_lbl}",
            manuscript_loc="Results Sec 3 / Fig 3c / Supp Table 4b",
            statistic=f"post={r.post_dd_hepb_adj if r.disease in ('Pertussis','Mumps') else r.post_des_hepb_adj:.3f}",
            p_raw=p_use,
            primary_global=(r.disease in ("Pertussis", "Mumps", "Rubella")),
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # ------------------------------------------------------------------
    # FAMILY 3: 46-Year Spatial Synchrony Trends (Table 1 m=6; All 9 episodes active & fixed; IAAFT)
    # ------------------------------------------------------------------
    sp_t1_eps = [
        "Diphtheria_TrueElim_1984_2002",
        "Polio_TrueElim_1985_1999",
        "ECM_DeepRetreat_1985_2009",
        "JE_Elim_1990_2025",
        "Measles_KnifeEdge_1984_2019",
        "Pertussis_Full_ReCoupling_2004_2025",
    ]
    for def_name, p_col, fam_t1, fam_all in [
        ("active_sigma12", "p_boot_tau", "F3A_Table1_Spatial_Active_ProvBoot", "F3C_All9Spatial_Active_ProvBoot"),
        ("fixed_panel_zero0", "p_boot_tau", "F3B_Table1_Spatial_Fixed_ProvBoot", "F3D_All9Spatial_Fixed_ProvBoot"),
        ("fixed_panel_zero0", "p_iaaft_tau", None, "F3E_All9Spatial_Fixed_IAAFT"),
    ]:
        sub_all = df_sp9[(df_sp9.definition == def_name) & (df_sp9.version == "strict") & (df_sp9.distance_band == "all")]
        if fam_t1 is not None:
            rows_t1 = []
            for ep in sp_t1_eps:
                r = sub_all[sub_all.episode == ep].iloc[0]
                rows_t1.append(dict(
                    family=fam_t1,
                    test_id=f"{ep}|{def_name}|{p_col}",
                    manuscript_loc="Table 1 / Fig 3a / Supp Table 12a",
                    statistic=f"tau={r.tau_sync:.3f}",
                    p_raw=float(r[p_col]),
                    primary_global=(fam_t1 == "F3B_Table1_Spatial_Fixed_ProvBoot"),
                ))
            families.append(apply_mtc(pd.DataFrame(rows_t1)))

        rows_all = []
        for r in sub_all.itertuples():
            rows_all.append(dict(
                family=fam_all,
                test_id=f"{r.episode}|{def_name}|{p_col}",
                manuscript_loc="Results Sec 3 / Supp Table 12a",
                statistic=f"tau={r.tau_sync:.3f}",
                p_raw=float(getattr(r, p_col)),
                primary_global=(fam_all == "F3D_All9Spatial_Fixed_ProvBoot" and r.episode in ("Pertussis_wP_Retreat_1984_2003", "Pertussis_PreCOVID_ReCoupling_2004_2019")),
            ))
        families.append(apply_mtc(pd.DataFrame(rows_all)))

    # ------------------------------------------------------------------
    # FAMILY 4: ROC & Surveillance Comparisons (Matched Volume 1k-10k)
    # ------------------------------------------------------------------
    key_roc_models = [
        "Spearman_AR1_Orig",
        "Hybrid_EWS_Rt_Farr_Orig",
        "Spearman_AR1_CausalWithinGauss",
        "Hybrid_EWS_Rt_Farr_CausalWithinGauss",
        "Spearman_AR1_CausalWithinLin",
        "Hybrid_EWS_Rt_Farr_CausalWithinLin",
    ]
    for vtype, fam_name in [
        ("Circular_Block_Boot_L5", "F4A_ROC_Matched_BlockBootL5_Paired"),
        ("Episode_Cluster_Boot", "F4B_ROC_Matched_EpisodeCluster_Paired"),
    ]:
        sub = df_roc8[(df_roc8.validation_type == vtype) & (df_roc8.stratum == "Matched_Volume_1k_10k") & (df_roc8.model.isin(key_roc_models))]
        rows = []
        for r in sub.itertuples():
            rows.append(dict(
                family=fam_name,
                test_id=f"{r.model}|vs_Cases",
                manuscript_loc="Results Sec 2&5 / Supp Table 11b",
                statistic=f"dAUC={r.delta_vs_cases:+.3f}",
                p_raw=float(r.p_vs_cases),
                primary_global=(vtype == "Circular_Block_Boot_L5" and r.model in ("Spearman_AR1_Orig", "Hybrid_EWS_Rt_Farr_Orig", "Hybrid_EWS_Rt_Farr_CausalWithinGauss")),
            ))
            rows.append(dict(
                family=fam_name,
                test_id=f"{r.model}|vs_CoriRt",
                manuscript_loc="Results Sec 2&5 / Supp Table 11b",
                statistic=f"dAUC={r.delta_vs_cori_rt:+.3f}",
                p_raw=float(r.p_vs_cori_rt),
                primary_global=(vtype == "Circular_Block_Boot_L5" and r.model in ("Spearman_AR1_Orig", "Hybrid_EWS_Rt_Farr_Orig", "Hybrid_EWS_Rt_Farr_CausalWithinGauss")),
            ))
        families.append(apply_mtc(pd.DataFrame(rows)))

    # Non-overlapping 5-yr HMP across all primary models
    sub_no = df_roc8[(df_roc8.validation_type == "NonOverlap_5yr_All5Offsets") & (df_roc8.stratum == "Matched_Volume_1k_10k")]
    rows = []
    for r in sub_no.itertuples():
        rows.append(dict(
            family="F4C_ROC_Matched_NonOverlap5yr_HMP",
            test_id=f"{r.model}|NonOverlap5yr_HMP",
            manuscript_loc="Results Sec 2 / Supp Table 11b",
            statistic=f"meanAUC={r.auc:.3f}",
            p_raw=float(r.p_mw_or_hmp),
            primary_global=(r.model in ("Spearman_AR1_Orig", "Spearman_AR1_CausalWithinGauss")),
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # ------------------------------------------------------------------
    # FAMILY 5: 2020-2025 OxCGRT Stringency Regressions across 8 Active Pathogens
    # ------------------------------------------------------------------
    sub_ox_supp = df_ox9[(df_ox9.specification == "orig_spec3_replicated") & (df_ox9.outcome == "log_supp_20_22_vs_18_19")]
    sub_ox_both = df_ox9[(df_ox9.specification == "orig_spec3_replicated") & (df_ox9.outcome.isin(["log_supp_20_22_vs_18_19", "log_hyst_23_25_vs_18_19"]))]
    sub_ox_plac = df_ox9[(df_ox9.specification == "placebo_pretrend_balance") & (df_ox9.outcome == "pretrend_15_19")]

    for p_col, tag in [("p_ols", "OLS"), ("p_hc3", "HC3"), ("p_perm_2000", "Perm2000")]:
        rows = []
        for r in sub_ox_supp.itertuples():
            rows.append(dict(
                family=f"F5A_OxCGRT_8Pathogens_Supp2020_22_{tag}",
                test_id=f"{r.disease}|log_supp_20_22|{tag}",
                manuscript_loc="Results Sec 3 / Supp Table 12b",
                statistic=f"beta={r.beta:.3f}",
                p_raw=float(getattr(r, p_col)),
                primary_global=(tag == "HC3" and r.disease == "Measles"),
            ))
        families.append(apply_mtc(pd.DataFrame(rows)))

        rows_b = []
        for r in sub_ox_both.itertuples():
            rows_b.append(dict(
                family=f"F5B_OxCGRT_8Pathogens_SuppAndHyst16_{tag}",
                test_id=f"{r.disease}|{r.outcome}|{tag}",
                manuscript_loc="Results Sec 3 / Supp Table 12b",
                statistic=f"beta={r.beta:.3f}",
                p_raw=float(getattr(r, p_col)),
                primary_global=(tag == "HC3" and r.disease == "Measles" and r.outcome == "log_hyst_23_25_vs_18_19"),
            ))
        families.append(apply_mtc(pd.DataFrame(rows_b)))

    rows_pl = []
    for r in sub_ox_plac.itertuples():
        rows_pl.append(dict(
            family="F5C_OxCGRT_8Pathogens_PreTrendPlacebo_HC3",
            test_id=f"{r.disease}|pretrend_15_19|HC3",
            manuscript_loc="Results Sec 3 / Supp Table 12b",
            statistic=f"beta={r.beta:.3f}",
            p_raw=float(r.p_hc3),
            primary_global=False,
        ))
    families.append(apply_mtc(pd.DataFrame(rows_pl)))

    # ------------------------------------------------------------------
    # FAMILY 6: 2023-2025 Pertussis Wavefront Timing Correlates & Multivariable OLS/HC3
    # ------------------------------------------------------------------
    wf_all31 = df_wf7[df_wf7.subset == "All 31 provinces"]
    wf_com31 = wf_all31[wf_all31.timing_metric == "com_mo"]
    rows = []
    for r in wf_com31.itertuples():
        rows.append(dict(
            family="F6A_Wavefront_com_mo_6Predictors_Spearman",
            test_id=f"com_mo|{r.predictor}|Spearman",
            manuscript_loc="Results Sec 3 / Fig 3d / Supp Table 7",
            statistic=f"r={r.spearman_r:.3f}",
            p_raw=float(r.spearman_p),
            primary_global=(r.predictor in ("lon", "urban_2023", "lat")),
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    rows = []
    for r in wf_all31.itertuples():
        rows.append(dict(
            family="F6B_Wavefront_All3Metrics_6Predictors_Spearman",
            test_id=f"{r.timing_metric}|{r.predictor}|Spearman",
            manuscript_loc="Supp Table 7",
            statistic=f"r={r.spearman_r:.3f}",
            p_raw=float(r.spearman_p),
            primary_global=False,
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # Multivariable HC3 for com_mo
    wf_mv = df_wf9[(df_wf9.subset == "All_31_provinces") & (df_wf9.timing_metric == "com_mo") & (df_wf9.model_spec == "full_multivar_lon")]
    rows = []
    for r in wf_mv.itertuples():
        rows.append(dict(
            family="F6C_Wavefront_com_mo_FullMultivar_HC3",
            test_id=f"com_mo|multivar|{r.predictor}|HC3",
            manuscript_loc="Results Sec 3 / Supp Table 12c",
            statistic=f"beta={r.beta_std:.3f}",
            p_raw=float(r.p_hc3),
            primary_global=False,
        ))
    families.append(apply_mtc(pd.DataFrame(rows)))

    # Combine all families
    df_all_fam = pd.concat(families, ignore_index=True)
    df_all_fam.to_csv(OUT_DIR / "audit_b1_multiple_testing_by_family.csv", index=False)

    # Global cross-manuscript primary tests (deduplicated)
    df_glob = df_all_fam[df_all_fam["primary_global"]].drop_duplicates(subset=["test_id"]).copy()
    df_glob["family_origin"] = df_glob["family"]
    df_glob["family"] = "GLOBAL_ALL_PRIMARY_MANUSCRIPT_TESTS"
    df_glob = apply_mtc(df_glob)
    df_glob.to_csv(OUT_DIR / "audit_b2_multiple_testing_global_primary.csv", index=False)

    # Extract fragile claims: raw P < 0.05 but fails Holm or BH-FDR (within family OR globally)
    fragile_fam = df_all_fam[(df_all_fam.sig_raw_05) & (~df_all_fam.sig_holm_05)].copy()
    fragile_fam.to_csv(OUT_DIR / "audit_b3_fragile_claims_summary.csv", index=False)

    # Print clear summary
    print(f"\nTotal families audited: {df_all_fam['family'].nunique()} (total test rows: {len(df_all_fam)})")
    print(f"Global primary manuscript tests: m = {len(df_glob)}")
    print("\n=== KEY FAMILY RESULTS: Tests with raw P < 0.05 that FAIL Holm or BH-FDR ===")
    key_fams = [
        "F1A_Table1_Temporal_AR1_IAAFT_ct2",
        "F1B_All10Episodes_AR1_Red_IAAFT_ct2",
        "F2A_Temporal_Thinning_Nulls",
        "F3A_Table1_Spatial_Active_ProvBoot",
        "F3B_Table1_Spatial_Fixed_ProvBoot",
        "F3D_All9Spatial_Fixed_ProvBoot",
        "F3E_All9Spatial_Fixed_IAAFT",
        "F4A_ROC_Matched_BlockBootL5_Paired",
        "F4B_ROC_Matched_EpisodeCluster_Paired",
        "F5A_OxCGRT_8Pathogens_Supp2020_22_HC3",
        "F5B_OxCGRT_8Pathogens_SuppAndHyst16_HC3",
        "F5A_OxCGRT_8Pathogens_Supp2020_22_OLS",
        "F5C_OxCGRT_8Pathogens_PreTrendPlacebo_HC3",
        "F6A_Wavefront_com_mo_6Predictors_Spearman",
        "F6C_Wavefront_com_mo_FullMultivar_HC3",
    ]
    for fm in key_fams:
        sub = df_all_fam[df_all_fam.family == fm]
        sig_raw = sub[sub.sig_raw_05]
        print(f"\n--- {fm} (m={len(sub)}, raw<0.05: {len(sig_raw)}, BH<0.05: {sub.sig_bh_05.sum()}, Holm<0.05: {sub.sig_holm_05.sum()}) ---")
        if len(sig_raw) > 0:
            print(sig_raw[["test_id", "statistic", "p_raw", "q_bh_fdr", "p_holm", "verdict"]].to_string(index=False))
        else:
            print("  (No tests with raw P < 0.05)")

    print("\n=== GLOBAL PRIMARY MANUSCRIPT TESTS (m={}) ===".format(len(df_glob)))
    print(df_glob[["family_origin", "test_id", "p_raw", "q_bh_fdr", "p_holm", "verdict"]].sort_values("p_raw").to_string(index=False))


if __name__ == "__main__":
    run_audit_b()
