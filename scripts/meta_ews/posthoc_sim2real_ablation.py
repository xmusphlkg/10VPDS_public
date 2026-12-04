#!/usr/bin/env python3
"""
EXPLICITLY POST-HOC MECHANISTIC DIAGNOSTIC ABLATION (NOT PART OF PRIMARY BLIND TEST).

Purpose:
Tests the exact mechanistic diagnosis of why full-feature pure-synthetic zero-shot meta-learners
(epiFFORMA_Temp20=0.590, MonoLogistic_Temp20=0.487, MonoGBDT_Temp20=0.391) suffered severe
sim-to-real degradation on GlobalID2 despite achieving 0.900-0.942 on the synthetic holdout:
  Cause 1: Log-count variance (`csd_variance`, synthetic AUC 0.716 -> GlobalID2 AUC 0.167) flips sign
           under discrete low-count importation bursts (1/mean_C variance scaling in log space).
  Cause 2: Trend/aberration metrics (`epi_log_growth_rate`, `epi_cori_rt_mean`, `epi_farrington_z`,
           synthetic AUC 0.56-0.78 -> GlobalID2 AUC 0.42-0.50) collapse during inter-epidemic &
           COVID-NPI negative-slope troughs.

Trains strictly on the SAME 2,400 pure-synthetic trajectories (zero real training samples),
restricting features ONLY to scale- & trend-invariant memory/persistence indicators:
  - PersistCore_5: csd_ar1_spearman, csd_multilag_recovery, csd_reddening, info_sample_entropy_inv, info_dfa_alpha
  - PersistSpatial_7: PersistCore_5 + sp_node_mixed_ar1 + sp_dominant_eig_share
Evaluates on China Matched 1k-10k, China All <=15k, China Post-2004 Pertussis Lead Time,
GlobalID2 All_Labeled, Strictly_PreSurge, Raw 380-10k, Raw 1k-10k, PerCapita, and Subnational Overlap.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from indicators import META_FEATURE_COLS
from meta_models import EpiFFORMAGatedEnsemble, EqualWeightEnsemble, MonotoneLogisticL2, fast_auc
from run_blind_benchmark import (
    circular_block_and_cluster_boot_paired,
    exact_auc_mw_tpr10,
    exact_china_episode_cluster_boot,
    find_operational_alarm_year,
)

OUT_DIR = Path("/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/meta_ews")

PERSIST_CORE_5 = [
    "csd_ar1_spearman",
    "csd_multilag_recovery",
    "csd_reddening",
    "info_sample_entropy_inv",
    "info_dfa_alpha",
]
PERSIST_SPATIAL_7 = PERSIST_CORE_5 + ["sp_node_mixed_ar1", "sp_dominant_eig_share"]


def main():
    rng = np.random.default_rng(20261215)
    df_syn = pd.read_csv(OUT_DIR / "synthetic_corpus_3000.csv")
    df_tr = df_syn[df_syn["split"] == "train"].reset_index(drop=True)
    df_ho = df_syn[df_syn["split"] == "holdout"].reset_index(drop=True)
    y_tr = df_tr["y"].values.astype(int)
    y_ho = df_ho["y"].values.astype(int)
    reg_tr = df_tr["regime"].values

    df_cn = pd.read_csv(OUT_DIR / "china_scored_windows_full.csv")
    df_ext = pd.read_csv(OUT_DIR / "globalid_scored_windows_labeled.csv")

    ablation_models = {}
    # Fit strictly on synthetic train (ZERO real samples)
    ablation_models["PostHoc_EqualWt_Persist5"] = EqualWeightEnsemble(PERSIST_CORE_5, META_FEATURE_COLS).fit(df_tr, y_tr)
    m_ml5 = MonotoneLogisticL2(PERSIST_CORE_5, META_FEATURE_COLS)
    m_ml5.fit_cv(df_tr, y_tr, strata=reg_tr)
    ablation_models["PostHoc_MonoLog_Persist5"] = m_ml5

    m_ff5 = EpiFFORMAGatedEnsemble(PERSIST_CORE_5, META_FEATURE_COLS)
    m_ff5.fit_cv(df_tr, y_tr, strata=reg_tr)
    ablation_models["PostHoc_epiFFORMA_Persist5"] = m_ff5

    ablation_models["PostHoc_EqualWt_PersistSpat7"] = EqualWeightEnsemble(PERSIST_SPATIAL_7, META_FEATURE_COLS).fit(df_tr, y_tr)
    m_ml7 = MonotoneLogisticL2(PERSIST_SPATIAL_7, META_FEATURE_COLS)
    m_ml7.fit_cv(df_tr, y_tr, strata=reg_tr)
    ablation_models["PostHoc_MonoLog_PersistSpat7"] = m_ml7

    m_ff7 = EpiFFORMAGatedEnsemble(PERSIST_SPATIAL_7, META_FEATURE_COLS)
    m_ff7.fit_cv(df_tr, y_tr, strata=reg_tr)
    ablation_models["PostHoc_epiFFORMA_PersistSpat7"] = m_ff7

    # Score China and GlobalID2
    cn_has_sp = df_cn["sp_fixed_sync"].notna()
    ext_has_sp = df_ext["sp_fixed_sync"].notna()
    for name, mdl in ablation_models.items():
        if "Spat7" in name:
            df_cn[name] = np.nan
            df_cn.loc[cn_has_sp, name] = mdl.predict_proba(df_cn.loc[cn_has_sp])
            df_ext[name] = np.nan
            df_ext.loc[ext_has_sp, name] = mdl.predict_proba(df_ext.loc[ext_has_sp])
        else:
            df_cn[name] = mdl.predict_proba(df_cn)
            df_ext[name] = mdl.predict_proba(df_ext)

    cn_matched = df_cn[(df_cn["outcome_label"].isin([0, 1])) & (df_cn["ann_mean"].between(1000.0, 10000.0))].copy()
    cn_alllow = df_cn[(df_cn["outcome_label"].isin([0, 1])) & (df_cn["ann_mean"] <= 15000.0)].copy()
    cn_pre04_cal = df_cn[(df_cn["outcome_label"] == 0) & (df_cn["end_year"] <= 2003) & (df_cn["ann_mean"] <= 15000.0)]
    cn_pre04_matched = df_cn[(df_cn["outcome_label"] == 0) & (df_cn["end_year"] <= 2003) & (df_cn["ann_mean"].between(1000.0, 10000.0))]
    df_pert08 = df_cn[(df_cn["disease"] == "Pertussis") & (df_cn["end_year"].between(2008, 2024))].sort_values("end_year")
    df_ecm_post = df_cn[(df_cn["disease"] == "ECM") & (df_cn["end_year"].between(2008, 2023))]
    df_je_post = df_cn[(df_cn["disease"] == "JE") & (df_cn["end_year"].between(2008, 2025))]
    df_pert_wp = df_cn[(df_cn["disease"] == "Pertussis") & (df_cn["end_year"].between(1990, 2003))]

    rows = []
    for name, mdl in ablation_models.items():
        syn_ho_auc = fast_auc(y_ho, mdl.predict_proba(df_ho))
        is_sp = "Spat7" in name

        # China Matched 1k-10k
        cn_m_ok = cn_matched.dropna(subset=[name])
        cn_ex = exact_china_episode_cluster_boot(cn_m_ok, name, {"cases": "ann_mean", "cori_mod6": "cori_rt_level"})
        cn_blk = circular_block_and_cluster_boot_paired(cn_m_ok, name, {"cori_mod6": "cori_rt_level"}, ep_col="episode", rng=rng, n_boot=1000)

        # China All <=15k
        cn_a_ok = cn_alllow.dropna(subset=[name])
        cn_all_auc = exact_auc_mw_tpr10(cn_a_ok["outcome_label"].values, cn_a_ok[name].values)[0]

        # Post-2004 Pertussis operational lead time (10% FPR)
        th_m = float(np.percentile(cn_pre04_matched[name].dropna().values, 90.0))
        decl_10 = find_operational_alarm_year(df_pert08["end_year"].values, df_pert08[name].values, th_m, persist_k=2)
        fpr_ecm = round(float(np.mean(df_ecm_post[name].dropna().values >= th_m) * 100.0), 1)
        fpr_je = round(float(np.mean(df_je_post[name].dropna().values >= th_m) * 100.0), 1)
        fpr_wp = round(float(np.mean(df_pert_wp[name].dropna().values >= th_m) * 100.0), 1)

        # External strata
        if not is_sp:
            e_all = circular_block_and_cluster_boot_paired(df_ext, name, {"cases": "ann_mean", "ar1": "csd_ar1_spearman"}, ep_col="episode_id", rng=rng, n_boot=1000)
            e_pre = circular_block_and_cluster_boot_paired(df_ext[df_ext["is_pre_surge"]], name, {"cases": "ann_mean"}, ep_col="episode_id", rng=rng, n_boot=1000)
            e_380 = circular_block_and_cluster_boot_paired(df_ext[df_ext["ann_mean"].between(380, 10000)], name, {"cases": "ann_mean"}, ep_col="episode_id", rng=rng, n_boot=1000)
            e_1k = circular_block_and_cluster_boot_paired(df_ext[df_ext["ann_mean"].between(1000, 10000)], name, {"cases": "ann_mean"}, ep_col="episode_id", rng=rng, n_boot=1000)
            e_pc = circular_block_and_cluster_boot_paired(df_ext[df_ext["rate_per_100k"].between(0.07, 0.71)], name, {"cases": "ann_mean"}, ep_col="episode_id", rng=rng, n_boot=1000)
            e_sub = circular_block_and_cluster_boot_paired(df_ext[ext_has_sp], name, {"cases": "ann_mean"}, ep_col="episode_id", rng=rng, n_boot=1000)
            th_cn = float(np.percentile(cn_pre04_cal[name].dropna().values, 90.0))
            sens_cn = float(np.mean(df_ext.loc[df_ext["outcome_label"] == 1, name].values >= th_cn))
            spec_cn = float(np.mean(df_ext.loc[df_ext["outcome_label"] == 0, name].values < th_cn))
        else:
            e_all = e_pre = e_380 = e_1k = e_pc = {}
            e_sub = circular_block_and_cluster_boot_paired(df_ext[ext_has_sp], name, {"cases": "ann_mean", "ar1": "csd_ar1_spearman"}, ep_col="episode_id", rng=rng, n_boot=1000)
            th_cn = float(np.percentile(cn_pre04_cal[name].dropna().values, 90.0))
            sub_e = df_ext[ext_has_sp]
            sens_cn = float(np.mean(sub_e.loc[sub_e["outcome_label"] == 1, name].values >= th_cn))
            spec_cn = float(np.mean(sub_e.loc[sub_e["outcome_label"] == 0, name].values < th_cn))

        rows.append(dict(
            ablation_model=name,
            syn_holdout_auc=round(syn_ho_auc, 4),
            cn_matched_1k10k_auc=cn_ex["auc_pooled"],
            cn_matched_eq_ep_auc=cn_ex["auc_eq_ep_wt"],
            cn_ep_p_vs_cases=cn_ex["exact_ep_p_vs_cases"],
            cn_ep_p_vs_cori=cn_ex["exact_ep_p_vs_cori_mod6"],
            cn_blk_p_vs_cori=cn_blk.get("block_p_vs_cori_mod6", np.nan),
            cn_all_le15k_auc=round(cn_all_auc, 4),
            cn_pert08_decl_10fpr=decl_10,
            cn_fpr_ecm_je_wp=f"{fpr_ecm}/{fpr_je}/{fpr_wp}",
            ext_all130_auc=e_all.get("auc", np.nan),
            ext_all130_hmp=e_all.get("nonoverlap5_hmp", np.nan),
            ext_all130_ep_ci=f"[{e_all.get('ep_cluster_ci_lo', np.nan)}, {e_all.get('ep_cluster_ci_hi', np.nan)}]" if e_all else "",
            ext_presurge_auc=e_pre.get("auc", np.nan),
            ext_raw380_auc=e_380.get("auc", np.nan),
            ext_raw1k_auc=e_1k.get("auc", np.nan),
            ext_pc007_auc=e_pc.get("auc", np.nan),
            ext_subnat_auc=e_sub.get("auc", np.nan),
            ext_subnat_hmp=e_sub.get("nonoverlap5_hmp", np.nan),
            ext_cn_th_sens_spec=f"{sens_cn*100:.1f}%/{spec_cn*100:.1f}%",
        ))

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(OUT_DIR / "posthoc_sim2real_ablation.csv", index=False)
    print("=== EXPLICITLY POST-HOC SIM-TO-REAL DIAGNOSTIC ABLATION (Scale- & Trend-Invariant Persistence Core) ===")
    print(df_ab.to_string(index=False))

    # Print MonoLog_Persist5 and PersistSpat7 weights
    for m_k, mdl in [("PostHoc_MonoLog_Persist5", m_ml5), ("PostHoc_MonoLog_PersistSpat7", m_ml7)]:
        bs = max(float(np.sum(mdl.beta_)), 1e-12)
        wstr = ", ".join(f"{c}={b/bs:.3f}" for c, b in zip(mdl.feature_cols, mdl.beta_))
        print(f"  {m_k} synthetic-learned weights: {wstr}")


if __name__ == "__main__":
    main()
