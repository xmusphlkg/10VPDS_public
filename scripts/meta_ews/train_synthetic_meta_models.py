#!/usr/bin/env python3
"""
Step 2 & 3: Pure-Synthetic Corpus Generation & Zero-Shot Disease-Agnostic Meta-Model Training.

STRICT ISOLATION GUARANTEE:
This script has ZERO imports of SQLite and ZERO references to China or GlobalID2 real datasets.
All preprocessing statistics, univariate calibrators, hyperparameters (5-fold synthetic CV),
and final frozen model parameters are learned EXCLUSIVELY on pure-synthetic trajectories.

Outputs (strictly inside revision/meta_ews/):
  - synthetic_corpus_3000.csv
  - synthetic_cv_and_holdout_benchmark.csv
  - synthetic_regime_breakdown.csv
  - synthetic_dynamic_weights_by_regime.csv
  - synthetic_monologistic_weights.csv
  - frozen_zero_shot_models.pkl
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from indicators import (
    ALL_SPATIOTEMPORAL_COLS,
    ALL_TEMPORAL_COLS,
    INDICATOR_FAMILY,
    META_FEATURE_COLS,
    SPATIAL_COLS,
    TEMPORAL_CSD_COLS,
    TEMPORAL_EPI_COLS,
    TEMPORAL_INFO_COLS,
)
from meta_models import (
    EpiFFORMAGatedEnsemble,
    EqualWeightEnsemble,
    MonotoneLogisticL2,
    MonotoneShallowGBDT,
    binary_log_loss,
    fast_auc,
)
from synthetic_generator import REGIME_SPECS, generate_synthetic_corpus

OUT_DIR = Path("/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/meta_ews")
OUT_DIR.mkdir(parents=True, exist_ok=True)

DYN15_COLS = TEMPORAL_CSD_COLS + TEMPORAL_INFO_COLS
GBDT_CONTEXT_COLS = ["meta_log_vol", "meta_zero_frac", "meta_seas_r1", "meta_abs_trend"]


def main():
    t0 = time.time()
    print("=== [PURE SYNTHETIC] Generating 3,000-trajectory multi-regime metapopulation corpus ===")
    df_train, df_hold = generate_synthetic_corpus(n_per_regime=250, base_seed=20261203, train_frac=0.80)
    df_all = pd.concat([df_train, df_hold], ignore_index=True)
    df_all.to_csv(OUT_DIR / "synthetic_corpus_3000.csv", index=False)

    y_tr = df_train["y"].values.astype(int)
    y_ho = df_hold["y"].values.astype(int)
    reg_tr = df_train["regime"].values
    reg_ho = df_hold["regime"].values

    vol_auc_tr = fast_auc(y_tr, df_train["ann_mean"].values)
    vol_auc_ho = fast_auc(y_ho, df_hold["ann_mean"].values)
    print(f"Volume-neutrality audit: Naive Annual Cases AUC = {vol_auc_tr:.4f} (train), {vol_auc_ho:.4f} (holdout)")

    # ------------------------------------------------------------------
    # Fit all zero-shot models strictly on df_train (CV inside df_train)
    # ------------------------------------------------------------------
    models = {}
    bench_rows = []

    # 1. Single-indicator baselines on synthetic train & holdout
    for col in ["ann_mean"] + ALL_SPATIOTEMPORAL_COLS:
        fam = "Naive_Volume" if col == "ann_mean" else INDICATOR_FAMILY[col]
        bench_rows.append(dict(
            model=col,
            family=fam,
            tier="Single_Indicator",
            cv_auc=round(fast_auc(y_tr, df_train[col].values), 4),
            cv_logloss=np.nan,
            holdout_auc=round(fast_auc(y_ho, df_hold[col].values), 4),
            holdout_logloss=np.nan,
            selected_hyperparams="",
        ))

    def _register_ensemble(name: str, tier: str, family: str, mdl, cv_info: dict | None, hyper_str: str):
        models[name] = mdl
        p_ho = mdl.predict_proba(df_hold)
        auc_ho = fast_auc(y_ho, p_ho)
        ll_ho = binary_log_loss(y_ho, p_ho)
        if cv_info is not None:
            cv_auc = cv_info["best_cv_auc"]
            cv_ll = cv_info["best_cv_logloss"]
        else:
            p_tr = mdl.predict_proba(df_train)
            cv_auc = fast_auc(y_tr, p_tr)
            cv_ll = binary_log_loss(y_tr, p_tr)
        print(f"  [{tier:14s}] {name:28s}: CV_AUC={cv_auc:.4f} (LL={cv_ll:.4f}) | Holdout_AUC={auc_ho:.4f} (LL={ll_ho:.4f}) | {hyper_str}")
        bench_rows.append(dict(
            model=name,
            family=family,
            tier=tier,
            cv_auc=round(float(cv_auc), 4),
            cv_logloss=round(float(cv_ll), 4),
            holdout_auc=round(float(auc_ho), 4),
            holdout_logloss=round(float(ll_ho), 4),
            selected_hyperparams=hyper_str,
        ))
        return p_ho

    print("\n=== Training Zero-Shot Meta-Learners (5-fold Synthetic CV) ===")
    hold_preds = {}

    # Tier 1: Pure-Dynamics 15-indicator (CSD + Info/Nonlinear)
    m_eq_d15 = EqualWeightEnsemble(DYN15_COLS, META_FEATURE_COLS).fit(df_train, y_tr)
    hold_preds["EqualWeight_Dyn15"] = _register_ensemble("EqualWeight_Dyn15", "Dynamics_15", "Equal_Weight", m_eq_d15, None, "unweighted")

    m_ff_d15 = EpiFFORMAGatedEnsemble(DYN15_COLS, META_FEATURE_COLS)
    cv_ff_d15 = m_ff_d15.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["epiFFORMA_Dyn15"] = _register_ensemble(
        "epiFFORMA_Dyn15", "Dynamics_15", "epiFFORMA_Gated", m_ff_d15, cv_ff_d15,
        f"lam_w={cv_ff_d15['best_lam_w']},lam_c={cv_ff_d15['best_lam_c']}"
    )

    m_ml_d15 = MonotoneLogisticL2(DYN15_COLS, META_FEATURE_COLS)
    cv_ml_d15 = m_ml_d15.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["MonoLogistic_Dyn15"] = _register_ensemble(
        "MonoLogistic_Dyn15", "Dynamics_15", "Monotone_Logistic", m_ml_d15, cv_ml_d15,
        f"lam={cv_ml_d15['best_lam']}"
    )

    # Tier 2: Full Universal Temporal 20-indicator (CSD + Info/Nonlinear + Epi Surveillance)
    m_eq_t20 = EqualWeightEnsemble(ALL_TEMPORAL_COLS, META_FEATURE_COLS).fit(df_train, y_tr)
    hold_preds["EqualWeight_Temp20"] = _register_ensemble("EqualWeight_Temp20", "Temporal_20", "Equal_Weight", m_eq_t20, None, "unweighted")

    m_ff_t20 = EpiFFORMAGatedEnsemble(ALL_TEMPORAL_COLS, META_FEATURE_COLS)
    cv_ff_t20 = m_ff_t20.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["epiFFORMA_Temp20"] = _register_ensemble(
        "epiFFORMA_Temp20", "Temporal_20", "epiFFORMA_Gated", m_ff_t20, cv_ff_t20,
        f"lam_w={cv_ff_t20['best_lam_w']},lam_c={cv_ff_t20['best_lam_c']}"
    )

    m_ml_t20 = MonotoneLogisticL2(ALL_TEMPORAL_COLS, META_FEATURE_COLS)
    cv_ml_t20 = m_ml_t20.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["MonoLogistic_Temp20"] = _register_ensemble(
        "MonoLogistic_Temp20", "Temporal_20", "Monotone_Logistic", m_ml_t20, cv_ml_t20,
        f"lam={cv_ml_t20['best_lam']}"
    )

    m_gb_t20 = MonotoneShallowGBDT(ALL_TEMPORAL_COLS, GBDT_CONTEXT_COLS)
    cv_gb_t20 = m_gb_t20.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["MonoGBDT_Temp20"] = _register_ensemble(
        "MonoGBDT_Temp20", "Temporal_20", "Monotone_GBDT", m_gb_t20, cv_gb_t20,
        f"n_trees={cv_gb_t20['best_n_trees']},depth=2,min_leaf=50"
    )

    # Tier 3: Spatiotemporal Multi-Node 24-indicator (20 Temporal + 4 Masuda/Sync Spatial)
    m_eq_st24 = EqualWeightEnsemble(ALL_SPATIOTEMPORAL_COLS, META_FEATURE_COLS).fit(df_train, y_tr)
    hold_preds["EqualWeight_SpatioTemp24"] = _register_ensemble("EqualWeight_SpatioTemp24", "SpatioTemp_24", "Equal_Weight", m_eq_st24, None, "unweighted")

    m_ff_st24 = EpiFFORMAGatedEnsemble(ALL_SPATIOTEMPORAL_COLS, META_FEATURE_COLS)
    cv_ff_st24 = m_ff_st24.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["epiFFORMA_SpatioTemp24"] = _register_ensemble(
        "epiFFORMA_SpatioTemp24", "SpatioTemp_24", "epiFFORMA_Gated", m_ff_st24, cv_ff_st24,
        f"lam_w={cv_ff_st24['best_lam_w']},lam_c={cv_ff_st24['best_lam_c']}"
    )

    m_ml_st24 = MonotoneLogisticL2(ALL_SPATIOTEMPORAL_COLS, META_FEATURE_COLS)
    cv_ml_st24 = m_ml_st24.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["MonoLogistic_SpatioTemp24"] = _register_ensemble(
        "MonoLogistic_SpatioTemp24", "SpatioTemp_24", "Monotone_Logistic", m_ml_st24, cv_ml_st24,
        f"lam={cv_ml_st24['best_lam']}"
    )

    m_gb_st24 = MonotoneShallowGBDT(ALL_SPATIOTEMPORAL_COLS, GBDT_CONTEXT_COLS)
    cv_gb_st24 = m_gb_st24.fit_cv(df_train, y_tr, strata=reg_tr)
    hold_preds["MonoGBDT_SpatioTemp24"] = _register_ensemble(
        "MonoGBDT_SpatioTemp24", "SpatioTemp_24", "Monotone_GBDT", m_gb_st24, cv_gb_st24,
        f"n_trees={cv_gb_st24['best_n_trees']},depth=2,min_leaf=50"
    )

    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(OUT_DIR / "synthetic_cv_and_holdout_benchmark.csv", index=False)

    # ------------------------------------------------------------------
    # Synthetic Holdout Breakdown by Specific Hard Regime Contrasts
    # ------------------------------------------------------------------
    contrasts = [
        ("All_Holdout_600", lambda d: pd.Series(True, index=d.index)),
        ("Classic_SlowApproach_vs_DeepElim", lambda d: d["regime"].isin(["P1_Slow_Critical_Approach", "P2_Sustained_NearCritical_Plateau", "N1_Deep_Elimination", "N2_Active_Retreat"])),
        ("Sparse_LowVol_<200yr_(P4_vs_N3)", lambda d: d["regime"].isin(["P4_Sparse_Resurgence", "N3_Sparse_Elimination"])),
        ("Cyclical_Saturated_(P3_vs_N6)", lambda d: d["regime"].isin(["P3_Cyclical_Saturated_Resurgence", "N6_Stationary_Endemic_Or_Clusters"])),
        ("Ascertainment_Ramp_Trap_(P1P2_vs_N4)", lambda d: d["regime"].isin(["P1_Slow_Critical_Approach", "P2_Sustained_NearCritical_Plateau", "N4_Confounded_Ascertainment_Ramp"])),
        ("Overdisp_Delay_NPI_(P5_vs_N5)", lambda d: d["regime"].isin(["P5_Noisy_Overdisp_Resurgence", "N5_Confounded_Overdisp_Delay"])),
        ("Spatial_ReCoupling_(P6_vs_N1N6)", lambda d: d["regime"].isin(["P6_Spatial_ReCoupling_Resurgence", "N1_Deep_Elimination", "N6_Stationary_Endemic_Or_Clusters"])),
    ]
    eval_cols_syn = {
        "Naive_Cases": df_hold["ann_mean"].values,
        "csd_ar1_spearman": df_hold["csd_ar1_spearman"].values,
        "csd_multilag_recovery": df_hold["csd_multilag_recovery"].values,
        "info_dfa_alpha": df_hold["info_dfa_alpha"].values,
        "info_fano_log": df_hold["info_fano_log"].values,
        "epi_cori_rt_mean": df_hold["epi_cori_rt_mean"].values,
        "epi_log_growth_rate": df_hold["epi_log_growth_rate"].values,
        "sp_fixed_sync": df_hold["sp_fixed_sync"].values,
        "sp_node_mixed_ar1": df_hold["sp_node_mixed_ar1"].values,
        **hold_preds,
    }
    reg_rows = []
    for c_name, fn in contrasts:
        m = fn(df_hold).values
        yc = y_ho[m]
        row = dict(contrast=c_name, n_pos=int((yc == 1).sum()), n_neg=int((yc == 0).sum()))
        for m_name, arr in eval_cols_syn.items():
            row[m_name] = round(fast_auc(yc, arr[m]), 4)
        reg_rows.append(row)
    df_reg = pd.DataFrame(reg_rows)
    df_reg.to_csv(OUT_DIR / "synthetic_regime_breakdown.csv", index=False)

    print("\n=== Synthetic Holdout Regime Breakdown (Selected Key Models) ===")
    show_cols = [
        "contrast", "csd_ar1_spearman", "info_dfa_alpha", "epi_cori_rt_mean", "sp_node_mixed_ar1",
        "EqualWeight_Temp20", "epiFFORMA_Temp20", "MonoLogistic_Temp20", "MonoGBDT_Temp20",
        "epiFFORMA_SpatioTemp24", "MonoGBDT_SpatioTemp24",
    ]
    print(df_reg[show_cols].to_string(index=False))

    # ------------------------------------------------------------------
    # Dynamic Regime Weights Interpretation Table (epiFFORMA_Temp20 & SpatioTemp24)
    # ------------------------------------------------------------------
    w_rows = []
    for m_label, mdl in [("epiFFORMA_Temp20", m_ff_t20), ("epiFFORMA_SpatioTemp24", m_ff_st24), ("epiFFORMA_Dyn15", m_ff_d15)]:
        W_mat = mdl.predict_weights(df_hold)
        fcols = mdl.feature_cols
        for reg_name, _ in REGIME_SPECS:
            rm = (df_hold["regime"] == reg_name).values
            w_mean = W_mat[rm].mean(axis=0)
            # Family totals
            fam_sums = {}
            for j, fc in enumerate(fcols):
                fam = INDICATOR_FAMILY[fc]
                fam_sums[fam] = fam_sums.get(fam, 0.0) + float(w_mean[j])
            row = dict(model=m_label, regime=reg_name, n=int(rm.sum()))
            for fam_k in ["Classical_CSD", "Info_Nonlinear", "Epi_Surveillance", "Spatial_MultiNode"]:
                row[f"fam_{fam_k}"] = round(fam_sums.get(fam_k, 0.0), 4)
            # Top 3 individual indicators in this regime
            top_idx = np.argsort(w_mean)[::-1][:4]
            row["top_indicators"] = "; ".join(f"{fcols[j]}={w_mean[j]:.3f}" for j in top_idx)
            for j, fc in enumerate(fcols):
                row[f"w_{fc}"] = round(float(w_mean[j]), 4)
            w_rows.append(row)
    df_w = pd.DataFrame(w_rows)
    df_w.to_csv(OUT_DIR / "synthetic_dynamic_weights_by_regime.csv", index=False)

    # Global MonotoneLogistic coefficients
    ml_rows = []
    for m_label, mdl in [("MonoLogistic_Dyn15", m_ml_d15), ("MonoLogistic_Temp20", m_ml_t20), ("MonoLogistic_SpatioTemp24", m_ml_st24)]:
        bsum = max(float(np.sum(mdl.beta_)), 1e-12)
        for fc, b in zip(mdl.feature_cols, mdl.beta_):
            ml_rows.append(dict(
                model=m_label, indicator=fc, family=INDICATOR_FAMILY[fc],
                beta=round(float(b), 4), rel_weight=round(float(b / bsum), 4),
            ))
    pd.DataFrame(ml_rows).to_csv(OUT_DIR / "synthetic_monologistic_weights.csv", index=False)

    # Freeze all trained zero-shot models strictly to disk
    payload = dict(
        models=models,
        metadata=dict(
            n_train=len(df_train),
            n_holdout=len(df_hold),
            base_seed=20261203,
            n_per_regime=250,
            zero_real_data_used=True,
        ),
    )
    with open(OUT_DIR / "frozen_zero_shot_models.pkl", "wb") as f:
        pickle.dump(payload, f)

    print(f"\nSaved frozen_zero_shot_models.pkl and synthetic audit CSVs in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
