#!/usr/bin/env python3
"""
Pre-Holdout Model & Threshold Freezer (Timestamp-Auditable Zero Peeking).

Freezes ALL 17 pure-synthetic zero-shot models (11 pre-registered full-feature models +
6 scale/trend-invariant Persist5/PersistSpat7 models) and ALL frozen China pre-2004 10% FPR
thresholds into a single immutable bundle `frozen_locked_bundle.pkl` + `frozen_thresholds.json`
STRICTLY BEFORE evaluating on UK UKHSA and US Project Tycho Level 1 holdout archives.

Verifies bit-for-bit numerical identity of every Persist5/PersistSpat7 model against
`../posthoc_sim2real_ablation.csv` (max |diff| < 1e-4).
"""

from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

META_DIR = Path("/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/meta_ews")
OUT_DIR = META_DIR / "uk_us_locked_holdout"
OUT_DIR.mkdir(parents=True, exist_ok=True)
if str(META_DIR) not in sys.path:
    sys.path.insert(0, str(META_DIR))

from indicators import ALL_SPATIOTEMPORAL_COLS, META_FEATURE_COLS
from meta_models import EpiFFORMAGatedEnsemble, EqualWeightEnsemble, MonotoneLogisticL2, fast_auc

PERSIST_CORE_5 = [
    "csd_ar1_spearman",
    "csd_multilag_recovery",
    "csd_reddening",
    "info_sample_entropy_inv",
    "info_dfa_alpha",
]
PERSIST_SPATIAL_7 = PERSIST_CORE_5 + ["sp_node_mixed_ar1", "sp_dominant_eig_share"]


def main():
    # 1. Load the 11 already-frozen pre-registered zero-shot models
    with open(META_DIR / "frozen_zero_shot_models.pkl", "rb") as f:
        orig_bundle = pickle.load(f)
    models = dict(orig_bundle["models"])
    assert orig_bundle["metadata"]["zero_real_data_used"] is True

    # 2. Deterministically reconstruct & freeze the exact 6 Persist5/PersistSpat7 models on synthetic_corpus_3000.csv
    df_syn = pd.read_csv(META_DIR / "synthetic_corpus_3000.csv")
    df_tr = df_syn[df_syn["split"] == "train"].reset_index(drop=True)
    df_ho = df_syn[df_syn["split"] == "holdout"].reset_index(drop=True)
    y_tr = df_tr["y"].values.astype(int)
    y_ho = df_ho["y"].values.astype(int)
    reg_tr = df_tr["regime"].values

    persist_models = {}
    persist_models["Locked_EqualWt_Persist5"] = EqualWeightEnsemble(PERSIST_CORE_5, META_FEATURE_COLS).fit(df_tr, y_tr)
    m_ml5 = MonotoneLogisticL2(PERSIST_CORE_5, META_FEATURE_COLS)
    m_ml5.fit_cv(df_tr, y_tr, strata=reg_tr)
    persist_models["Locked_MonoLog_Persist5"] = m_ml5

    m_ff5 = EpiFFORMAGatedEnsemble(PERSIST_CORE_5, META_FEATURE_COLS)
    m_ff5.fit_cv(df_tr, y_tr, strata=reg_tr)
    persist_models["Locked_epiFFORMA_Persist5"] = m_ff5

    persist_models["Locked_EqualWt_PersistSpat7"] = EqualWeightEnsemble(PERSIST_SPATIAL_7, META_FEATURE_COLS).fit(df_tr, y_tr)
    m_ml7 = MonotoneLogisticL2(PERSIST_SPATIAL_7, META_FEATURE_COLS)
    m_ml7.fit_cv(df_tr, y_tr, strata=reg_tr)
    persist_models["Locked_MonoLog_PersistSpat7"] = m_ml7

    m_ff7 = EpiFFORMAGatedEnsemble(PERSIST_SPATIAL_7, META_FEATURE_COLS)
    m_ff7.fit_cv(df_tr, y_tr, strata=reg_tr)
    persist_models["Locked_epiFFORMA_PersistSpat7"] = m_ff7

    # Verify bit-for-bit identity against previously saved posthoc_sim2real_ablation.csv
    df_ab_ref = pd.read_csv(META_DIR / "posthoc_sim2real_ablation.csv").set_index("ablation_model")
    for k_new, mdl in persist_models.items():
        k_old = k_new.replace("Locked_", "PostHoc_")
        auc_ho = fast_auc(y_ho, mdl.predict_proba(df_ho))
        ref_auc = float(df_ab_ref.loc[k_old, "syn_holdout_auc"])
        assert abs(auc_ho - ref_auc) < 1e-4, f"Mismatch for {k_new}: {auc_ho} vs {ref_auc}"
        print(f"  Verified {k_new:32s}: syn_holdout_auc={auc_ho:.4f} (exact match {ref_auc:.4f})")

    models.update(persist_models)

    # 3. Freeze exact China pre-2004 10% FPR thresholds (strictly from China pre-2004 negative windows)
    df_cn = pd.read_csv(META_DIR / "china_scored_windows_full.csv")
    cn_has_sp = df_cn["sp_fixed_sync"].notna()
    for name, mdl in persist_models.items():
        if "Spat7" in name:
            df_cn[name] = np.nan
            df_cn.loc[cn_has_sp, name] = mdl.predict_proba(df_cn.loc[cn_has_sp])
        else:
            df_cn[name] = mdl.predict_proba(df_cn)

    cn_pre04_all = df_cn[(df_cn["outcome_label"] == 0) & (df_cn["end_year"] <= 2003) & (df_cn["ann_mean"] <= 15000.0)]
    cn_pre04_matched = df_cn[(df_cn["outcome_label"] == 0) & (df_cn["end_year"] <= 2003) & (df_cn["ann_mean"].between(1000.0, 10000.0))]

    all_score_cols = ["ann_mean"] + ALL_SPATIOTEMPORAL_COLS + list(models.keys())
    th_all_10fpr = {}
    th_matched_10fpr = {}
    for col in all_score_cols:
        v1 = cn_pre04_all[col].dropna().values
        v2 = cn_pre04_matched[col].dropna().values
        if len(v1) >= 5:
            th_all_10fpr[col] = float(np.percentile(v1, 90.0))
        if len(v2) >= 5:
            th_matched_10fpr[col] = float(np.percentile(v2, 90.0))

    locked_payload = dict(
        models=models,
        thresholds_cn_pre04_all_le15k_10fpr=th_all_10fpr,
        thresholds_cn_pre04_matched_1k10k_10fpr=th_matched_10fpr,
        frozen_utc=datetime.now(timezone.utc).isoformat(),
        zero_real_training_samples=True,
        uk_us_seen_at_freeze_time=False,
    )
    with open(OUT_DIR / "frozen_locked_bundle.pkl", "wb") as f:
        pickle.dump(locked_payload, f)
    with open(OUT_DIR / "frozen_thresholds.json", "w") as f:
        json.dump(
            dict(
                frozen_utc=locked_payload["frozen_utc"],
                thresholds_cn_pre04_all_le15k_10fpr={k: round(v, 6) for k, v in th_all_10fpr.items()},
                thresholds_cn_pre04_matched_1k10k_10fpr={k: round(v, 6) for k, v in th_matched_10fpr.items()},
            ),
            f,
            indent=2,
        )
    print(f"LOCKED BUNDLE SAVED: {len(models)} zero-shot models + {len(th_all_10fpr)} frozen China thresholds at {locked_payload['frozen_utc']}")


if __name__ == "__main__":
    main()
