#!/usr/bin/env python3
"""Prepare exact plotting tables for Fig_External_Validation (Panels a-d)."""

from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path("/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation")
NAT_DIR = BASE / "results/globalid_national"
FIG_DIR = BASE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def compute_roc_curve(y_true: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    mask = np.isfinite(scores)
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    thresh = np.sort(np.unique(s))[::-1]
    fprs = [0.0]
    tprs = [0.0]
    for th in thresh:
        fprs.append(float(np.mean(neg >= th)))
        tprs.append(float(np.mean(pos >= th)))
    fprs.append(1.0)
    tprs.append(1.0)
    return pd.DataFrame({"fpr": fprs, "tpr": tprs})


def main():
    hc = pd.read_csv(NAT_DIR / "ext_val_data_health_check.csv")
    ews = pd.read_csv(NAT_DIR / "ext_val_rolling_ews.csv")
    ep_df = pd.read_csv(BASE / "globalid_episodes_clean.csv")
    ep_res = pd.read_csv(NAT_DIR / "ext_val_episode_kendall_iaaft.csv")
    roc_ref = pd.read_csv(NAT_DIR / "ext_val_roc_auc.csv")
    tr_ref = pd.read_csv(NAT_DIR / "ext_val_china_threshold_transfer.csv")

    # Panel a: 17 national series summary (mean AR1 from segmented_twosided_gauss) + primary episode tau direction
    seg = ews[ews.detrender == "segmented_twosided_gauss"]
    agg = (
        seg.groupby(["country", "disease"])
        .agg(
            n_win=("ar1_spearman", lambda s: int(s.notna().sum())),
            mean_ar1=("ar1_spearman", "mean"),
            med_ar1=("ar1_spearman", "median"),
            first_ar1=("ar1_spearman", lambda s: float(s.dropna().iloc[0]) if s.notna().any() else np.nan),
        )
        .reset_index()
    )

    # Summarize primary episode tau per (country, disease) from segmented_twosided_gauss Spearman_AR1
    ep_seg_ar1 = ep_res[(ep_res.detrender == "segmented_twosided_gauss") & (ep_res.metric == "Spearman_AR1")]
    ep_dir_rows = []
    for (c, d), g in ep_seg_ar1.groupby(["country", "disease"]):
        # Pick the primary (longest or earliest post-aP) episode tau sign for directional marker
        taus = g["obs_tau"].values
        max_abs_idx = int(np.argmax(np.abs(taus)))
        ep_dir_rows.append(
            dict(
                country=c,
                disease=d,
                n_eval_episodes=len(g),
                primary_tau=float(taus[max_abs_idx]),
                tau_direction="Rising (tau > 0)" if taus[max_abs_idx] > 0 else ("Falling (tau < 0)" if taus[max_abs_idx] < 0 else "Flat (tau = 0)"),
            )
        )
    ep_dir_df = pd.DataFrame(ep_dir_rows)

    panel_a = (
        hc[["country", "disease", "year_min", "year_max", "annual_cases_median", "detectability_warning"]]
        .merge(agg, on=["country", "disease"], how="left")
        .merge(ep_dir_df, on=["country", "disease"], how="left")
    )
    panel_a["tau_direction"] = panel_a["tau_direction"].fillna("No evaluable episode")
    panel_a["n_eval_episodes"] = panel_a["n_eval_episodes"].fillna(0).astype(int)
    panel_a.to_csv(FIG_DIR / "fig_ext_panel_a_series.csv", index=False)

    # Panel c: Exact ROC curves for (1) All_Labeled_Windows and (2) Matched_PerCapita_0.07_0.71_per100k
    labeled_parts = []
    for _, ep in ep_df.iterrows():
        if pd.isna(ep.get("outcome_label", np.nan)):
            continue
        lbl = int(ep["outcome_label"])
        if lbl not in (0, 1):
            continue
        m = (
            (ews["country"] == str(ep["country"]).strip())
            & (ews["disease"] == str(ep["disease"]).strip())
            & (ews["end_year"].between(int(ep["start_year"]), int(ep["end_year"])))
        )
        part = ews.loc[m].copy()
        if len(part) == 0:
            continue
        part["episode_id"] = str(ep["episode_id"])
        part["outcome_label"] = lbl
        labeled_parts.append(part)
    df_lab = pd.concat(labeled_parts, ignore_index=True)

    curve_frames = []
    strata_specs = [
        ("All_Labeled_Windows", "All external windows (n = 87 pos, 43 neg)", lambda d: pd.Series(True, index=d.index)),
        ("Matched_PerCapita_0.07_0.71_per100k", "China per-capita band (0.07-0.71/100k; n = 10, 24)", lambda d: d["rate_per_100k"].between(0.07, 0.71)),
    ]
    curve_specs = [
        ("segmented_twosided_gauss", "ar1_spearman", "Spearman_AR1", "Spearman AR(1) (segmented)"),
        ("causal_within_linear", "ar1_spearman", "Spearman_AR1", "Spearman AR(1) (zero-look-ahead)"),
        ("segmented_twosided_gauss", "reddening", "Spectral_Reddening", "Spectral reddening"),
        ("segmented_twosided_gauss", "ann_mean", "Naive_Annual_Cases", "Annual cases"),
    ]

    for s_key, s_lbl, s_fn in strata_specs:
        for det, col, met_key, c_lbl in curve_specs:
            sub = df_lab[(df_lab.detrender == det)].copy()
            sub = sub.loc[s_fn(sub)].dropna(subset=[col])
            rc = compute_roc_curve(sub["outcome_label"].values, sub[col].values)
            ref_auc = float(
                roc_ref[(roc_ref.detrender == det) & (roc_ref.stratum == s_key) & (roc_ref.metric == met_key)]["auc"].iloc[0]
            )
            rc["stratum_key"] = s_key
            rc["stratum_label"] = s_lbl
            rc["curve_label"] = c_lbl
            rc["auc"] = ref_auc
            curve_frames.append(rc)

    pd.concat(curve_frames, ignore_index=True).to_csv(FIG_DIR / "fig_ext_panel_c_roc_curves.csv", index=False)

    # Operating points from China frozen pre-2004 10% FPR threshold transfer (causal_within_linear AR1 >= 0.7252)
    op_rows = []
    for s_key, s_lbl, _ in strata_specs:
        r = tr_ref[
            (tr_ref.detrender == "causal_within_linear")
            & (tr_ref.stratum == s_key)
            & (tr_ref.metric == "Spearman_AR1")
        ].iloc[0]
        op_rows.append(
            dict(
                stratum_key=s_key,
                stratum_label=s_lbl,
                threshold=float(r["china_pre2004_10fpr_threshold"]),
                fpr=round(1.0 - float(r["external_specificity"]), 4),
                tpr=round(float(r["external_sensitivity"]), 4),
                sens_pct=round(float(r["external_sensitivity"]) * 100.0, 1),
                spec_pct=round(float(r["external_specificity"]) * 100.0, 1),
            )
        )
    pd.DataFrame(op_rows).to_csv(FIG_DIR / "fig_ext_panel_c_op_points.csv", index=False)
    print("Prepared figure plotting CSVs in", FIG_DIR)


if __name__ == "__main__":
    main()
