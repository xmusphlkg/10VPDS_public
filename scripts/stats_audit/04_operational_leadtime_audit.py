"""
Statistical Robustness Audit — Part (d):
"Early Warning vs Retrospective Diagnosis" — Strictly Zero-Look-Ahead Operational
Lead-Time Quantification and Uncertainty Analysis for Pertussis.

Outputs written strictly to:
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/stats_audit/
    - audit_d1_pertussis_yearly_causal_trajectory.csv
    - audit_d2_operational_leadtime_and_uncertainty.csv
    - audit_d3_false_alarm_and_pre2008_audit.csv
"""

from __future__ import annotations

import importlib.util
import itertools
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
TAB_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/stats_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "critical_transitions/scripts"))
spec8 = importlib.util.spec_from_file_location("mod8", str(ROOT / "critical_transitions/scripts/08_temporal_rigor_verification.py"))
mod8 = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(mod8)


def find_first_alarm(years: np.ndarray, scores: np.ndarray, thresholds: np.ndarray, persist_k: int = 2) -> float:
    """
    Find the first year `t` where `scores >= thresholds` for `persist_k` consecutive calendar years
    (returns the year the alarm is DECLARED: i.e., the k-th consecutive year, when an operator actually knows
    a k-year sustained alarm has occurred! Also returns first-year-of-run separately if needed).
    Here we report the OPERATIONAL DECLARATION YEAR (the year the persist_k condition is completed),
    which is `first_year_of_run + (persist_k - 1)` — strictly zero look-ahead!
    """
    ok = np.isfinite(scores) & np.isfinite(thresholds) & (scores >= thresholds)
    hit_years = years[ok]
    if len(hit_years) == 0:
        return np.nan
    if persist_k == 1:
        return float(hit_years[0])
    # Check consecutive integer years
    run = 1
    for i in range(1, len(hit_years)):
        if hit_years[i] == hit_years[i - 1] + 1:
            run += 1
            if run >= persist_k:
                return float(hit_years[i])  # Operational declaration year (zero look-ahead!)
        else:
            run = 1
    return np.nan


def find_first_alarm_start_of_run(years: np.ndarray, scores: np.ndarray, thresholds: np.ndarray, persist_k: int = 2) -> float:
    """For direct comparison with Module 6/8 convention: returns start year of first k-year consecutive run."""
    decl = find_first_alarm(years, scores, thresholds, persist_k=persist_k)
    return float(decl - (persist_k - 1)) if np.isfinite(decl) else np.nan


def run_audit_d():
    print("=== Statistical Audit Part (d): Zero-Look-Ahead Operational Lead Time & Uncertainty ===")
    rng = np.random.default_rng(20261205)

    conn = sqlite3.connect(DB_PATH)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='national' AND cases_strict IS NOT NULL
          AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, year, month
        """,
        conn,
    )
    conn.close()

    raw_store = {}
    for d in mod8.SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].sort_values(["year", "month"]).reset_index(drop=True)
        raw_store[d] = (sub["cases_strict"].values.astype(float), sub["year"].values.astype(int), sub["month"].values.astype(int))

    # Annual national cases lookup
    ann_cases = df_nat.groupby(["disease", "year"])["cases_strict"].sum().reset_index().rename(columns={"year": "end_year", "cases_strict": "cases_annual_exact"})

    # Verify zero look-ahead on all 3 causal detrenders
    leak_rep = mod8.verify_zero_lookahead(raw_store)
    for det, (da, dr) in leak_rep.items():
        print(f"  Zero-look-ahead check [{det:25s}]: max|dAR1|={da:.2e}, max|dRed|={dr:.2e}")

    df_ct6 = pd.read_csv(TAB_DIR / "ct6_multimodel_surveillance_series.csv")
    series_5yr = mod8.build_detrender_series_dict(raw_store, df_ct6, window_years=5, min_months=48)
    df_5 = mod8.assemble_unified_panel(series_5yr)
    df_5 = df_5.merge(ann_cases, on=["disease", "end_year"], how="left")

    # Add causal_within_gauss EWS-only causal CDF
    df_5 = df_5.merge(
        series_5yr["causal_within_gauss"][["disease", "end_year", "ews_causal_cdf"]].rename(columns={"ews_causal_cdf": "ews_cdf_withingauss"}),
        on=["disease", "end_year"],
        how="left",
    )
    df_5 = df_5.merge(
        series_5yr["causal_within_linear"][["disease", "end_year", "ews_causal_cdf"]].rename(columns={"ews_causal_cdf": "ews_cdf_withinlin"}),
        on=["disease", "end_year"],
        how="left",
    )

    # ------------------------------------------------------------------
    # D1: Pertussis Year-by-Year Causal Trajectory (1990-2025)
    # ------------------------------------------------------------------
    df_pert = df_5[(df_5.disease == "Pertussis") & (df_5.end_year.between(1990, 2025))].sort_values("end_year").copy()
    d1_cols = [
        "end_year", "cases_annual_exact", "ann_mean",
        "ar1_orig", "ar1_withingauss", "ar1_withinlin", "ar1_causal1s",
        "red_orig", "red_withingauss", "red_withinlin",
        "ews_cdf_withingauss", "hybrid_orig", "hybrid_withingauss", "hybrid_withinlin",
        "cori_rt_level", "farrington_z", "tsir_susc_drift",
    ]
    df_d1 = df_pert[d1_cols].copy()
    for c in d1_cols[2:]:
        df_d1[c] = df_d1[c].round(4)
    df_d1.to_csv(OUT_DIR / "audit_d1_pertussis_yearly_causal_trajectory.csv", index=False)

    print("\n--- D1: Pertussis Year-by-Year Strictly Zero-Look-Ahead Trajectory (1995-2024) ---")
    print(df_d1[df_d1.end_year.between(1995, 2024)][["end_year", "cases_annual_exact", "ar1_orig", "ar1_withingauss", "ar1_withinlin", "ar1_causal1s", "hybrid_withingauss", "cori_rt_level", "farrington_z"]].to_string(index=False))

    # ------------------------------------------------------------------
    # D2: Operational Lead Time & Uncertainty (Block-Boot L=5 & Exact Episode-Cluster Boot)
    # ------------------------------------------------------------------
    # Negative calibration pool (strictly pre-2004, outcome_label == 0, matched 1k-10k)
    def neg_ep_label(d):
        return f"{d}_neg"

    neg_pre04_matched = df_5[(df_5.outcome_label == 0) & (df_5.end_year <= 2003) & (df_5.ann_mean.between(1000, 10000))].sort_values(["disease", "end_year"]).reset_index(drop=True)
    neg_pre04_alllow = df_5[(df_5.outcome_label == 0) & (df_5.end_year <= 2003) & (df_5.ann_mean <= 15000)].sort_values(["disease", "end_year"]).reset_index(drop=True)
    neg_pert_self = df_5[(df_5.disease == "Pertussis") & (df_5.end_year.between(1985, 2003))].sort_values("end_year").reset_index(drop=True)
    # Expanding-past matched negatives (includes post-2004 ECM strictly up to year t)
    neg_all_matched = df_5[(df_5.outcome_label == 0) & (df_5.ann_mean.between(1000, 10000))].sort_values(["disease", "end_year"]).reset_index(drop=True)

    print(f"\nCalibration pools: pre04_matched n={len(neg_pre04_matched)} (episodes: {neg_pre04_matched.groupby('disease')['end_year'].count().to_dict()}), pre04_alllow n={len(neg_pre04_alllow)}, pert_self_wP n={len(neg_pert_self)}")

    models_eval = [
        ("Spearman_AR1_CausalWithinGauss", "ar1_withingauss", True),
        ("Spearman_AR1_CausalWithinLin", "ar1_withinlin", True),
        ("Spearman_AR1_CausalOneSided", "ar1_causal1s", True),
        ("Spectral_Reddening_CausalWithinGauss", "red_withingauss", True),
        ("Composite_EWS_CausalWithinGauss", "ews_cdf_withingauss", True),
        ("Hybrid_CausalWithinGauss", "hybrid_withingauss", True),
        ("Hybrid_CausalWithinLin", "hybrid_withinlin", True),
        ("Cori_Renewal_Rt", "cori_rt_level", True),
        ("Farrington_Exceedance_Z", "farrington_z", True),
        ("TSIR_Susceptible_Drift", "tsir_susc_drift", True),
        ("Spearman_AR1_Orig_Retrospective", "ar1_orig", False),
        ("Hybrid_Orig_Retrospective", "hybrid_orig", False),
    ]

    milestones = [
        ("Onset_gt5k_2015", 2015),
        ("ExitBand_gt10k_2017", 2017),
        ("PreCOVID_Peak_2019", 2019),
        ("PostCOVID_MegaPeak_2024", 2024),
    ]

    # Pre-generate bootstrap index sets for pre04_matched (B=2000 CBB L=5; exact 256 episode-cluster combos)
    n_boot = 2000
    ep_groups_m = [g.sort_values("end_year").index.values for _, g in neg_pre04_matched.groupby("disease", sort=True)]
    blocks_L5_m = mod8.build_class_circular_blocks(ep_groups_m, 5)
    n_m = len(neg_pre04_matched)

    cbb_draws_m = []
    for _ in range(n_boot):
        pi, tot = [], 0
        while tot < n_m:
            blk = blocks_L5_m[int(rng.integers(0, len(blocks_L5_m)))]
            pi.append(blk)
            tot += len(blk)
        cbb_draws_m.append(np.concatenate(pi)[:n_m])

    # Exact 4^4 = 256 episode-cluster draws for pre04_matched
    k_ep_m = len(ep_groups_m)
    exact_ep_draws_m = [np.concatenate([ep_groups_m[i] for i in tup]) for tup in itertools.product(range(k_ep_m), repeat=k_ep_m)]

    # CBB L=5 for pre04_alllow
    ep_groups_all = [g.sort_values("end_year").index.values for _, g in neg_pre04_alllow.groupby("disease", sort=True)]
    blocks_L5_all = mod8.build_class_circular_blocks(ep_groups_all, 5)
    n_all = len(neg_pre04_alllow)
    cbb_draws_all = []
    for _ in range(n_boot):
        pi, tot = [], 0
        while tot < n_all:
            blk = blocks_L5_all[int(rng.integers(0, len(blocks_L5_all)))]
            pi.append(blk)
            tot += len(blk)
        cbb_draws_all.append(np.concatenate(pi)[:n_all])

    # Evaluation periods for Pertussis:
    # (A) Monitoring starting 2004 (straddles 2004 NNDRS boundary until 2007!)
    # (B) Monitoring starting 2008 (pure post-2004 NNDRS 5-year windows; also post-aP switch!)
    # (C) Monitoring starting 2009 (strictly after 2008 aP switch!)
    pert_monitors = [
        ("Monitor_From_2004", df_pert[df_pert.end_year.between(2004, 2024)].copy()),
        ("Monitor_From_2008_PureNNDRS", df_pert[df_pert.end_year.between(2008, 2024)].copy()),
    ]

    d2_rows = []
    for cal_name, cal_df, cbb_draws, ep_draws in [
        ("Frozen_Pre2004_Matched_1k_10k", neg_pre04_matched, cbb_draws_m, exact_ep_draws_m),
        ("Frozen_Pre2004_AllLow_<=15k", neg_pre04_alllow, cbb_draws_all, None),
        ("ExpandingPast_Matched_1k_10k_RealTime", None, None, None),
        ("Pertussis_SelfBaseline_wP_1985_2003", neg_pert_self, None, None),
    ]:
        for mon_name, df_mon in pert_monitors:
            # Skip redundant combos for secondary calibration protocols to keep CSV clean
            if cal_name != "Frozen_Pre2004_Matched_1k_10k" and mon_name != "Monitor_From_2008_PureNNDRS" and cal_name != "ExpandingPast_Matched_1k_10k_RealTime":
                continue
            yrs_m = df_mon["end_year"].values.astype(int)

            for fpr_pct in [5, 10, 15, 20]:
                # Keep full FPR grid for primary Frozen_Pre2004_Matched & ExpandingPast; FPR=10% for others
                if cal_name not in ("Frozen_Pre2004_Matched_1k_10k", "ExpandingPast_Matched_1k_10k_RealTime") and fpr_pct != 10:
                    continue
                q_pct = 100.0 - float(fpr_pct)

                for persist_k in [1, 2]:
                    if cal_name != "Frozen_Pre2004_Matched_1k_10k" and persist_k != 2:
                        continue
                    if fpr_pct != 10 and persist_k != 2:
                        continue

                    for m_lbl, col, is_zla in models_eval:
                        sc_mon = df_mon[col].values.astype(float)

                        if cal_name == "ExpandingPast_Matched_1k_10k_RealTime":
                            # Strictly past-only threshold at each year t
                            th_vec = np.empty(len(yrs_m), dtype=float)
                            for i, yr_t in enumerate(yrs_m):
                                ref_v = neg_all_matched[neg_all_matched.end_year <= yr_t][col].dropna().values
                                th_vec[i] = float(np.percentile(ref_v, q_pct)) if len(ref_v) >= 3 else np.nan
                            th_pt = float(th_vec[0])  # initial 2004/2008 threshold
                            th_cbb_lo, th_cbb_hi = np.nan, np.nan
                            decl_yr = find_first_alarm(yrs_m, sc_mon, th_vec, persist_k=persist_k)
                            start_yr = find_first_alarm_start_of_run(yrs_m, sc_mon, th_vec, persist_k=persist_k)
                            boot_decls_cbb = None
                            boot_decls_ep = None
                        else:
                            cal_vals = cal_df[col].values.astype(float)
                            cal_ok = cal_vals[np.isfinite(cal_vals)]
                            th_pt = float(np.percentile(cal_ok, q_pct))
                            th_vec = np.full(len(yrs_m), th_pt, dtype=float)
                            decl_yr = find_first_alarm(yrs_m, sc_mon, th_vec, persist_k=persist_k)
                            start_yr = find_first_alarm_start_of_run(yrs_m, sc_mon, th_vec, persist_k=persist_k)

                            if cbb_draws is not None:
                                b_ths = np.empty(len(cbb_draws), dtype=float)
                                b_decls = np.empty(len(cbb_draws), dtype=float)
                                for b, idx in enumerate(cbb_draws):
                                    bv = cal_vals[idx]
                                    bv = bv[np.isfinite(bv)]
                                    tb = float(np.percentile(bv, q_pct)) if len(bv) >= 3 else np.nan
                                    b_ths[b] = tb
                                    b_decls[b] = find_first_alarm(yrs_m, sc_mon, np.full(len(yrs_m), tb), persist_k=persist_k)
                                th_cbb_lo = float(np.nanpercentile(b_ths, 2.5))
                                th_cbb_hi = float(np.nanpercentile(b_ths, 97.5))
                                boot_decls_cbb = b_decls
                            else:
                                th_cbb_lo, th_cbb_hi, boot_decls_cbb = np.nan, np.nan, None

                            if ep_draws is not None:
                                e_decls = np.empty(len(ep_draws), dtype=float)
                                for b, idx in enumerate(ep_draws):
                                    bv = cal_vals[idx]
                                    bv = bv[np.isfinite(bv)]
                                    tb = float(np.percentile(bv, q_pct)) if len(bv) >= 3 else np.nan
                                    e_decls[b] = find_first_alarm(yrs_m, sc_mon, np.full(len(yrs_m), tb), persist_k=persist_k)
                                boot_decls_ep = e_decls
                            else:
                                boot_decls_ep = None

                        row = dict(
                            calibration=cal_name,
                            monitor_start=mon_name,
                            target_fpr_pct=fpr_pct,
                            persist_k_yr=persist_k,
                            model=m_lbl,
                            strictly_zero_lookahead=is_zla,
                            threshold_point=round(th_pt, 4) if np.isfinite(th_pt) else np.nan,
                            threshold_cbb_ci_lo=round(th_cbb_lo, 4) if np.isfinite(th_cbb_lo) else np.nan,
                            threshold_cbb_ci_hi=round(th_cbb_hi, 4) if np.isfinite(th_cbb_hi) else np.nan,
                            alarm_decl_year=decl_yr,
                            alarm_run_start_year=start_yr,
                            pre_2008_alarm_flag=(np.isfinite(decl_yr) and decl_yr < 2008),
                        )

                        for ms_lbl, ms_yr in milestones:
                            # Operational lead time = milestone_year - operational_declaration_year (0 if never alarmed or alarmed after milestone)
                            lead_pt = float(max(0.0, ms_yr - decl_yr)) if np.isfinite(decl_yr) else 0.0
                            row[f"lead_{ms_lbl}_pt"] = lead_pt
                            if boot_decls_cbb is not None:
                                leads_b = np.where(np.isfinite(boot_decls_cbb), np.maximum(0.0, ms_yr - boot_decls_cbb), 0.0)
                                prob_before = float(np.mean(np.isfinite(boot_decls_cbb) & (boot_decls_cbb < ms_yr)))
                                row[f"lead_{ms_lbl}_cbb_med"] = round(float(np.median(leads_b)), 1)
                                row[f"lead_{ms_lbl}_cbb_ui95"] = f"[{np.percentile(leads_b, 2.5):.1f}, {np.percentile(leads_b, 97.5):.1f}]"
                                row[f"prob_alarm_before_{ms_lbl}_cbb"] = round(prob_before, 3)
                            else:
                                row[f"lead_{ms_lbl}_cbb_med"] = np.nan
                                row[f"lead_{ms_lbl}_cbb_ui95"] = ""
                                row[f"prob_alarm_before_{ms_lbl}_cbb"] = np.nan

                            if boot_decls_ep is not None:
                                leads_e = np.where(np.isfinite(boot_decls_ep), np.maximum(0.0, ms_yr - boot_decls_ep), 0.0)
                                row[f"lead_{ms_lbl}_ep_med"] = round(float(np.median(leads_e)), 1)
                                row[f"lead_{ms_lbl}_ep_ui95"] = f"[{np.percentile(leads_e, 2.5):.1f}, {np.percentile(leads_e, 97.5):.1f}]"
                            else:
                                row[f"lead_{ms_lbl}_ep_med"] = np.nan
                                row[f"lead_{ms_lbl}_ep_ui95"] = ""

                        d2_rows.append(row)

    df_d2 = pd.DataFrame(d2_rows)
    df_d2.to_csv(OUT_DIR / "audit_d2_operational_leadtime_and_uncertainty.csv", index=False)

    print("\n--- D2 Key Summary: Strictly Zero-Look-Ahead Operational Lead Times (FPR=10%, 2-yr sustained declaration) ---")
    for mon_name in ["Monitor_From_2004", "Monitor_From_2008_PureNNDRS"]:
        sub = df_d2[
            (df_d2.calibration == "Frozen_Pre2004_Matched_1k_10k")
            & (df_d2.monitor_start == mon_name)
            & (df_d2.target_fpr_pct == 10)
            & (df_d2.persist_k_yr == 2)
        ]
        print(f"\n[{mon_name} | Frozen Pre-2004 Matched 1k-10k 10% FPR | Operational 2-yr Declaration Year]")
        cols_p = [
            "model", "threshold_point", "alarm_decl_year",
            "lead_Onset_gt5k_2015_pt", "lead_Onset_gt5k_2015_cbb_ui95",
            "lead_PreCOVID_Peak_2019_pt", "lead_PreCOVID_Peak_2019_cbb_ui95", "lead_PreCOVID_Peak_2019_ep_ui95",
            "lead_PostCOVID_MegaPeak_2024_pt", "lead_PostCOVID_MegaPeak_2024_cbb_ui95",
        ]
        print(sub[cols_p].to_string(index=False))

    # ------------------------------------------------------------------
    # D3: Out-of-Sample False Alarm Rate Audit (Post-2004 ECM, Post-2004 JE, Pre-2004 wP-Pertussis)
    # ------------------------------------------------------------------
    d3_rows = []
    controls = [
        ("Post2004_ECM_2004_2019", df_5[(df_5.disease == "ECM") & (df_5.end_year.between(2004, 2019))]),
        ("Post2004_ECM_PureNNDRS_2008_2019", df_5[(df_5.disease == "ECM") & (df_5.end_year.between(2008, 2019))]),
        ("Post2004_JE_2004_2025", df_5[(df_5.disease == "JE") & (df_5.end_year.between(2004, 2025))]),
        ("Pre2004_Pertussis_wP_1990_2003", df_5[(df_5.disease == "Pertussis") & (df_5.end_year.between(1990, 2003))]),
        ("Pertussis_NNDRS_wP_2004_2007_PreAP", df_5[(df_5.disease == "Pertussis") & (df_5.end_year.between(2004, 2007))]),
    ]
    for fpr_pct in [5, 10, 15]:
        q_pct = 100.0 - float(fpr_pct)
        for m_lbl, col, is_zla in models_eval:
            th = float(np.percentile(neg_pre04_matched[col].dropna().values, q_pct))
            for c_lbl, df_c in controls:
                vals_c = df_c[col].values.astype(float)
                yrs_c = df_c["end_year"].values.astype(int)
                ok = np.isfinite(vals_c)
                if ok.sum() == 0:
                    continue
                n_hits = int(np.sum(vals_c[ok] >= th))
                hit_rate = float(n_hits / ok.sum())
                decl2 = find_first_alarm(yrs_c, vals_c, np.full(len(yrs_c), th), persist_k=2)
                d3_rows.append(dict(
                    target_fpr_pct=fpr_pct,
                    model=m_lbl,
                    strictly_zero_lookahead=is_zla,
                    threshold_pre04_matched=round(th, 4),
                    control_series=c_lbl,
                    n_years=int(ok.sum()),
                    n_single_yr_alarms=n_hits,
                    realized_single_yr_fpr=round(hit_rate, 4),
                    any_sustained_2yr_alarm=bool(np.isfinite(decl2)),
                    first_sustained_2yr_decl_yr=decl2,
                ))
    df_d3 = pd.DataFrame(d3_rows)
    df_d3.to_csv(OUT_DIR / "audit_d3_false_alarm_and_pre2008_audit.csv", index=False)

    print("\n--- D3: False Alarm & Pre-2008 (NNDRS-wP) Alarm Audit at Nominal 10% FPR ---")
    sub_d3 = df_d3[(df_d3.target_fpr_pct == 10) & (df_d3.model.isin(["Spearman_AR1_CausalWithinGauss", "Spearman_AR1_CausalWithinLin", "Hybrid_CausalWithinGauss", "Cori_Renewal_Rt", "Farrington_Exceedance_Z", "Spearman_AR1_Orig_Retrospective", "Hybrid_Orig_Retrospective"]))]
    piv_d3 = sub_d3.pivot(index="model", columns="control_series", values="realized_single_yr_fpr")
    print(piv_d3.to_string())


if __name__ == "__main__":
    run_audit_d()
