"""
Statistical Robustness Audit — Part (c):
Additional Sensitivity Analyses for the 2004 NNDRS Electronic Reporting Transition
and the 2008 wP -> aP Pertussis Vaccine Switch.

Covers:
  C1: Segment-pure era diagnostics (1994-2003 pre-NNDRS wP vs 2004-2007 NNDRS wP vs
      2008-2014 NNDRS aP trough vs 2015-2019 NNDRS aP surge) + 1,000-rep thinning nulls
      testing whether Pertussis AR(1) jumped at 2004 NNDRS or after 2008 aP.
  C2: Temporal EWS episode trends (with 500-rep IAAFT surrogates) under:
      - Excluding 2003-2005 (both end_years and any overlapping windows)
      - Strictly post-2004-only data (year >= 2004; W=5yr ey>=2008 and W=3yr ey>=2006)
      - Strictly post-2008-only data (year >= 2008; W=5yr ey>=2012 and W=3yr ey>=2010)
      - No-2004-split vs 2004-split vs dual 2004+2008-split detrending
      - Strictly zero-look-ahead causal_within_gauss and causal_within_linear
  C3: Segmented independent ROC AUC analyses (Pre-2004 only, Post-2004 only,
      Excluding 2003-2005, Non-straddling 2003-2005, Dual 2004+2008 split).
  C4: Spatial synchrony sensitivity strictly inside Pre-2004 (<=2003), Post-2004
      pure windows (>=2008), Excluding 2003-2005 overlap (>=2010), and Pure Post-2008 (>=2012),
      with 1,000-rep province-network bootstrap P-values.

Outputs written strictly to:
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/stats_audit/
    - audit_c1_era_stepchange_diagnostics.csv
    - audit_c2_temporal_2004_2008_sensitivity.csv
    - audit_c3_roc_2004_2008_segmented.csv
    - audit_c4_spatial_2004_2008_sensitivity.csv
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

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

spec9 = importlib.util.spec_from_file_location("mod9", str(ROOT / "critical_transitions/scripts/09_spatial_rigor_verification.py"))
mod9 = importlib.util.module_from_spec(spec9)
spec9.loader.exec_module(mod9)


def detrend_custom_splits(y_log: np.ndarray, months: np.ndarray, years: np.ndarray, split_years: list[int], sigma_mo: float = 18.0) -> np.ndarray:
    """Gaussian detrending with arbitrary regime breakpoints + decadal calendar-month deseasonalization."""
    y = y_log.astype(float).copy()
    trend = np.zeros_like(y)
    bounds = [-10**9] + sorted(split_years) + [10**9]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        m = (years >= b0) & (years < b1)
        if m.sum() > 6:
            trend[m] = ndimage.gaussian_filter1d(y[m], sigma=sigma_mo, mode="nearest")
        elif m.sum() > 0:
            trend[m] = np.mean(y[m])
    resid = y - trend
    dec = (years // 10) * 10
    for d_val in np.unique(dec):
        md = dec == d_val
        for mo in range(1, 13):
            mk = md & (months == mo)
            if mk.sum() >= 2:
                resid[mk] -= np.mean(resid[mk])
    return resid


def detrend_pure_segment(y_log: np.ndarray, months: np.ndarray, sigma_mo: float = 18.0, method: str = "gauss") -> np.ndarray:
    """Detrend and deseasonalize strictly within a contiguous segment (no external data)."""
    y = y_log.astype(float).copy()
    if method == "gauss":
        trend = ndimage.gaussian_filter1d(y, sigma=sigma_mo, mode="nearest") if len(y) > 6 else np.full_like(y, np.mean(y))
        resid = y - trend
    else:
        t = np.arange(len(y), dtype=float)
        sl, ic = np.polyfit(t, y, 1)
        resid = y - (ic + sl * t)
    for mo in range(1, 13):
        mk = months == mo
        if mk.sum() >= 2:
            resid[mk] -= np.mean(resid[mk])
    return resid


def iaaft_p_for_episode(r_sub: np.ndarray, y_sub: np.ndarray, y0: int, y1: int, win_yrs: int, min_mo: int, rng: np.random.Generator, n_surr: int = 500):
    """Exact two-sided IAAFT surrogate test for rolling Kendall tau of AR(1) and spectral reddening."""
    end_years = np.arange(y0, y1 + 1)
    window_slices, ey_valid = [], []
    for ey in end_years:
        wk = np.where((y_sub >= ey - (win_yrs - 1)) & (y_sub <= ey))[0]
        if len(wk) >= min_mo:
            window_slices.append(wk)
            ey_valid.append(ey)
    ey_valid = np.array(ey_valid, dtype=int)
    if len(ey_valid) < 5 or len(r_sub) < min_mo:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, len(ey_valid)

    ar1_obs = np.array([mod8.fast_spearman_ar1(r_sub[sl]) for sl in window_slices])
    red_obs = np.array([mod8.spectral_reddening(r_sub[sl]) for sl in window_slices])
    ok_a = np.isfinite(ar1_obs)
    ok_r = np.isfinite(red_obs)
    if ok_a.sum() < 5:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan, int(ok_a.sum())
    tau_a, p_na = stats.kendalltau(ey_valid[ok_a], ar1_obs[ok_a])
    tau_r, p_nr = stats.kendalltau(ey_valid[ok_r], red_obs[ok_r]) if ok_r.sum() >= 5 else (np.nan, np.nan)

    x_c = r_sub - np.mean(r_sub)
    x_sorted = np.sort(x_c)
    target_amp = np.abs(np.fft.rfft(x_c))
    amp_norm = float(np.linalg.norm(target_amp) + 1e-12)

    null_a = np.empty(n_surr)
    null_r = np.empty(n_surr)
    for s in range(n_surr):
        s_ia, _, _, _ = mod8.generate_iaaft_surrogate(x_c, x_sorted, target_amp, amp_norm, rng, max_iter=200)
        ta, tr = mod8.compute_window_taus_on_series(s_ia, window_slices, ey_valid)
        null_a[s] = ta
        null_r[s] = tr

    p_ia_a = float((np.sum(np.abs(null_a) >= abs(tau_a)) + 1.0) / (n_surr + 1.0))
    p_ia_r = float((np.sum(np.abs(null_r) >= abs(tau_r)) + 1.0) / (n_surr + 1.0)) if np.isfinite(tau_r) else np.nan
    return float(tau_a), float(p_na), p_ia_a, float(tau_r), float(p_nr), p_ia_r, int(ok_a.sum())


def run_audit_c():
    print("=== Statistical Audit Part (c): 2004 NNDRS & 2008 wP->aP Sensitivity Analyses ===")
    rng = np.random.default_rng(20261204)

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

    # ------------------------------------------------------------------
    # C1: Segment-Pure Era Diagnostics & Pertussis 2004-NNDRS vs 2008-aP Step Tests
    # ------------------------------------------------------------------
    eras = [
        ("1994_2003_PreNNDRS_wP", 1994, 2003),
        ("1999_2003_LatePreNNDRS_wP", 1999, 2003),
        ("2004_2007_NNDRS_wP", 2004, 2007),
        ("2008_2014_NNDRS_aP_Trough", 2008, 2014),
        ("2015_2019_NNDRS_aP_PreCOVIDSurge", 2015, 2019),
    ]
    c1_rows = []
    for d in ["Pertussis", "ECM", "Measles", "JE"]:
        vals, yrs, mos = raw_store[d]
        for elbl, y0, y1 in eras:
            m = (yrs >= y0) & (yrs <= y1)
            v, mo = vals[m], mos[m]
            if len(v) < 24:
                continue
            r_g = detrend_pure_segment(np.log1p(v), mo, sigma_mo=18.0, method="gauss")
            r_l = detrend_pure_segment(np.log1p(v), mo, method="linear")
            c1_rows.append(dict(
                analysis="Era_Segment_Pure",
                disease=d,
                era=elbl,
                years=f"{y0}-{y1}",
                n_months=len(v),
                mean_annual_cases=round(float(v.mean() * 12.0), 1),
                log_sd=round(float(np.std(np.log1p(v))), 4),
                zero_months=int(np.sum(v == 0)),
                ar1_spearman_gauss=round(mod8.fast_spearman_ar1(r_g), 4),
                ar1_pearson_gauss=round(float(np.corrcoef(r_g[:-1], r_g[1:])[0, 1]), 4),
                reddening_gauss=round(mod8.spectral_reddening(r_g), 4),
                ar1_spearman_linear=round(mod8.fast_spearman_ar1(r_l), 4),
                reddening_linear=round(mod8.spectral_reddening(r_l), 4),
                thin_null_ar1_med=np.nan,
                thin_null_ar1_ci="",
                p_ar1_above_thin_null=np.nan,
                p_red_above_thin_null=np.nan,
            ))

    # Critical bridge thinning tests for Pertussis:
    # (1) 1994-2003 (Pre-NNDRS wP) thinned to 2004-2007 (NNDRS wP): Did NNDRS alone raise AR(1)?
    # (2) 2004-2007 (NNDRS wP) thinned to 2008-2014 (NNDRS aP): Did aP raise AR(1) WITHIN pure NNDRS?
    # (3) 1994-2003 (Pre-NNDRS wP) thinned to 2008-2014 (NNDRS aP): Baseline reference (pure segment detrend)
    # (4) 1999-2003 (Pre-NNDRS wP, 5yr) thinned to 2004-2007 (NNDRS wP, 4yr)
    vals_p, yrs_p, mos_p = raw_store["Pertussis"]
    bridge_tests = [
        ("Bridge1_PreNNDRS94_03_to_NNDRSwP04_07", 1994, 2003, 2004, 2007),
        ("Bridge2_NNDRSwP04_07_to_NNDRSaP08_14", 2004, 2007, 2008, 2014),
        ("Bridge3_PreNNDRS94_03_to_NNDRSaP08_14", 1994, 2003, 2008, 2014),
        ("Bridge4_PreNNDRS99_03_to_NNDRSwP04_07", 1999, 2003, 2004, 2007),
    ]
    n_sim = 1000
    for lbl, b0, b1, t0, t1 in bridge_tests:
        mb = (yrs_p >= b0) & (yrs_p <= b1)
        mt = (yrs_p >= t0) & (yrs_p <= t1)
        vb, mob = vals_p[mb], mos_p[mb]
        vt, mot = vals_p[mt], mos_p[mt]
        p_thin = float(np.clip(vt.mean() / max(vb.mean(), 1.0), 0.0, 1.0))
        vb_int = np.round(vb).astype(int)
        for meth in ["gauss", "linear"]:
            rt = detrend_pure_segment(np.log1p(vt), mot, sigma_mo=18.0, method=meth)
            obs_a = mod8.fast_spearman_ar1(rt)
            obs_r = mod8.spectral_reddening(rt)
            sim_a, sim_r = np.empty(n_sim), np.empty(n_sim)
            for s in range(n_sim):
                y_s = rng.binomial(vb_int, p_thin)
                rs = detrend_pure_segment(np.log1p(y_s.astype(float)), mob, sigma_mo=18.0, method=meth)
                sim_a[s] = mod8.fast_spearman_ar1(rs)
                sim_r[s] = mod8.spectral_reddening(rs)
            p_a = float((np.sum(sim_a >= obs_a) + 1.0) / (n_sim + 1.0))
            p_r = float((np.sum(sim_r >= obs_r) + 1.0) / (n_sim + 1.0))
            c1_rows.append(dict(
                analysis=f"Thinning_Bridge_{meth}",
                disease="Pertussis",
                era=lbl,
                years=f"{b0}-{b1}->{t0}-{t1}",
                n_months=len(vt),
                mean_annual_cases=round(float(vt.mean() * 12.0), 1),
                log_sd=round(p_thin, 4),
                zero_months=0,
                ar1_spearman_gauss=round(obs_a, 4) if meth == "gauss" else np.nan,
                ar1_pearson_gauss=np.nan,
                reddening_gauss=round(obs_r, 4) if meth == "gauss" else np.nan,
                ar1_spearman_linear=round(obs_a, 4) if meth == "linear" else np.nan,
                reddening_linear=round(obs_r, 4) if meth == "linear" else np.nan,
                thin_null_ar1_med=round(float(np.nanmedian(sim_a)), 4),
                thin_null_ar1_ci=f"[{np.nanpercentile(sim_a, 2.5):.4f}, {np.nanpercentile(sim_a, 97.5):.4f}]",
                p_ar1_above_thin_null=round(p_a, 4),
                p_red_above_thin_null=round(p_r, 4),
            ))

    df_c1 = pd.DataFrame(c1_rows)
    df_c1.to_csv(OUT_DIR / "audit_c1_era_stepchange_diagnostics.csv", index=False)
    print("\n--- C1: Segment-Pure Era Diagnostics & Pertussis 2004-NNDRS vs 2008-aP Bridge Thinning ---")
    print(df_c1[df_c1.disease == "Pertussis"][["analysis", "era", "mean_annual_cases", "ar1_spearman_gauss", "ar1_spearman_linear", "reddening_gauss", "thin_null_ar1_med", "thin_null_ar1_ci", "p_ar1_above_thin_null", "p_red_above_thin_null"]].to_string(index=False))

    # ------------------------------------------------------------------
    # C2: Temporal EWS Episode Trends under 2004/2008 Sensitivity Cuts + IAAFT
    # ------------------------------------------------------------------
    c2_rows = []
    # Configurations of (config_name, disease, y_data_min, y_data_max, drop_years, split_years, win_yrs, min_mo, y0, y1)
    c2_configs = [
        # Pertussis sensitivity
        ("1_Orig_Split2004_W5", "Pertussis", 1950, 2025, [], [2004], 5, 48, 2008, 2019),
        ("2_NoSplit_W5", "Pertussis", 1950, 2025, [], [], 5, 48, 2008, 2019),
        ("3_DualSplit_2004_2008_W5", "Pertussis", 1950, 2025, [], [2004, 2008], 5, 48, 2008, 2019),
        ("4_Post2004Only_W5_2008_2019", "Pertussis", 2004, 2025, [], [], 5, 48, 2008, 2019),
        ("5_Post2004Only_W5_2008_2014_PreSurge", "Pertussis", 2004, 2025, [], [], 5, 48, 2008, 2014),
        ("6_Post2004Only_W5_2010_2019_No0305Ovlp", "Pertussis", 2006, 2025, [], [], 5, 48, 2010, 2019),
        ("7_Post2008Only_PureAP_W5_2012_2019", "Pertussis", 2008, 2025, [], [], 5, 48, 2012, 2019),
        ("8_Post2004Only_W3_2006_2019", "Pertussis", 2004, 2025, [], [], 3, 30, 2006, 2019),
        ("9_Post2004Only_W3_2008_2019", "Pertussis", 2004, 2025, [], [], 3, 30, 2008, 2019),
        ("10_Post2004Only_W3_2008_2014_PreSurge", "Pertussis", 2004, 2025, [], [], 3, 30, 2008, 2014),
        ("11_Post2008Only_PureAP_W3_2010_2019", "Pertussis", 2008, 2025, [], [], 3, 30, 2010, 2019),
        ("12_Post2008Only_PureAP_W3_2010_2014", "Pertussis", 2008, 2025, [], [], 3, 30, 2010, 2014),
        ("13_Excl_2003_2005_FullReem_1999_2019_W5", "Pertussis", 1950, 2025, [2003, 2004, 2005], [2004], 5, 36, 1999, 2019),
        # ECM sensitivity
        ("14_ECM_Pre2004Only_W5_1985_2003", "ECM", 1950, 2003, [], [], 5, 48, 1985, 2003),
        ("15_ECM_Post2004Only_W5_2008_2019", "ECM", 2004, 2025, [], [], 5, 48, 2008, 2019),
        ("16_ECM_Post2004Only_W3_2006_2019", "ECM", 2004, 2025, [], [], 3, 30, 2006, 2019),
        ("17_ECM_Excl_2003_2005_1985_2019_W5", "ECM", 1950, 2025, [2003, 2004, 2005], [2004], 5, 36, 1985, 2019),
        # Measles sensitivity
        ("18_Measles_Pre2004Only_W5_1980_2003", "Measles", 1950, 2003, [], [], 5, 48, 1980, 2003),
        ("19_Measles_Post2004Only_W5_2008_2019", "Measles", 2004, 2025, [], [], 5, 48, 2008, 2019),
        ("20_Measles_Excl_2003_2005_1980_2019_W5", "Measles", 1950, 2025, [2003, 2004, 2005], [2004], 5, 36, 1980, 2019),
        # JE sensitivity
        ("21_JE_Post2004Only_W5_2008_2025", "JE", 2004, 2025, [], [], 5, 48, 2008, 2025),
    ]

    for cfg_name, d, y_lo, y_hi, drop_yrs, splits, wy, min_mo, y0, y1 in c2_configs:
        vals, yrs, mos = raw_store[d]
        keep = (yrs >= y_lo) & (yrs <= y_hi) & (~np.isin(yrs, drop_yrs))
        v, yr, mo = vals[keep], yrs[keep], mos[keep]
        resid = detrend_custom_splits(np.log1p(v), mo, yr, split_years=splits, sigma_mo=18.0)

        # Subset to [y0-(wy-1), y1] for IAAFT
        sub_m = (yr >= y0 - (wy - 1)) & (yr <= y1)
        r_sub, y_sub = resid[sub_m], yr[sub_m]
        tau_a, p_na, p_ia_a, tau_r, p_nr, p_ia_r, n_ey = iaaft_p_for_episode(r_sub, y_sub, y0, y1, wy, min_mo, rng, n_surr=500)

        # Also compute strictly zero-look-ahead within-window linear & gauss Kendall taus on exact same windows
        end_years = np.arange(y0, y1 + 1)
        ar1_zg, ar1_zl, ey_z = [], [], []
        for ey in end_years:
            wk = (yr >= ey - (wy - 1)) & (yr <= ey)
            if wk.sum() >= min_mo:
                rw_g = mod8.detrend_within_window_gauss(np.log1p(v[wk]), mo[wk], yr[wk], sigma_mo=18.0)
                rw_l = mod8.detrend_within_window_linear(np.log1p(v[wk]), mo[wk], yr[wk])
                ar1_zg.append(mod8.fast_spearman_ar1(rw_g))
                ar1_zl.append(mod8.fast_spearman_ar1(rw_l))
                ey_z.append(ey)
        tau_zg = float(stats.kendalltau(ey_z, ar1_zg)[0]) if len(ey_z) >= 5 else np.nan
        tau_zl = float(stats.kendalltau(ey_z, ar1_zl)[0]) if len(ey_z) >= 5 else np.nan

        c2_rows.append(dict(
            config=cfg_name,
            disease=d,
            data_span=f"{y_lo}-{y_hi}",
            dropped_years=",".join(map(str, drop_yrs)) if drop_yrs else "none",
            split_years=",".join(map(str, splits)) if splits else "none",
            window_yr=wy,
            eval_years=f"{y0}-{y1}",
            n_windows=n_ey,
            tau_ar1_gauss=round(tau_a, 4) if np.isfinite(tau_a) else np.nan,
            p_naive_ar1=round(p_na, 5) if np.isfinite(p_na) else np.nan,
            p_iaaft_ar1=round(p_ia_a, 4) if np.isfinite(p_ia_a) else np.nan,
            tau_red_gauss=round(tau_r, 4) if np.isfinite(tau_r) else np.nan,
            p_iaaft_red=round(p_ia_r, 4) if np.isfinite(p_ia_r) else np.nan,
            tau_ar1_causal_within_gauss=round(tau_zg, 4) if np.isfinite(tau_zg) else np.nan,
            tau_ar1_causal_within_lin=round(tau_zl, 4) if np.isfinite(tau_zl) else np.nan,
        ))

    df_c2 = pd.DataFrame(c2_rows)
    df_c2.to_csv(OUT_DIR / "audit_c2_temporal_2004_2008_sensitivity.csv", index=False)
    print("\n--- C2: Temporal EWS Episode Trends under 2004/2008 Sensitivity Cuts (IAAFT n=500) ---")
    print(df_c2[["config", "n_windows", "tau_ar1_gauss", "p_iaaft_ar1", "tau_red_gauss", "p_iaaft_red", "tau_ar1_causal_within_gauss", "tau_ar1_causal_within_lin"]].to_string(index=False))

    # ------------------------------------------------------------------
    # C3: Segmented Independent ROC AUC Tests (2004 / 2008 / Excl 2003-2005)
    # ------------------------------------------------------------------
    def build_panel_for_spec(y_min: int, y_max: int, drop_yrs: list[int], splits: list[int], win_yrs: int, min_mo: int) -> pd.DataFrame:
        rows = []
        for d in mod8.SIX_PATHOGENS:
            vals, yrs, mos = raw_store[d]
            keep = (yrs >= y_min) & (yrs <= y_max) & (~np.isin(yrs, drop_yrs))
            v, yr, mo = vals[keep], yrs[keep], mos[keep]
            r_seg = detrend_custom_splits(np.log1p(v), mo, yr, split_years=splits, sigma_mo=18.0)
            for ey in range(max(1955, y_min + win_yrs - 1), min(2025, y_max) + 1):
                wk = (yr >= ey - (win_yrs - 1)) & (yr <= ey)
                if wk.sum() < min_mo:
                    continue
                vw = v[wk]
                ann_mean = float(vw.sum() / (len(vw) / 12.0))
                if ann_mean < 1.0:
                    continue
                rw_seg = r_seg[wk]
                rw_zg = mod8.detrend_within_window_gauss(np.log1p(vw), mo[wk], yr[wk], sigma_mo=18.0)
                rw_zl = mod8.detrend_within_window_linear(np.log1p(vw), mo[wk], yr[wk])
                rows.append(dict(
                    disease=d,
                    end_year=ey,
                    ann_mean=ann_mean,
                    outcome_label=mod8.label_outcome_standard(d, ey),
                    ar1_seg=mod8.fast_spearman_ar1(rw_seg),
                    red_seg=mod8.spectral_reddening(rw_seg),
                    ar1_zg=mod8.fast_spearman_ar1(rw_zg),
                    red_zg=mod8.spectral_reddening(rw_zg),
                    ar1_zl=mod8.fast_spearman_ar1(rw_zl),
                ))
        return pd.DataFrame(rows)

    p_base = build_panel_for_spec(1950, 2025, [], [2004], 5, 48)
    p_nosplit = build_panel_for_spec(1950, 2025, [], [], 5, 48)
    p_dualsplit = build_panel_for_spec(1950, 2025, [], [2004, 2008], 5, 48)
    p_pre04 = build_panel_for_spec(1950, 2003, [], [], 5, 48)
    p_post04_w5 = build_panel_for_spec(2004, 2025, [], [], 5, 48)
    p_post04_w3 = build_panel_for_spec(2004, 2025, [], [], 3, 30)
    p_post08_w3 = build_panel_for_spec(2008, 2025, [], [], 3, 30)

    roc_specs = [
        ("1_Full_Baseline_Split2004", p_base),
        ("2_No2004Split", p_nosplit),
        ("3_DualSplit_2004_2008", p_dualsplit),
        ("4_Drop_EndYears_2003_2005", p_base[~p_base.end_year.isin([2003, 2004, 2005])]),
        ("5_Drop_AllWindows_Touching_2003_2005_(ey2003_2009)", p_base[~p_base.end_year.between(2003, 2009)]),
        ("6_Pre2004_Only_(yr<=2003)", p_pre04),
        ("7_Post2004_Only_PureNNDRS_W5_(ey>=2008)", p_post04_w5),
        ("8_Post2004_Only_PureNNDRS_W3_(ey>=2006)", p_post04_w3),
        ("9_Post2008_Only_PureAP_W3_(ey>=2010)", p_post08_w3),
    ]

    c3_rows = []
    for sp_lbl, df_p in roc_specs:
        for st_lbl, df_s in mod8.get_benchmark_strata(df_p):
            y = df_s["outcome_label"].values
            n_p, n_n = int((y == 1).sum()), int((y == 0).sum())
            for m_lbl, col in [
                ("Naive_Annual_Cases", "ann_mean"),
                ("Spearman_AR1_Seg", "ar1_seg"),
                ("Spectral_Reddening_Seg", "red_seg"),
                ("Spearman_AR1_CausalWithinGauss", "ar1_zg"),
                ("Spearman_AR1_CausalWithinLin", "ar1_zl"),
            ]:
                if n_p >= 2 and n_n >= 2:
                    auc, p_mw, tpr10, _, _ = mod8.exact_auc_mw(y, df_s[col].values)
                    lo, hi = mod8.stratified_boot_auc_ci(y, df_s[col].values, rng, n_boot=1000)
                else:
                    auc, p_mw, tpr10, lo, hi = np.nan, np.nan, np.nan, np.nan, np.nan
                c3_rows.append(dict(
                    sensitivity_spec=sp_lbl,
                    stratum=st_lbl,
                    n_pos=n_p,
                    n_neg=n_n,
                    predictor=m_lbl,
                    auc=round(auc, 4) if np.isfinite(auc) else np.nan,
                    ci_lo=round(lo, 4) if np.isfinite(lo) else np.nan,
                    ci_hi=round(hi, 4) if np.isfinite(hi) else np.nan,
                    p_mw=round(p_mw, 5) if np.isfinite(p_mw) else np.nan,
                ))

    df_c3 = pd.DataFrame(c3_rows)
    df_c3.to_csv(OUT_DIR / "audit_c3_roc_2004_2008_segmented.csv", index=False)
    print("\n--- C3: ROC AUC under 2004/2008 Sensitivity Cuts (Matched_Volume_1k_10k & All_Suppression_<=15k) ---")
    for st in ["All_Suppression_<=15k", "Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"]:
        sub = df_c3[(df_c3.stratum == st) & (df_c3.predictor.isin(["Naive_Annual_Cases", "Spearman_AR1_Seg", "Spearman_AR1_CausalWithinGauss", "Spearman_AR1_CausalWithinLin"]))]
        piv = sub.pivot(index=["sensitivity_spec", "n_pos", "n_neg"], columns="predictor", values="auc")
        print(f"\n[{st}]")
        print(piv[["Naive_Annual_Cases", "Spearman_AR1_Seg", "Spearman_AR1_CausalWithinGauss", "Spearman_AR1_CausalWithinLin"]].to_string())

    # ------------------------------------------------------------------
    # C4: Spatial Synchrony 2004/2008 Sensitivity (using Module 9's exact rolling engine + province bootstrap)
    # ------------------------------------------------------------------
    print("\n--- C4: Spatial Synchrony 2004/2008 Sensitivity (Province-Network Bootstrap B=1,000) ---")
    conn = sqlite3.connect(DB_PATH)
    df_prov_m = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='province' AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
          AND year BETWEEN 1980 AND 2025
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    df_dim_p = pd.read_sql_query("SELECT adcode FROM dim_province ORDER BY adcode", conn)
    conn.close()

    universe_adcodes = sorted(df_dim_p["adcode"].astype(str).unique().tolist())
    fixed_27 = [a for a in universe_adcodes if a not in mod9.SPLIT_PROVINCES]
    all_yms = [y * 100 + m for y in range(1980, 2026) for m in range(1, 13)]

    sp_c4_configs = [
        ("Pertussis_Pre2004_wP_1984_2003", "Pertussis", 1984, 2003, fixed_27),
        ("Pertussis_Orig_2004_2019", "Pertussis", 2004, 2019, universe_adcodes),
        ("Pertussis_PurePost2004_2008_2019", "Pertussis", 2008, 2019, universe_adcodes),
        ("Pertussis_No0305Overlap_2010_2019", "Pertussis", 2010, 2019, universe_adcodes),
        ("Pertussis_PurePost2008_aP_2012_2019", "Pertussis", 2012, 2019, universe_adcodes),
        ("Pertussis_PurePost2004_2008_2025", "Pertussis", 2008, 2025, universe_adcodes),
        ("Pertussis_PurePost2008_aP_2012_2025", "Pertussis", 2012, 2025, universe_adcodes),
        ("ECM_Pre2004_Only_1985_2003", "ECM", 1985, 2003, fixed_27),
        ("Measles_Pre2004_Only_1984_2003", "Measles", 1984, 2003, fixed_27),
        ("Measles_PurePost2004_2008_2019", "Measles", 2008, 2019, universe_adcodes),
        ("JE_Pre2004_Only_1990_2003", "JE", 1990, 2003, fixed_27),
        ("JE_PurePost2004_2008_2025", "JE", 2008, 2025, universe_adcodes),
    ]

    # Cache window matrices per disease
    win_cache = {}
    for d in ["Pertussis", "ECM", "Measles", "JE"]:
        sub_d = df_prov_m[df_prov_m.disease == d].copy()
        sub_d["ym"] = sub_d["year"] * 100 + sub_d["month"]
        piv = sub_d.pivot(index="ym", columns="adcode", values="cases_strict").sort_index()
        win_cache[d] = piv

    c4_rows = []
    n_boot_sp = 1000
    for ep_lbl, d, y0, y1, fp_codes in sp_c4_configs:
        piv = win_cache[d]
        ey_list = list(range(y0, y1 + 1))
        wmats = {}
        for ey in ey_list:
            wmats[ey] = mod9.extract_window_matrices(piv, all_yms, ey, universe_adcodes, fp_codes, sigma_mo=12.0)

        for def_key, mat_key, val_key, pool_codes in [
            ("active_sigma12", "act_cmat", "act_valid", universe_adcodes),
            ("fixed_panel_zero0", "fix_cmat", "fix_valid", fp_codes),
        ]:
            # Compute observed rolling synchrony series
            sync_vals = []
            valid_eys = []
            for ey in ey_list:
                cm = wmats[ey][mat_key]
                vm = wmats[ey][val_key]
                iu = np.triu_indices_from(vm, k=1)
                ok_p = vm[iu] & np.isfinite(cm[iu])
                if ok_p.sum() >= 10:
                    sync_vals.append(float(np.mean(cm[iu][ok_p])))
                    valid_eys.append(ey)
            if len(valid_eys) < 5:
                continue
            ey_arr = np.array(valid_eys, dtype=float)
            s_arr = np.array(sync_vals, dtype=float)
            tau_obs, p_naive = mod9.fast_kendall_tau(ey_arr, s_arr)

            # Province-level network bootstrap (resample provinces with replacement, excluding self-pairs)
            code_to_idx = {a: i for i, a in enumerate(universe_adcodes)}
            pool_idx = np.array([code_to_idx[a] for a in pool_codes], dtype=int)
            m_pool = len(pool_idx)
            # Extract submatrices for valid_eys
            cm_stack = np.array([wmats[ey][mat_key][np.ix_(pool_idx, pool_idx)] for ey in valid_eys])
            vm_stack = np.array([wmats[ey][val_key][np.ix_(pool_idx, pool_idx)] for ey in valid_eys])
            # Zero out NaNs where invalid for fast weighted sums
            cm_zero = np.where(vm_stack & np.isfinite(cm_stack), cm_stack, 0.0)
            vm_float = (vm_stack & np.isfinite(cm_stack)).astype(float)

            boot_taus = np.full(n_boot_sp, np.nan)
            for b in range(n_boot_sp):
                draw = rng.integers(0, m_pool, size=m_pool)
                # Count multiplicity w_i of each province in bootstrap draw
                w = np.bincount(draw, minlength=m_pool).astype(float)
                # Pairwise weight matrix W_ij = w_i * w_j for i != j (excludes self-pairs)
                W = np.outer(w, w)
                np.fill_diagonal(W, 0.0)
                num = np.einsum("tij,ij->t", cm_zero, W)
                den = np.einsum("tij,ij->t", vm_float, W)
                ok_t = den >= 20.0
                if ok_t.sum() >= 5:
                    sb = num[ok_t] / den[ok_t]
                    boot_taus[b] = float(stats.kendalltau(ey_arr[ok_t], sb)[0])

            bt_ok = boot_taus[np.isfinite(boot_taus)]
            ci_lo = float(np.percentile(bt_ok, 2.5))
            ci_hi = float(np.percentile(bt_ok, 97.5))
            if tau_obs >= 0:
                p_boot = float(min(1.0, 2.0 * (np.sum(bt_ok <= 0.0) + 1.0) / (len(bt_ok) + 1.0)))
            else:
                p_boot = float(min(1.0, 2.0 * (np.sum(bt_ok >= 0.0) + 1.0) / (len(bt_ok) + 1.0)))

            c4_rows.append(dict(
                episode=ep_lbl,
                disease=d,
                definition=def_key,
                years=f"{valid_eys[0]}-{valid_eys[-1]}",
                n_yrs=len(valid_eys),
                sync_start=round(float(s_arr[0]), 4),
                sync_end=round(float(s_arr[-1]), 4),
                tau_sync=round(tau_obs, 4),
                boot_ci_lo=round(ci_lo, 4),
                boot_ci_hi=round(ci_hi, 4),
                p_boot_tau=round(p_boot, 4),
                p_naive_tau=round(p_naive, 5),
            ))

    df_c4 = pd.DataFrame(c4_rows)
    df_c4.to_csv(OUT_DIR / "audit_c4_spatial_2004_2008_sensitivity.csv", index=False)
    print(df_c4[["episode", "definition", "n_yrs", "sync_start", "sync_end", "tau_sync", "boot_ci_lo", "boot_ci_hi", "p_boot_tau"]].to_string(index=False))


if __name__ == "__main__":
    run_audit_c()
