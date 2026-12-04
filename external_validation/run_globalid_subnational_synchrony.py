#!/usr/bin/env python3
"""
Subnational Spatial Synchrony External Validation across 6 GlobalID2 Admin1 Panels:
Australia (8 states), Brazil (27 states), Germany (16 states), Japan (47 prefectures),
Sweden (21 counties), United States (51/56 jurisdictions).

Replicates Modules 3 & 9 rolling 5-year Gaussian-detrended (sigma=12 mo) active-unit and
fixed balanced-panel pairwise synchrony + 1,000-replicate region-network bootstrap P values.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_external_validation import (
    _parse_split_years,
    compute_subnational_spatial_synchrony,
    detrend_segmented_twosided_gauss,
    load_external_surveillance,
)


def region_network_bootstrap_tau_p(
    df_subnat: pd.DataFrame,
    country: str,
    disease: str,
    y0: int,
    y1: int,
    window_years: int = 5,
    sigma_mo: float = 12.0,
    n_boot: int = 1000,
    seed: int = 202612,
) -> dict:
    """Compute rolling synchrony Kendall tau and 1,000-replicate region-network bootstrap two-sided P."""
    g = df_subnat[(df_subnat["country"] == country) & (df_subnat["disease"] == disease)]
    reg_col = "region" if "region" in g.columns else "admin1"
    splits = _parse_split_years(g["split_year"].iloc[0]) if "split_year" in g.columns else []
    piv = g.pivot_table(index=["year", "month"], columns=reg_col, values="cases", aggfunc="sum").sort_index()
    yrs = piv.index.get_level_values(0).values.astype(int)
    mos = piv.index.get_level_values(1).values.astype(int)
    mat = piv.values.astype(float)
    n_units = mat.shape[1]
    if n_units < 4:
        return {}

    resid_mat = np.full_like(mat, np.nan)
    for j in range(n_units):
        col = mat[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 36:
            resid_mat[ok, j] = detrend_segmented_twosided_gauss(
                np.log1p(col[ok]), mos[ok], yrs[ok], sigma_mo=sigma_mo, split_years=splits
            )

    obs_frac = np.mean(np.isfinite(mat), axis=0)
    fixed_idx = np.where(obs_frac >= 0.75)[0]

    # Precompute pairwise correlation matrices per end_year in [y0, y1]
    ey_list = []
    corr_active_mats = []
    corr_fixed_mats = []
    active_flags_list = []
    for ey in range(y0, y1 + 1):
        wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
        if wk.sum() < 48:
            continue
        rm = resid_mat[wk, :]
        act = np.array([(np.isfinite(rm[:, j]).mean() >= 0.75) and (np.nanstd(rm[:, j]) > 1e-9) for j in range(n_units)])
        if act.sum() < 4 and len(fixed_idx) < 4:
            continue
        # Pairwise Pearson correlation matrix (n_units x n_units)
        cm = pd.DataFrame(rm).corr(min_periods=24).values
        ey_list.append(ey)
        corr_active_mats.append(cm)
        active_flags_list.append(act)
        # Fixed balanced panel matrix (faded out -> 0.0)
        if len(fixed_idx) >= 4:
            cf = np.zeros((len(fixed_idx), len(fixed_idx)), dtype=float)
            for ia, ja in enumerate(fixed_idx):
                for ib in range(ia + 1, len(fixed_idx)):
                    jb = fixed_idx[ib]
                    if act[ja] and act[jb] and np.isfinite(cm[ja, jb]):
                        cf[ia, ib] = cf[ib, ia] = cm[ja, jb]
            corr_fixed_mats.append(cf)

    ey_arr = np.array(ey_list, dtype=int)
    if len(ey_arr) < 5:
        return {}

    def _mean_offdiag_sub(mat_list, idx_sel, act_list=None):
        vals = np.empty(len(mat_list), dtype=float)
        k = len(idx_sel)
        iu = np.triu_indices(k, k=1)
        for t, cm in enumerate(mat_list):
            if act_list is not None:
                a_sub = act_list[t][idx_sel]
                sub_m = cm[np.ix_(idx_sel, idx_sel)]
                valid_pair = np.outer(a_sub, a_sub)[iu]
                pv = sub_m[iu][valid_pair]
                vals[t] = float(np.nanmean(pv)) if np.isfinite(pv).any() else np.nan
            else:
                sub_m = cm[np.ix_(idx_sel, idx_sel)]
                vals[t] = float(np.nanmean(sub_m[iu]))
        return vals

    all_idx = np.arange(n_units)
    obs_act = _mean_offdiag_sub(corr_active_mats, all_idx, active_flags_list)
    ok_a = np.isfinite(obs_act)
    tau_act = float(stats.kendalltau(ey_arr[ok_a], obs_act[ok_a])[0]) if ok_a.sum() >= 5 else np.nan

    rng = np.random.default_rng(seed)
    boot_act = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sel = rng.integers(0, n_units, size=n_units)
        vb = _mean_offdiag_sub(corr_active_mats, sel, active_flags_list)
        ob = np.isfinite(vb)
        boot_act[b] = float(stats.kendalltau(ey_arr[ob], vb[ob])[0]) if ob.sum() >= 5 else np.nan
    ba_ok = boot_act[np.isfinite(boot_act)]
    if np.isfinite(tau_act) and len(ba_ok) >= 50:
        # Two-sided bootstrap p-value testing H0: tau = 0 via centered bootstrap distribution
        p_boot_act = float(min(1.0, 2.0 * min(np.mean(ba_ok <= 0.0), np.mean(ba_ok >= 0.0))))
        p_boot_act = float(max(p_boot_act, 1.0 / (len(ba_ok) + 1.0)))
        ci_act_lo, ci_act_hi = float(np.percentile(ba_ok, 2.5)), float(np.percentile(ba_ok, 97.5))
    else:
        p_boot_act, ci_act_lo, ci_act_hi = np.nan, np.nan, np.nan

    tau_fix, p_boot_fix, ci_fix_lo, ci_fix_hi, fix_start, fix_end = (np.nan,) * 6
    if len(fixed_idx) >= 4 and len(corr_fixed_mats) == len(ey_arr):
        f_all = np.arange(len(fixed_idx))
        obs_fix = _mean_offdiag_sub(corr_fixed_mats, f_all, None)
        ok_f = np.isfinite(obs_fix)
        if ok_f.sum() >= 5:
            tau_fix = float(stats.kendalltau(ey_arr[ok_f], obs_fix[ok_f])[0])
            fix_start, fix_end = float(obs_fix[ok_f][0]), float(obs_fix[ok_f][-1])
            boot_fix = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                sel = rng.integers(0, len(fixed_idx), size=len(fixed_idx))
                vb = _mean_offdiag_sub(corr_fixed_mats, sel, None)
                ob = np.isfinite(vb)
                boot_fix[b] = float(stats.kendalltau(ey_arr[ob], vb[ob])[0]) if ob.sum() >= 5 else np.nan
            bf_ok = boot_fix[np.isfinite(boot_fix)]
            p_boot_fix = float(min(1.0, max(2.0 * min(np.mean(bf_ok <= 0.0), np.mean(bf_ok >= 0.0)), 1.0 / (len(bf_ok) + 1.0))))
            ci_fix_lo, ci_fix_hi = float(np.percentile(bf_ok, 2.5)), float(np.percentile(bf_ok, 97.5))

    return dict(
        country=country,
        disease=disease,
        years=f"{ey_arr[0]}-{ey_arr[-1]}",
        n_windows=int(len(ey_arr)),
        n_units_total=n_units,
        n_units_fixed_panel=len(fixed_idx),
        active_sync_start=round(float(obs_act[ok_a][0]), 4) if ok_a.any() else np.nan,
        active_sync_end=round(float(obs_act[ok_a][-1]), 4) if ok_a.any() else np.nan,
        tau_active=round(tau_act, 4) if np.isfinite(tau_act) else np.nan,
        boot_ci_active_lo=round(ci_act_lo, 4) if np.isfinite(ci_act_lo) else np.nan,
        boot_ci_active_hi=round(ci_act_hi, 4) if np.isfinite(ci_act_hi) else np.nan,
        p_boot_active=round(p_boot_act, 4) if np.isfinite(p_boot_act) else np.nan,
        fixed_sync_start=round(fix_start, 4) if np.isfinite(fix_start) else np.nan,
        fixed_sync_end=round(fix_end, 4) if np.isfinite(fix_end) else np.nan,
        tau_fixed=round(tau_fix, 4) if np.isfinite(tau_fix) else np.nan,
        boot_ci_fixed_lo=round(ci_fix_lo, 4) if np.isfinite(ci_fix_lo) else np.nan,
        boot_ci_fixed_hi=round(ci_fix_hi, 4) if np.isfinite(ci_fix_hi) else np.nan,
        p_boot_fixed=round(p_boot_fix, 4) if np.isfinite(p_boot_fix) else np.nan,
    )


def main():
    t0 = time.time()
    sub_dir = SCRIPT_DIR / "input/subnational"
    out_dir = SCRIPT_DIR / "results/globalid_subnational"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202612)

    all_series = []
    trend_rows = []
    # Pre-specified subnational evaluation windows (incl. pre-COVID sensitivity)
    eval_specs = [
        ("australia_admin1_monthly.csv", "Australia", "Pertussis", 2004, 2008),
        ("australia_admin1_monthly.csv", "Australia", "Pertussis", 2013, 2023),
        ("australia_admin1_monthly.csv", "Australia", "Pertussis", 2013, 2019),
        ("australia_admin1_monthly.csv", "Australia", "Measles", 2004, 2015),
        ("germany_admin1_monthly.csv", "Germany", "Measles", 2005, 2020),
        ("germany_admin1_monthly.csv", "Germany", "Pertussis", 2013, 2023),
        ("germany_admin1_monthly.csv", "Germany", "Pertussis", 2013, 2019),
        ("brazil_admin1_monthly.csv", "Brazil", "Pertussis", 2011, 2015),
        ("brazil_admin1_monthly.csv", "Brazil", "Pertussis", 2015, 2025),
        ("japan_admin1_monthly.csv", "Japan", "Measles", 2019, 2025),
        ("japan_admin1_monthly.csv", "Japan", "Pertussis", 2022, 2026),
        ("sweden_admin1_monthly.csv", "Sweden", "Pertussis", 2020, 2026),
        ("united_states_admin1_monthly.csv", "United States", "Pertussis", 2018, 2026),
    ]

    cache = {}
    for f in sorted(sub_dir.glob("*_admin1_monthly.csv")):
        _, df_sub = load_external_surveillance(f, weekly=False)
        cache[f.name] = df_sub
        df_sp = compute_subnational_spatial_synchrony(df_sub, rng, window_years=5, sigma_mo=12.0)
        all_series.append(df_sp)

    df_sp_all = pd.concat(all_series, ignore_index=True)
    df_sp_all.to_csv(out_dir / "ext_val_spatial_synchrony_all6.csv", index=False)

    for fname, c, d, y0, y1 in eval_specs:
        if fname not in cache:
            continue
        res = region_network_bootstrap_tau_p(cache[fname], c, d, y0, y1, n_boot=1000)
        if res:
            res["window_spec"] = f"{c}_{d}_{y0}_{y1}"
            trend_rows.append(res)

    df_tr = pd.DataFrame(trend_rows)
    df_tr.to_csv(out_dir / "ext_val_spatial_synchrony_trends.csv", index=False)
    print(f"Subnational spatial synchrony completed in {time.time() - t0:.1f}s")
    print(df_tr[["window_spec", "n_windows", "n_units_fixed_panel", "active_sync_start", "active_sync_end", "tau_active", "p_boot_active", "tau_fixed", "p_boot_fixed"]].to_string(index=False))


if __name__ == "__main__":
    main()
