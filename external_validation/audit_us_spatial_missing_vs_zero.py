#!/usr/bin/env python3
"""
Methodological Audit A: US Project Tycho Level 1 (1928-2011) Spatial Synchrony
Missingness vs. Explicit Zero-Reporting Sensitivity Analysis.

Audits all 12 US Tycho episodes in Source_Data_Fig6b_US_51State_Spatial.csv:
1. Checks raw Project Tycho Level 1 weekly archive and standardized 51-state monthly
   table for explicit zeros (cases == 0) vs. missing/unreported cells (NaN / \\N).
2. Tabulates observable states, active states, explicit-zero/constant states, missing
   states, and corresponding state-pair counts per rolling 5-year window.
3. Recomputes rolling spatial synchrony (Kendall tau, 1,000-replicate state-network
   bootstrap P, start/end synchrony) under:
   - orig_fixed: original fixed balanced panel (from run_globalid_subnational_synchrony.py)
   - def1_active: active-only panel (>=75% non-missing AND std(resid) > 1e-9)
   - def2a_cont_cohort_active: continuously reporting cohort (>=75% non-missing in EVERY
     rolling window of the episode), active-variance pairs only
   - def2b_cont_cohort_expzero: continuously reporting cohort, assigning r=0 for
     explicit-zero/constant states (std(raw)<=1e-9 or std(resid)<=1e-9)
   - def3_miss_excl_expzero_resid: missing-excluded / explicit-zero-only panel
     (excludes missing <75% states from denominator; r=0 only if std(resid)<=1e-9)
   - def3_miss_excl_expzero_raw: missing-excluded / explicit-zero-only panel
     (excludes missing <75% states from denominator; r=0 if std(raw)<=1e-9 or std(resid)<=1e-9)
"""

from __future__ import annotations

import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_external_validation import (
    _parse_split_years,
    detrend_segmented_twosided_gauss,
    load_external_surveillance,
)

SPECS = [
    ("US_Pertussis_wP_1978_1989", "United States", "Pertussis", 1978, 1989),
    ("US_Pertussis_PostDTaP_1992_2004", "United States", "Pertussis", 1992, 2004),
    ("US_Pertussis_Pre2012_1997_2011", "United States", "Pertussis", 1997, 2011),
    ("US_Pertussis_FullPost78_1978_2011", "United States", "Pertussis", 1978, 2011),
    ("US_Measles_Pre1990_1982_1990", "United States", "Measles", 1982, 1990),
    ("US_Measles_Elim_1980_2000", "United States", "Measles", 1980, 2000),
    ("US_Measles_Post91_Elim_1991_2002", "United States", "Measles", 1991, 2002),
    ("US_Polio_Elim_1958_1968", "United States", "Polio", 1958, 1968),
    ("US_Mumps_Retreat_1974_2002", "United States", "Mumps", 1974, 2002),
    ("US_Rubella_Elim_1972_2002", "United States", "Rubella", 1972, 2002),
    ("US_Smallpox_Erad_1934_1952", "United States", "Smallpox", 1934, 1952),
    ("US_HepA_NegCtrl_1974_2011", "United States", "Hepatitis A", 1974, 2011),
]


def _mean_offdiag_from_mats(mat_list, idx_sel, mask_list=None):
    """Compute mean off-diagonal correlation per window for a bootstrap unit selection."""
    vals = np.full(len(mat_list), np.nan, dtype=float)
    k = len(idx_sel)
    if k < 2:
        return vals
    iu = np.triu_indices(k, k=1)
    for t, cm in enumerate(mat_list):
        sub_m = cm[np.ix_(idx_sel, idx_sel)]
        if mask_list is not None:
            m_sub = mask_list[t][idx_sel]
            valid_pair = np.outer(m_sub, m_sub)[iu]
            pv = sub_m[iu][valid_pair]
        else:
            pv = sub_m[iu]
        if np.isfinite(pv).any():
            vals[t] = float(np.nanmean(pv))
    return vals


def _bootstrap_tau(ey_arr, mat_list, pool_size, mask_list, n_boot, rng):
    """Run state-network bootstrap for Kendall tau and two-sided P."""
    if pool_size < 4 or len(ey_arr) < 5:
        return dict(
            n_valid_win=0,
            sync_start=np.nan,
            sync_end=np.nan,
            tau=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            p_boot=np.nan,
        )
    all_idx = np.arange(pool_size)
    obs = _mean_offdiag_from_mats(mat_list, all_idx, mask_list)
    ok = np.isfinite(obs)
    n_valid = int(ok.sum())
    if n_valid < 5:
        return dict(
            n_valid_win=n_valid,
            sync_start=round(float(obs[ok][0]), 4) if n_valid > 0 else np.nan,
            sync_end=round(float(obs[ok][-1]), 4) if n_valid > 0 else np.nan,
            tau=np.nan,
            ci_lo=np.nan,
            ci_hi=np.nan,
            p_boot=np.nan,
        )
    tau = float(stats.kendalltau(ey_arr[ok], obs[ok])[0])
    s0, s1 = float(obs[ok][0]), float(obs[ok][-1])

    boot_taus = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sel = rng.integers(0, pool_size, size=pool_size)
        vb = _mean_offdiag_from_mats(mat_list, sel, mask_list)
        ob = np.isfinite(vb)
        boot_taus[b] = float(stats.kendalltau(ey_arr[ob], vb[ob])[0]) if ob.sum() >= 5 else np.nan
    b_ok = boot_taus[np.isfinite(boot_taus)]
    if np.isfinite(tau) and len(b_ok) >= 50:
        p_boot = float(min(1.0, max(2.0 * min(np.mean(b_ok <= 0.0), np.mean(b_ok >= 0.0)), 1.0 / (len(b_ok) + 1.0))))
        ci_lo, ci_hi = float(np.percentile(b_ok, 2.5)), float(np.percentile(b_ok, 97.5))
    else:
        p_boot, ci_lo, ci_hi = np.nan, np.nan, np.nan

    return dict(
        n_valid_win=n_valid,
        sync_start=round(s0, 4),
        sync_end=round(s1, 4),
        tau=round(tau, 4) if np.isfinite(tau) else np.nan,
        ci_lo=round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
        ci_hi=round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
        p_boot=round(p_boot, 4) if np.isfinite(p_boot) else np.nan,
    )


def audit_raw_tycho_zip() -> pd.DataFrame:
    """Audit raw Project Tycho Level 1 weekly archive for explicit zeros vs non-numeric/missing."""
    zip_path = SCRIPT_DIR / "input/us/ProjectTycho_Level1_v1.0.0.zip"
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("ProjectTycho_Level1_v1.0.0.csv") as fh:
            df = pd.read_csv(fh, low_memory=False)
    st = df[df["loc_type"] == "STATE"].copy()
    st["cases_num"] = pd.to_numeric(st["cases"], errors="coerce")
    rows = []
    for d, g in st.groupby("disease"):
        c = g["cases_num"]
        rows.append(
            dict(
                raw_disease=d,
                raw_weekly_rows=int(len(g)),
                raw_explicit_zero_rows=int((c == 0).sum()),
                raw_positive_rows=int((c > 0).sum()),
                raw_nonnumeric_nan_rows=int(c.isna().sum()),
                raw_explicit_zero_pct=round(float((c == 0).mean() * 100.0), 2),
                yr_min=int(g["epi_week"].min() // 100),
                yr_max=int(g["epi_week"].max() // 100),
            )
        )
    return pd.DataFrame(rows)


def audit_episode(
    df_sub: pd.DataFrame,
    episode_id: str,
    country: str,
    disease: str,
    y0: int,
    y1: int,
    window_years: int = 5,
    sigma_mo: float = 12.0,
    n_boot: int = 1000,
    seed: int = 202615,
) -> tuple[dict, list[dict]]:
    g = df_sub[(df_sub["country"] == country) & (df_sub["disease"] == disease)]
    reg_col = "region" if "region" in g.columns else "admin1"
    splits = _parse_split_years(g["split_year"].iloc[0]) if "split_year" in g.columns else []
    piv = g.pivot_table(index=["year", "month"], columns=reg_col, values="cases", aggfunc="sum").sort_index()
    yrs = piv.index.get_level_values(0).values.astype(int)
    mos = piv.index.get_level_values(1).values.astype(int)
    mat = piv.values.astype(float)
    n_units = mat.shape[1]

    resid_mat = np.full_like(mat, np.nan)
    for j in range(n_units):
        col = mat[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 36:
            resid_mat[ok, j] = detrend_segmented_twosided_gauss(
                np.log1p(col[ok]), mos[ok], yrs[ok], sigma_mo=sigma_mo, split_years=splits
            )

    obs_frac_full = np.mean(np.isfinite(mat), axis=0)
    fixed_idx = np.where(obs_frac_full >= 0.75)[0]

    ey_list = []
    cm_active_list = []
    act_resid_list = []
    obs_flag_list = []
    cm_orig_fixed_list = []
    cm_miss_excl_resid_list = []
    cm_miss_excl_raw_list = []

    win_rows = []
    for ey in range(y0, y1 + 1):
        wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
        if wk.sum() < 48:
            continue
        raw_w = mat[wk, :]
        rm = resid_mat[wk, :]

        obs_flag = np.isfinite(raw_w).mean(axis=0) >= 0.75
        rm_fin_flag = np.isfinite(rm).mean(axis=0) >= 0.75
        act_resid = np.array([bool(rm_fin_flag[j] and (np.nanstd(rm[:, j]) > 1e-9)) for j in range(n_units)])
        raw_const = np.array([bool(obs_flag[j] and (np.nanstd(raw_w[:, j]) <= 1e-9)) for j in range(n_units)])
        rm_const = np.array([bool(rm_fin_flag[j] and (np.nanstd(rm[:, j]) <= 1e-9)) for j in range(n_units)])
        act_raw = obs_flag & (~raw_const) & act_resid

        if act_resid.sum() < 4 and len(fixed_idx) < 4:
            continue

        cm = pd.DataFrame(rm).corr(min_periods=24).values
        ey_list.append(ey)
        cm_active_list.append(cm)
        act_resid_list.append(act_resid)
        obs_flag_list.append(obs_flag)

        # Original fixed balanced panel (r=0 if either state not active OR missing)
        cf = np.zeros((len(fixed_idx), len(fixed_idx)), dtype=float)
        n_pairs_fix_active = 0
        n_pairs_fix_miss_zero = 0
        n_pairs_fix_expzero_resid = 0
        n_pairs_fix_expzero_raw = 0
        for ia, ja in enumerate(fixed_idx):
            for ib in range(ia + 1, len(fixed_idx)):
                jb = fixed_idx[ib]
                if act_resid[ja] and act_resid[jb] and np.isfinite(cm[ja, jb]):
                    cf[ia, ib] = cf[ib, ia] = cm[ja, jb]
                    n_pairs_fix_active += 1
                else:
                    if (not obs_flag[ja]) or (not obs_flag[jb]):
                        n_pairs_fix_miss_zero += 1
                    elif rm_const[ja] or rm_const[jb]:
                        n_pairs_fix_expzero_resid += 1
                    if obs_flag[ja] and obs_flag[jb] and (raw_const[ja] or raw_const[jb]):
                        n_pairs_fix_expzero_raw += 1
        cm_orig_fixed_list.append(cf)

        # Def 3a: Missing-excluded / explicit-zero-only (resid constant -> 0; missing -> NaN excluded)
        cm_me_resid = np.full((n_units, n_units), np.nan, dtype=float)
        # Def 3b: Missing-excluded / explicit-zero-only (raw constant OR resid constant -> 0; missing -> NaN excluded)
        cm_me_raw = np.full((n_units, n_units), np.nan, dtype=float)
        for ja in range(n_units):
            for jb in range(ja + 1, n_units):
                if obs_flag[ja] and obs_flag[jb]:
                    # resid-based explicit zero
                    if act_resid[ja] and act_resid[jb] and np.isfinite(cm[ja, jb]):
                        cm_me_resid[ja, jb] = cm_me_resid[jb, ja] = cm[ja, jb]
                    elif rm_const[ja] or rm_const[jb]:
                        cm_me_resid[ja, jb] = cm_me_resid[jb, ja] = 0.0
                    # raw-based explicit zero
                    if raw_const[ja] or raw_const[jb] or rm_const[ja] or rm_const[jb]:
                        cm_me_raw[ja, jb] = cm_me_raw[jb, ja] = 0.0
                    elif act_resid[ja] and act_resid[jb] and np.isfinite(cm[ja, jb]):
                        cm_me_raw[ja, jb] = cm_me_raw[jb, ja] = cm[ja, jb]
        cm_miss_excl_resid_list.append(cm_me_resid)
        cm_miss_excl_raw_list.append(cm_me_raw)

        # Per-window synchrony summary
        iu_all = np.triu_indices(n_units, k=1)
        iu_fix = np.triu_indices(len(fixed_idx), k=1)
        valid_act_mask = np.outer(act_resid, act_resid)[iu_all]
        act_vals = cm[iu_all][valid_act_mask]
        sync_act = float(np.nanmean(act_vals)) if np.isfinite(act_vals).any() else np.nan
        sync_fix = float(np.nanmean(cf[iu_fix])) if len(fixed_idx) >= 2 else np.nan
        me_r_vals = cm_me_resid[iu_all]
        sync_me_resid = float(np.nanmean(me_r_vals)) if np.isfinite(me_r_vals).any() else np.nan
        me_raw_vals = cm_me_raw[iu_all]
        sync_me_raw = float(np.nanmean(me_raw_vals)) if np.isfinite(me_raw_vals).any() else np.nan

        n_obs = int(obs_flag.sum())
        n_act = int(act_resid.sum())
        n_pairs_total = n_units * (n_units - 1) // 2
        n_pairs_fix = len(fixed_idx) * (len(fixed_idx) - 1) // 2
        n_pairs_obs = n_obs * (n_obs - 1) // 2
        n_pairs_act = int(np.isfinite(act_vals).sum())

        win_rows.append(
            dict(
                episode_id=episode_id,
                disease=disease,
                end_year=ey,
                n_months_win=int(wk.sum()),
                n_units_total=n_units,
                n_units_orig_fixed=len(fixed_idx),
                frac_cells_pos=round(float((raw_w > 0).mean()), 4),
                frac_cells_explicit_zero=round(float((raw_w == 0).mean()), 4),
                frac_cells_missing=round(float(np.isnan(raw_w).mean()), 4),
                n_states_obs=n_obs,
                n_states_missing=int(n_units - n_obs),
                n_states_active=n_act,
                n_states_obs_const_resid=int(rm_const.sum()),
                n_states_obs_const_raw=int(raw_const.sum()),
                n_pairs_total=n_pairs_total,
                n_pairs_orig_fixed=n_pairs_fix,
                n_pairs_obs=n_pairs_obs,
                n_pairs_active=n_pairs_act,
                n_pairs_fix_active=n_pairs_fix_active,
                n_pairs_fix_filled0_missing=n_pairs_fix_miss_zero,
                n_pairs_fix_filled0_expzero_resid=n_pairs_fix_expzero_resid,
                n_pairs_fix_filled0_expzero_raw=n_pairs_fix_expzero_raw,
                sync_orig_fixed=round(sync_fix, 4) if np.isfinite(sync_fix) else np.nan,
                sync_active=round(sync_act, 4) if np.isfinite(sync_act) else np.nan,
                sync_miss_excl_expzero_resid=round(sync_me_resid, 4) if np.isfinite(sync_me_resid) else np.nan,
                sync_miss_excl_expzero_raw=round(sync_me_raw, 4) if np.isfinite(sync_me_raw) else np.nan,
            )
        )

    ey_arr = np.array(ey_list, dtype=int)
    # Continuously reporting cohort: states with obs_flag == True in EVERY rolling window of [y0, y1]
    obs_stack = np.vstack(obs_flag_list)  # (n_windows, n_units)
    cont_idx = np.where(np.all(obs_stack, axis=0))[0]

    # Add per-window continuously reporting cohort sync
    cm_cont_act_list = []
    act_cont_list = []
    cm_cont_expzero_list = []
    if len(cont_idx) >= 2:
        iu_c = np.triu_indices(len(cont_idx), k=1)
        for t in range(len(ey_arr)):
            c_act = act_resid_list[t][cont_idx]
            sub_cm = cm_active_list[t][np.ix_(cont_idx, cont_idx)]
            sub_ez = cm_miss_excl_raw_list[t][np.ix_(cont_idx, cont_idx)]
            cm_cont_act_list.append(sub_cm)
            act_cont_list.append(c_act)
            cm_cont_expzero_list.append(sub_ez)

            v_ca = sub_cm[iu_c][np.outer(c_act, c_act)[iu_c]]
            v_ce = sub_ez[iu_c]
            win_rows[t]["n_states_cont_cohort"] = int(len(cont_idx))
            win_rows[t]["sync_cont_cohort_active"] = round(float(np.nanmean(v_ca)), 4) if np.isfinite(v_ca).any() else np.nan
            win_rows[t]["sync_cont_cohort_expzero"] = round(float(np.nanmean(v_ce)), 4) if np.isfinite(v_ce).any() else np.nan
    else:
        for t in range(len(ey_arr)):
            win_rows[t]["n_states_cont_cohort"] = int(len(cont_idx))
            win_rows[t]["sync_cont_cohort_active"] = np.nan
            win_rows[t]["sync_cont_cohort_expzero"] = np.nan

    # Run bootstraps (independent RNG seeded deterministically per definition for clean reproducibility)
    res_orig_fixed = _bootstrap_tau(ey_arr, cm_orig_fixed_list, len(fixed_idx), None, n_boot, np.random.default_rng(seed + 1))
    res_active = _bootstrap_tau(ey_arr, cm_active_list, n_units, act_resid_list, n_boot, np.random.default_rng(seed + 2))
    res_cont_act = _bootstrap_tau(ey_arr, cm_cont_act_list, len(cont_idx), act_cont_list, n_boot, np.random.default_rng(seed + 3))
    res_cont_ez = _bootstrap_tau(ey_arr, cm_cont_expzero_list, len(cont_idx), None, n_boot, np.random.default_rng(seed + 4))
    res_me_resid = _bootstrap_tau(ey_arr, cm_miss_excl_resid_list, n_units, obs_flag_list, n_boot, np.random.default_rng(seed + 5))
    res_me_raw = _bootstrap_tau(ey_arr, cm_miss_excl_raw_list, n_units, obs_flag_list, n_boot, np.random.default_rng(seed + 6))

    df_w = pd.DataFrame(win_rows)
    # Episode-level missingness & zero-reporting summary
    ep_row = dict(
        episode_id=episode_id,
        disease=disease,
        years=f"{ey_arr[0]}-{ey_arr[-1]}",
        n_windows=int(len(ey_arr)),
        n_units_total=n_units,
        n_units_orig_fixed=int(len(fixed_idx)),
        n_units_cont_cohort=int(len(cont_idx)),
        obs_states_start=int(df_w["n_states_obs"].iloc[0]),
        obs_states_min=int(df_w["n_states_obs"].min()),
        obs_states_end=int(df_w["n_states_obs"].iloc[-1]),
        obs_pairs_start=int(df_w["n_pairs_obs"].iloc[0]),
        obs_pairs_min=int(df_w["n_pairs_obs"].min()),
        obs_pairs_end=int(df_w["n_pairs_obs"].iloc[-1]),
        frac_zero_start=float(df_w["frac_cells_explicit_zero"].iloc[0]),
        frac_zero_end=float(df_w["frac_cells_explicit_zero"].iloc[-1]),
        frac_miss_start=float(df_w["frac_cells_missing"].iloc[0]),
        frac_miss_end=float(df_w["frac_cells_missing"].iloc[-1]),
        max_states_const_raw=int(df_w["n_states_obs_const_raw"].max()),
        max_states_const_resid=int(df_w["n_states_obs_const_resid"].max()),
        end_fix_pairs_filled0_missing=int(df_w["n_pairs_fix_filled0_missing"].iloc[-1]),
        end_fix_pairs_filled0_expzero_raw=int(df_w["n_pairs_fix_filled0_expzero_raw"].iloc[-1]),
        end_fix_pairs_total=int(df_w["n_pairs_orig_fixed"].iloc[-1]),
    )
    for prefix, r in [
        ("orig_fixed", res_orig_fixed),
        ("def1_active", res_active),
        ("def2a_cont_act", res_cont_act),
        ("def2b_cont_ez", res_cont_ez),
        ("def3a_me_resid", res_me_resid),
        ("def3b_me_raw", res_me_raw),
    ]:
        ep_row[f"{prefix}_nwin"] = r["n_valid_win"]
        ep_row[f"{prefix}_start"] = r["sync_start"]
        ep_row[f"{prefix}_end"] = r["sync_end"]
        ep_row[f"{prefix}_tau"] = r["tau"]
        ep_row[f"{prefix}_p"] = r["p_boot"]

    return ep_row, win_rows


def main():
    t0 = time.time()
    out_dir = SCRIPT_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_raw_audit = audit_raw_tycho_zip()
    df_raw_audit.to_csv(out_dir / "audit_us_tycho_raw_zero_vs_nan.csv", index=False)
    print("=== RAW PROJECT TYCHO LEVEL 1 (STATE-LEVEL WEEKLY) AUDIT ===")
    print(df_raw_audit.to_string(index=False))

    sub_path = SCRIPT_DIR / "input/us/us_tycho_subnational_monthly.csv"
    _, df_sub = load_external_surveillance(sub_path, weekly=False)

    ep_rows = []
    all_win_rows = []
    for label, c, d, y0, y1 in SPECS:
        ep_row, win_rows = audit_episode(df_sub, label, c, d, y0, y1, n_boot=1000, seed=202615)
        ep_rows.append(ep_row)
        all_win_rows.extend(win_rows)

    df_ep = pd.DataFrame(ep_rows)
    df_win = pd.DataFrame(all_win_rows)

    ep_out = out_dir / "audit_us_spatial_missing_vs_zero.csv"
    win_out = out_dir / "audit_us_spatial_per_window_pairs.csv"
    df_ep.to_csv(ep_out, index=False)
    df_win.to_csv(win_out, index=False)

    print(f"\nCompleted in {time.time() - t0:.1f}s")
    print(f"Saved: {ep_out}")
    print(f"Saved: {win_out}")

    cols_cov = [
        "episode_id", "n_units_orig_fixed", "n_units_cont_cohort",
        "obs_states_start", "obs_states_end", "frac_zero_start", "frac_zero_end",
        "frac_miss_start", "frac_miss_end", "max_states_const_raw",
        "end_fix_pairs_filled0_missing", "end_fix_pairs_filled0_expzero_raw", "end_fix_pairs_total",
    ]
    print("\n=== COVERAGE, MISSINGNESS & ZERO-FILLING BREAKDOWN ===")
    print(df_ep[cols_cov].to_string(index=False))

    cols_tau = [
        "episode_id",
        "orig_fixed_tau", "orig_fixed_p",
        "def1_active_tau", "def1_active_p",
        "def2a_cont_act_tau", "def2a_cont_act_p",
        "def2b_cont_ez_tau", "def2b_cont_ez_p",
        "def3a_me_resid_tau", "def3a_me_resid_p",
        "def3b_me_raw_tau", "def3b_me_raw_p",
    ]
    print("\n=== SPATIAL SYNCHRONY SENSITIVITY ACROSS DEFINITIONS ===")
    print(df_ep[cols_tau].to_string(index=False))


if __name__ == "__main__":
    main()
