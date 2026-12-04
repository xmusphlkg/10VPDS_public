"""
Module 9: Spatial Synchrony & 2020-2025 Perturbation Rigor Verification Suite

Comprehensive statistical verification for Nature Communications revision:
1. Audit of sigma=12 vs sigma=18 and Alternative Spatial Synchrony Definitions (1984-2025):
   - active_sigma12 (exact 03_46yr_spatial_ews_and_shocks.py baseline)
   - active_sigma18 (sigma=18 concordance check)
   - active_ge12nz_sigma12 & active_ge12nz_sigma18 (>=12 non-zero months threshold)
   - fixed_panel_zero0 (fixed balanced mainland panel; verified 2010-2017 PHSDC structural
     zeros filled; faded-out zero-variance provinces retained with pairwise r=0.0)
   - volume_weighted (active pairs weighted by sqrt(mean_cases_i * mean_cases_j))
   Outputs: ct9_spatial_definitions_sensitivity.csv, ct9_spatial_rolling_3defs.csv

2. Spatial Dependence & Autocorrelation-Adjusted Significance for 46-Year Spatial Synchrony:
   - Province-level dyadic network bootstrap (B=1,000, resampling provinces with replacement,
     excluding self-pairs) for start, end, delta, and episode Kendall tau 95% CIs & P-values
   - Circular-shift spatial null models (n=500): within-window arbitrary residual shift +
     episode-span year-aligned raw series shift preserving seasonality & temporal autocorrelation
   - Temporal IAAFT (Schreiber & Schmitz 1996, n=500, max_iter=200) & FT phase-randomized
     surrogates on rolling synchrony series + non-overlapping 5-year block trend check (all 5 offsets)
   - Distance-stratified verification (<900 km, 900-1,600 km, >1,600 km) with province-block
     bootstrap 95% CIs
   Outputs: ct9_spatial_network_bootstrap_and_nulls.csv, ct9_spatial_distance_stratified.csv

3. Expanded Multi-Pathogen Negative-Control & Robustness Audit for 2020-2025 OxCGRT Regressions:
   - All 8 available pathogens: Measles, Rubella, Mumps, Pertussis, ECM, Hepatitis A (acute
     fecal-oral), JE (vector-borne), Hepatitis B (chronic surveillance control)
   - Specifications: original spec3 replication, 2015-2019 baseline covariates (incidence,
     log pop, urbanization, OD inflow share), pre-shock 2015-2019 linear trend adjustment +
     placebo balance check, alternative exposures (school_closing, high_str_days >= 70, str_2022)
   - HC3 heteroskedasticity-consistent SEs, Freedman-Lane 2,000-permutation P-values, and
     leave-one-province-out jackknife ranges (explicitly tracking Shanghai, Xinjiang, Tibet, Yunnan)
   Output: ct9_oxcgrt_hysteresis_robustness.csv

4. Expanded Pertussis 2023-2025 Wavefront Multivariable, Permutation & Spatial Autocorrelation Audit:
   - Joint multivariable OLS (longitude/dist_westward, latitude, urbanization, 2020 OD inflow,
     2022 OxCGRT stringency, 2015-2019 baseline incidence) across com_mo, peak_mo, onset_50pct_mo
   - Head-to-head longitude vs urbanization, VIF collinearity, HC3 SEs, Freedman-Lane 2,000-perm
     P-values, jackknife sensitivity, and Moran's I permutation tests (inverse-distance & contiguity)
     on both raw wavefront timing and multivariable residuals
   Output: ct9_wavefront_rigor.csv
"""

from __future__ import annotations

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
SPEC_TAB = ROOT / "spectroscopy/outputs/tables"
OUT_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIX_PATHOGENS = ["Polio", "Diphtheria", "ECM", "JE", "Measles", "Pertussis"]
EIGHT_PATHOGENS = [
    ("Measles", "respiratory_acute"),
    ("Rubella", "respiratory_acute"),
    ("Mumps", "respiratory_acute"),
    ("Pertussis", "respiratory_acute"),
    ("ECM", "respiratory_acute"),
    ("Hepatitis A", "non_respiratory_acute_fecal_oral"),
    ("JE", "non_respiratory_vector_borne"),
    ("Hepatitis B", "chronic_surveillance_control"),
]

# Provinces affected by pre-1988 (Guangdong/Hainan) and pre-1997 (Sichuan/Chongqing) admin splits
SPLIT_PROVINCES = {"440000", "460000", "500000", "510000"}

EPISODES = [
    ("Polio_TrueElim_1985_1999", "Polio", 1985, 1999),
    ("Diphtheria_TrueElim_1984_2002", "Diphtheria", 1984, 2002),
    ("ECM_DeepRetreat_1985_2009", "ECM", 1985, 2009),
    ("JE_Elim_1990_2025", "JE", 1990, 2025),
    ("Measles_KnifeEdge_1984_2019", "Measles", 1984, 2019),
    ("Pertussis_wP_Retreat_1984_2003", "Pertussis", 1984, 2003),
    ("Pertussis_PreSurge_ReCoupling_2004_2014", "Pertussis", 2004, 2014),
    ("Pertussis_PreCOVID_ReCoupling_2004_2019", "Pertussis", 2004, 2019),
    ("Pertussis_Full_ReCoupling_2004_2025", "Pertussis", 2004, 2025),
]


# =============================================================================
# SHARED UTILITIES
# =============================================================================
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return float(2.0 * r_earth * np.arcsin(np.sqrt(a)))


def zscore(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
    s = np.std(arr)
    return (arr - np.mean(arr)) / s if s > 1e-12 else np.zeros_like(arr)


def gaussian_detrend_deseason_col(
    y_log: np.ndarray, months: np.ndarray, years: np.ndarray, sigma_mo: float = 12.0
) -> np.ndarray:
    """Exact detrending & deseasonalization from 03_46yr_spatial_ews_and_shocks.py (split at 2004)."""
    y = y_log.astype(float).copy()
    trend = np.zeros_like(y)
    m_pre = years < 2004
    m_post = years >= 2004
    if m_pre.sum() > 5:
        trend[m_pre] = ndimage.gaussian_filter1d(y[m_pre], sigma=sigma_mo, mode="nearest")
    if m_post.sum() > 5:
        trend[m_post] = ndimage.gaussian_filter1d(y[m_post], sigma=sigma_mo, mode="nearest")
    resid = y - trend
    for mo in range(1, 13):
        mk = months == mo
        if mk.sum() >= 2:
            resid[mk] -= np.mean(resid[mk])
    return resid


def fast_kendall_tau(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan, np.nan
    res = stats.kendalltau(x[mask], y[mask])
    return float(res.statistic), float(res.pvalue)


def iaaft_surrogate(
    x: np.ndarray, rng: np.random.Generator, max_iter: int = 200, tol: float = 1e-10
) -> tuple[np.ndarray, int]:
    """
    Genuine Iterative Amplitude-Adjusted Fourier Transform (Schreiber & Schmitz 1996).
    Preserves exact empirical marginal distribution and closely matches the linear power spectrum.
    """
    n = len(x)
    x_sorted = np.sort(x)
    target_amp = np.abs(np.fft.rfft(x - np.mean(x)))
    r = rng.permutation(x).astype(float)
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        ph = np.angle(np.fft.rfft(r - np.mean(r)))
        s = np.fft.irfft(target_amp * np.exp(1j * ph), n=n)
        ranks = np.argsort(np.argsort(s))
        r_new = x_sorted[ranks]
        if np.max(np.abs(r_new - r)) <= tol:
            r = r_new
            break
        r = r_new
    return r, n_iter


def ft_phase_surrogate(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standard Fourier phase-randomized surrogate preserving exact power spectrum."""
    n = len(x)
    mu = np.mean(x)
    amp = np.abs(np.fft.rfft(x - mu))
    ph = rng.uniform(0.0, 2.0 * np.pi, size=len(amp))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return mu + np.fft.irfft(amp * np.exp(1j * ph), n=n)


def ols_with_hc3(y: np.ndarray, X: np.ndarray) -> dict:
    """OLS with standard SEs, HC3 heteroskedasticity-consistent SEs, leverages, and R2."""
    n, k = X.shape
    df = max(n - k, 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - sse / max(sst, 1e-12)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / df

    s2 = sse / df
    cov_ols = s2 * XtX_inv
    se_ols = np.sqrt(np.maximum(np.diag(cov_ols), 0.0))
    t_ols = np.where(se_ols > 1e-15, beta / se_ols, 0.0)
    p_ols = 2.0 * stats.t.sf(np.abs(t_ols), df=df)

    h_diag = np.sum((X @ XtX_inv) * X, axis=1)
    w_hc3 = (resid / np.maximum(1.0 - h_diag, 1e-6)) ** 2
    cov_hc3 = XtX_inv @ (X.T @ (w_hc3[:, None] * X)) @ XtX_inv
    se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))
    t_hc3 = np.where(se_hc3 > 1e-15, beta / se_hc3, 0.0)
    p_hc3 = 2.0 * stats.t.sf(np.abs(t_hc3), df=df)

    return dict(
        beta=beta,
        se_ols=se_ols,
        t_ols=t_ols,
        p_ols=p_ols,
        se_hc3=se_hc3,
        t_hc3=t_hc3,
        p_hc3=p_hc3,
        resid=resid,
        r2=r2,
        adj_r2=adj_r2,
    )


def freedman_lane_perm_p(
    y: np.ndarray, X: np.ndarray, target_col: int, rng: np.random.Generator, n_perm: int = 2000
) -> float:
    """
    Freedman-Lane (1983) partial permutation test for coefficient `target_col` in OLS y ~ X.
    Permutes residuals from the reduced model (excluding `target_col`), refits full OLS,
    and compares |t*| >= |t_obs|.
    """
    n, k = X.shape
    df = max(n - k, 1)
    XtX_inv = np.linalg.pinv(X.T @ X)
    X_pinv = XtX_inv @ X.T
    beta_obs = X_pinv @ y
    resid_obs = y - X @ beta_obs
    se_obs = np.sqrt(max((np.sum(resid_obs ** 2) / df) * XtX_inv[target_col, target_col], 1e-30))
    t_obs = abs(float(beta_obs[target_col] / se_obs))

    # Reduced model excluding target_col
    keep_z = [j for j in range(k) if j != target_col]
    Z = X[:, keep_z]
    if Z.shape[1] > 0:
        beta_z = np.linalg.pinv(Z) @ y
        y_hat_z = Z @ beta_z
        e_z = y - y_hat_z
    else:
        y_hat_z = np.zeros_like(y)
        e_z = y.copy()

    # Precompute projection matrix M = I - X X^+
    H = X @ X_pinv
    c_diag = float(XtX_inv[target_col, target_col])
    row_pinv = X_pinv[target_col, :]

    count_ge = 0
    for _ in range(n_perm):
        perm = rng.permutation(n)
        y_star = y_hat_z + e_z[perm]
        b_star = float(row_pinv @ y_star)
        r_star = y_star - H @ y_star
        se_star = np.sqrt(max((float(np.sum(r_star ** 2)) / df) * c_diag, 1e-30))
        if abs(b_star / se_star) >= t_obs - 1e-12:
            count_ge += 1
    return float((count_ge + 1) / (n_perm + 1))


def compute_vif(X_no_const: np.ndarray) -> np.ndarray:
    """Variance Inflation Factor for each predictor column."""
    p = X_no_const.shape[1]
    if p == 1:
        return np.array([1.0])
    vifs = np.empty(p)
    for j in range(p):
        yj = X_no_const[:, j]
        Xo = np.column_stack([np.ones(len(yj)), np.delete(X_no_const, j, axis=1)])
        bj = np.linalg.pinv(Xo) @ yj
        resid = yj - Xo @ bj
        sst = float(np.sum((yj - np.mean(yj)) ** 2))
        r2_j = 1.0 - float(np.sum(resid ** 2)) / max(sst, 1e-12)
        vifs[j] = 1.0 / max(1.0 - r2_j, 1e-9)
    return vifs


def morans_i_perm(
    vals: np.ndarray, W: np.ndarray, rng: np.random.Generator, n_perm: int = 2000
) -> tuple[float, float, float]:
    """
    Global Moran's I with permutation test (2,000 permutations).
    Returns (I_obs, p_two_sided, p_pos_one_sided).
    """
    n = len(vals)
    z = vals - np.mean(vals)
    denom = float(np.dot(z, z))
    s0 = float(np.sum(W))
    if denom < 1e-15 or s0 < 1e-15:
        return np.nan, np.nan, np.nan
    scale = n / s0
    i_obs = scale * float(z @ (W @ z)) / denom
    e_i = -1.0 / max(n - 1, 1)

    cnt_two = 0
    cnt_pos = 0
    dev_obs = abs(i_obs - e_i)
    for _ in range(n_perm):
        zp = z[rng.permutation(n)]
        ip = scale * float(zp @ (W @ zp)) / denom
        if abs(ip - e_i) >= dev_obs - 1e-12:
            cnt_two += 1
        if ip >= i_obs - 1e-12:
            cnt_pos += 1
    return float(i_obs), float((cnt_two + 1) / (n_perm + 1)), float((cnt_pos + 1) / (n_perm + 1))


# =============================================================================
# PRECOMPUTE WINDOW MATRICES FOR TASKS 1 & 2
# =============================================================================
def build_distance_matrix(df_prov: pd.DataFrame, adcodes: list[str]) -> np.ndarray:
    m = len(adcodes)
    dmat = np.zeros((m, m), dtype=float)
    for i in range(m):
        for j in range(i + 1, m):
            a, b = adcodes[i], adcodes[j]
            dkm = haversine_km(
                float(df_prov.loc[a, "lat"]),
                float(df_prov.loc[a, "lon"]),
                float(df_prov.loc[b, "lat"]),
                float(df_prov.loc[b, "lon"]),
            )
            dmat[i, j] = dkm
            dmat[j, i] = dkm
    return dmat


def extract_window_matrices(
    piv_full: pd.DataFrame,
    all_yms: list[int],
    ey: int,
    universe_adcodes: list[str],
    fixed_panel_adcodes: list[str],
    sigma_mo: float = 12.0,
) -> dict:
    """
    For a single 5-year rolling window [ey-4, ey], compute:
    - active_sigma (matching 03_46yr_spatial_ews_and_shocks.py): requires len(idx)>=42 in piv_full
      with >=12 observed provinces (>=75% months) and >=8 active provinces (std>1e-8)
    - active_ge12nz: subset of observed provinces with >=12 non-zero months in window (>=8 provs)
    - volume_weighted: pairwise weights sqrt(mean_cases_i * mean_cases_j) on active provinces
    - fixed_panel_zero0: constant balanced panel (`fixed_panel_adcodes`) across full 60-month
      calendar grid; verified 2004-2017 PHSDC omitted-zero NULLs filled with 0.0; faded-out
      (std <= 1e-8) provinces retained with r_ij = 0.0.
    Returns full M x M correlation, validity, and weight matrices aligned to `universe_adcodes`.
    """
    y0, y1 = ey - 4, ey
    m = len(universe_adcodes)
    code_to_idx = {a: i for i, a in enumerate(universe_adcodes)}

    # --- A. Observed-panel definitions (matching 03_46yr_spatial_ews_and_shocks.py) ---
    idx_obs = [ym for ym in piv_full.index if y0 <= ym // 100 <= y1]
    act_cmat = np.full((m, m), np.nan, dtype=float)
    act_valid = np.zeros((m, m), dtype=bool)
    ge12_valid = np.zeros((m, m), dtype=bool)
    vol_wmat = np.zeros((m, m), dtype=float)
    act_res_dict = {}  # col_idx -> 1D residual array (for circular-shift null)
    act_ok_indices = []
    n_obs_prov = 0
    n_act_prov = 0
    n_ge12_prov = 0
    zero_pm_pct = np.nan

    if len(idx_obs) >= 42:
        blk = piv_full.loc[idx_obs]
        keep = blk.notna().sum() >= int(0.75 * len(idx_obs))
        blk = blk.loc[:, keep]
        n_obs_prov = int(blk.shape[1])
        if n_obs_prov >= 12:
            vals_arr = blk.values
            valid_mask = ~np.isnan(vals_arr)
            zero_pm_pct = float(100.0 * np.sum((vals_arr == 0) & valid_mask) / max(np.sum(valid_mask), 1))
            yrs_w = np.array([ym // 100 for ym in blk.index])
            mos_w = np.array([ym % 100 for ym in blk.index])
            res_mat = np.zeros_like(vals_arr, dtype=float)
            nz_counts = np.zeros(n_obs_prov, dtype=int)
            mean_cases = np.zeros(n_obs_prov, dtype=float)
            for j in range(n_obs_prov):
                s_col = pd.Series(vals_arr[:, j]).interpolate(limit=2).fillna(0.0).values
                res_mat[:, j] = gaussian_detrend_deseason_col(np.log1p(s_col), mos_w, yrs_w, sigma_mo=sigma_mo)
                nz_counts[j] = int(np.sum(s_col > 0))
                mean_cases[j] = float(np.mean(s_col))

            ok = res_mat.std(axis=0) > 1e-8
            n_act_prov = int(ok.sum())
            ok12 = ok & (nz_counts >= 12)
            n_ge12_prov = int(ok12.sum())

            if n_act_prov >= 8:
                cm = np.corrcoef(res_mat[:, ok].T)
                cols_ok = [blk.columns[j] for j in range(n_obs_prov) if ok[j]]
                mc_ok = mean_cases[ok]
                nz_ok = nz_counts[ok]
                u_idx = np.array([code_to_idx[c] for c in cols_ok], dtype=int)
                act_ok_indices = u_idx.tolist()
                for loc_i, ui in enumerate(u_idx):
                    act_res_dict[int(ui)] = res_mat[:, np.where(ok)[0][loc_i]].copy()
                for i1 in range(len(u_idx)):
                    for i2 in range(i1 + 1, len(u_idx)):
                        r_val = float(cm[i1, i2])
                        if np.isfinite(r_val):
                            ui, uj = u_idx[i1], u_idx[i2]
                            act_cmat[ui, uj] = r_val
                            act_cmat[uj, ui] = r_val
                            act_valid[ui, uj] = True
                            act_valid[uj, ui] = True
                            w_ij = float(np.sqrt(max(mc_ok[i1], 0.0) * max(mc_ok[i2], 0.0)))
                            vol_wmat[ui, uj] = w_ij
                            vol_wmat[uj, ui] = w_ij
                            if n_ge12_prov >= 8 and nz_ok[i1] >= 12 and nz_ok[i2] >= 12:
                                ge12_valid[ui, uj] = True
                                ge12_valid[uj, ui] = True

    # --- B. Fixed Balanced Panel (zero-variance provinces retained with r=0.0) ---
    idx_cal = [ym for ym in all_yms if y0 <= ym // 100 <= y1]
    fix_cmat = np.zeros((m, m), dtype=float)
    fix_valid = np.zeros((m, m), dtype=bool)
    fix_res_dict = {}
    fix_u_idx = np.array([code_to_idx[c] for c in fixed_panel_adcodes], dtype=int)
    n_fix_prov = len(fixed_panel_adcodes)
    n_fix_active = 0

    # Mark all off-diagonal pairs among fixed_panel_adcodes as valid
    for i1 in range(n_fix_prov):
        for i2 in range(i1 + 1, n_fix_prov):
            ui, uj = fix_u_idx[i1], fix_u_idx[i2]
            fix_valid[ui, uj] = True
            fix_valid[uj, ui] = True

    if len(idx_cal) >= 42:
        blk_f = piv_full.reindex(index=idx_cal, columns=fixed_panel_adcodes)
        yrs_f = np.array([ym // 100 for ym in idx_cal])
        mos_f = np.array([ym % 100 for ym in idx_cal])
        res_f = np.zeros((len(idx_cal), n_fix_prov), dtype=float)
        for j in range(n_fix_prov):
            s_col = pd.Series(blk_f.iloc[:, j].values).interpolate(limit=2).fillna(0.0).values
            res_f[:, j] = gaussian_detrend_deseason_col(np.log1p(s_col), mos_f, yrs_f, sigma_mo=sigma_mo)
        ok_f = res_f.std(axis=0) > 1e-8
        n_fix_active = int(ok_f.sum())
        for j in range(n_fix_prov):
            fix_res_dict[int(fix_u_idx[j])] = res_f[:, j].copy() if ok_f[j] else np.zeros(len(idx_cal), dtype=float)
        if n_fix_active >= 2:
            cm_f = np.nan_to_num(np.corrcoef(res_f[:, ok_f].T), nan=0.0)
            ok_pos = np.where(ok_f)[0]
            for i1 in range(len(ok_pos)):
                for i2 in range(i1 + 1, len(ok_pos)):
                    ui = fix_u_idx[ok_pos[i1]]
                    uj = fix_u_idx[ok_pos[i2]]
                    val = float(cm_f[i1, i2])
                    fix_cmat[ui, uj] = val
                    fix_cmat[uj, ui] = val

    return dict(
        end_year=ey,
        n_obs_prov=n_obs_prov,
        n_act_prov=n_act_prov,
        n_ge12_prov=n_ge12_prov,
        n_fix_prov=n_fix_prov,
        n_fix_active=n_fix_active,
        zero_pm_pct=zero_pm_pct,
        act_cmat=act_cmat,
        act_valid=act_valid,
        ge12_valid=ge12_valid,
        vol_wmat=vol_wmat,
        fix_cmat=fix_cmat,
        fix_valid=fix_valid,
        act_res_dict=act_res_dict,
        fix_res_dict=fix_res_dict,
        act_ok_indices=act_ok_indices,
        fix_u_idx=fix_u_idx.tolist(),
    )


def mean_corr_from_mats(
    cmat: np.ndarray, valid: np.ndarray, wmat: np.ndarray | None = None, pair_mask: np.ndarray | None = None
) -> float:
    m = cmat.shape[0]
    iu = np.triu_indices(m, k=1)
    mask = valid[iu]
    if pair_mask is not None:
        mask = mask & pair_mask[iu]
    if not np.any(mask):
        return np.nan
    vals = cmat[iu][mask]
    if wmat is None:
        return float(np.nanmean(vals))
    w = wmat[iu][mask]
    ok = np.isfinite(vals) & (w > 0)
    if not np.any(ok):
        return np.nan
    return float(np.sum(w[ok] * vals[ok]) / np.sum(w[ok]))


def province_network_bootstrap_episode(
    years: np.ndarray,
    cmat_stack: np.ndarray,
    valid_stack: np.ndarray,
    wmat_stack: np.ndarray | None,
    pair_mask: np.ndarray | None,
    sample_pool: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 1000,
) -> dict:
    """
    Province-level dyadic network bootstrap across an entire episode.
    Resamples `len(sample_pool)` provinces WITH replacement once per replicate and computes
    off-diagonal mean pairwise correlation across all rolling windows (excluding identical
    resampled province copies i==j), yielding conservative province-clustered 95% CIs and
    two-sided bootstrap P-values for start, end, delta, and Kendall tau.
    """
    t_len = len(years)
    n_pool = len(sample_pool)
    # Restrict matrices to `sample_pool` for compact vectorized indexing
    cs = cmat_stack[:, sample_pool, :][:, :, sample_pool]
    vs = valid_stack[:, sample_pool, :][:, :, sample_pool]
    if pair_mask is not None:
        pm = pair_mask[np.ix_(sample_pool, sample_pool)]
        vs = vs & pm[None, :, :]
    ws = wmat_stack[:, sample_pool, :][:, :, sample_pool] if wmat_stack is not None else None
    cs_clean = np.where(vs & np.isfinite(cs), cs, 0.0)
    ws_clean = np.where(vs & np.isfinite(cs), ws, 0.0) if ws is not None else None

    # Observed trajectory
    iu = np.triu_indices(n_pool, k=1)
    obs_series = np.full(t_len, np.nan)
    for t in range(t_len):
        if ws_clean is None:
            cnt = np.sum(vs[t][iu])
            if cnt > 0:
                obs_series[t] = float(np.sum(cs_clean[t][iu]) / cnt)
        else:
            wsum = float(np.sum(ws_clean[t][iu]))
            if wsum > 0:
                obs_series[t] = float(np.sum(cs_clean[t][iu] * ws_clean[t][iu]) / wsum)

    valid_t = np.isfinite(obs_series)
    if valid_t.sum() < 4:
        return dict(ok=False)

    obs_yrs = years[valid_t]
    obs_vals = obs_series[valid_t]
    obs_start = float(obs_vals[0])
    obs_end = float(obs_vals[-1])
    obs_delta = obs_end - obs_start
    obs_tau, obs_p_naive = fast_kendall_tau(obs_yrs, obs_vals)

    cs_v = cs_clean[valid_t]
    vs_v = vs[valid_t].astype(float)
    ws_v = ws_clean[valid_t] if ws_clean is not None else None
    t_v = len(obs_yrs)

    b_start = np.full(n_boot, np.nan)
    b_end = np.full(n_boot, np.nan)
    b_delta = np.full(n_boot, np.nan)
    b_tau = np.full(n_boot, np.nan)

    # Precompute upper triangle indices for n_pool x n_pool
    tri_r, tri_c = np.triu_indices(n_pool, k=1)

    for b in range(n_boot):
        idx = rng.integers(0, n_pool, size=n_pool)
        # Exclude identical resampled province copies
        r_idx = idx[tri_r]
        c_idx = idx[tri_c]
        diff_mask = r_idx != c_idx
        if not np.any(diff_mask):
            continue
        rr = r_idx[diff_mask]
        cc = c_idx[diff_mask]

        if ws_v is None:
            num = np.sum(cs_v[:, rr, cc], axis=1)
            den = np.sum(vs_v[:, rr, cc], axis=1)
        else:
            w_sub = ws_v[:, rr, cc]
            num = np.sum(cs_v[:, rr, cc] * w_sub, axis=1)
            den = np.sum(w_sub, axis=1)

        ser = np.where(den > 0, num / den, np.nan)
        if np.isfinite(ser[0]) and np.isfinite(ser[-1]):
            b_start[b] = ser[0]
            b_end[b] = ser[-1]
            b_delta[b] = ser[-1] - ser[0]
        m_ok = np.isfinite(ser)
        if m_ok.sum() >= 4:
            b_tau[b] = stats.kendalltau(obs_yrs[m_ok], ser[m_ok]).statistic

    def boot_ci_p(arr: np.ndarray) -> tuple[float, float, float]:
        a = arr[np.isfinite(arr)]
        if len(a) < 20:
            return np.nan, np.nan, np.nan
        lo = float(np.percentile(a, 2.5))
        hi = float(np.percentile(a, 97.5))
        p_two = float(min(1.0, 2.0 * (min(np.sum(a <= 0.0), np.sum(a >= 0.0)) + 1) / (len(a) + 1)))
        return lo, hi, p_two

    s_lo, s_hi, _ = boot_ci_p(b_start)
    e_lo, e_hi, _ = boot_ci_p(b_end)
    d_lo, d_hi, d_p = boot_ci_p(b_delta)
    t_lo, t_hi, t_p = boot_ci_p(b_tau)

    return dict(
        ok=True,
        n_yrs=t_v,
        start_year=int(obs_yrs[0]),
        end_year=int(obs_yrs[-1]),
        obs_yrs=obs_yrs,
        obs_vals=obs_vals,
        sync_start=obs_start,
        sync_start_ci_lo=s_lo,
        sync_start_ci_hi=s_hi,
        sync_end=obs_end,
        sync_end_ci_lo=e_lo,
        sync_end_ci_hi=e_hi,
        delta_sync=obs_delta,
        delta_ci_lo=d_lo,
        delta_ci_hi=d_hi,
        p_boot_delta=d_p,
        tau_sync=obs_tau,
        p_naive_tau=obs_p_naive,
        tau_ci_lo=t_lo,
        tau_ci_hi=t_hi,
        p_boot_tau=t_p,
    )


def circular_shift_end_window_nulls(
    win_info: dict,
    piv_full: pd.DataFrame,
    all_yms: list[int],
    ep_y0: int,
    ep_y1: int,
    def_name: str,
    universe_adcodes: list[str],
    fixed_panel_adcodes: list[str],
    obs_end_sync: float,
    rng: np.random.Generator,
    n_sim: int = 500,
) -> dict:
    """
    Two complementary circular-shift spatial null models for end-of-episode synchrony:
    1. Within-window arbitrary circular shift of each province's 60-month detrended/deseasonalized
       residual series (preserving each province's exact temporal autocorrelation & variance).
    2. Episode-span year-aligned circular shift of each province's raw monthly series across
       [ep_y0-4, ep_y1] (preserving exact seasonality, multi-year autocorrelation, and marginal
       distribution while destroying inter-provincial temporal coupling), then extracting the
       end window [ep_y1-4, ep_y1] and applying Gaussian detrending + deseasonalization.
    """
    # --- Null 1: Within-window arbitrary circular shift on 60-month residuals ---
    if def_name in ("active_sigma12", "volume_weighted"):
        res_dict = win_info["act_res_dict"]
        u_list = sorted(res_dict.keys())
        n_p = len(u_list)
        if n_p < 4:
            return dict(
                circ_resid_null_med=np.nan,
                circ_resid_null_p95=np.nan,
                circ_resid_p_end=np.nan,
                circ_yr_null_med=np.nan,
                circ_yr_null_p95=np.nan,
                circ_yr_p_end=np.nan,
            )
        mat = np.column_stack([res_dict[u] for u in u_list])
        t_len = mat.shape[0]
        iu = np.triu_indices(n_p, k=1)
        if def_name == "volume_weighted":
            w_sub = win_info["vol_wmat"][np.ix_(u_list, u_list)][iu]
            w_sum = float(np.sum(w_sub))
        else:
            w_sub = None
            w_sum = 1.0

        null1 = np.empty(n_sim)
        for s in range(n_sim):
            shifts = rng.integers(0, t_len, size=n_p)
            shifted = np.empty_like(mat)
            for j in range(n_p):
                shifted[:, j] = np.roll(mat[:, j], int(shifts[j]))
            cm = np.corrcoef(shifted.T)
            vals = cm[iu]
            if w_sub is None:
                null1[s] = float(np.nanmean(vals))
            else:
                ok = np.isfinite(vals) & (w_sub > 0)
                null1[s] = float(np.sum(w_sub[ok] * vals[ok]) / max(w_sum, 1e-12)) if np.any(ok) else 0.0
    else:
        # fixed_panel_zero0
        res_dict = win_info["fix_res_dict"]
        u_list = sorted(res_dict.keys())
        n_p = len(u_list)
        mat = np.column_stack([res_dict[u] for u in u_list])
        t_len = mat.shape[0]
        ok_cols = mat.std(axis=0) > 1e-8
        n_ok = int(ok_cols.sum())
        n_pairs_tot = n_p * (n_p - 1) // 2
        null1 = np.zeros(n_sim)
        if n_ok >= 2:
            mat_ok = mat[:, ok_cols]
            iu_ok = np.triu_indices(n_ok, k=1)
            for s in range(n_sim):
                shifts = rng.integers(0, t_len, size=n_ok)
                shifted = np.empty_like(mat_ok)
                for j in range(n_ok):
                    shifted[:, j] = np.roll(mat_ok[:, j], int(shifts[j]))
                cm = np.nan_to_num(np.corrcoef(shifted.T), nan=0.0)
                null1[s] = float(np.sum(cm[iu_ok]) / max(n_pairs_tot, 1))

    p_null1 = float((np.sum(null1 >= obs_end_sync) + 1) / (n_sim + 1))

    # --- Null 2: Episode-span year-aligned circular shift on raw monthly series ---
    span_y0 = ep_y0 - 4
    span_y1 = ep_y1
    n_span_yrs = span_y1 - span_y0 + 1
    span_yms = [ym for ym in all_yms if span_y0 <= ym // 100 <= span_y1]
    end_len = 60
    if len(span_yms) < end_len or n_span_yrs < 6:
        return dict(
            circ_resid_null_med=round(float(np.median(null1)), 4),
            circ_resid_null_p95=round(float(np.percentile(null1, 95)), 4),
            circ_resid_p_end=round(p_null1, 4),
            circ_yr_null_med=np.nan,
            circ_yr_null_p95=np.nan,
            circ_yr_p_end=np.nan,
        )

    code_to_idx = {a: i for i, a in enumerate(universe_adcodes)}
    if def_name == "fixed_panel_zero0":
        p_codes = fixed_panel_adcodes
    else:
        p_codes = [universe_adcodes[u] for u in sorted(win_info["act_res_dict"].keys())]

    n_p2 = len(p_codes)
    if n_p2 < 4:
        return dict(
            circ_resid_null_med=round(float(np.median(null1)), 4),
            circ_resid_null_p95=round(float(np.percentile(null1, 95)), 4),
            circ_resid_p_end=round(p_null1, 4),
            circ_yr_null_med=np.nan,
            circ_yr_null_p95=np.nan,
            circ_yr_p_end=np.nan,
        )

    raw_span = piv_full.reindex(index=span_yms, columns=p_codes)
    # Build clean monthly series for each province across the episode span
    raw_arr = np.zeros((len(span_yms), n_p2), dtype=float)
    for j in range(n_p2):
        raw_arr[:, j] = pd.Series(raw_span.iloc[:, j].values).interpolate(limit=2).fillna(0.0).values
    log_arr = np.log1p(raw_arr)

    # Precompute every province's 60-month end-window residual for ALL possible year shifts s in 0..n_span_yrs-1
    # Because rolling by 12*k months keeps exact calendar month alignment!
    end_yms = span_yms[-end_len:]
    end_yrs = np.array([ym // 100 for ym in end_yms])
    end_mos = np.array([ym % 100 for ym in end_yms])
    # shape: (n_span_yrs, end_len, n_p2)
    pre_res = np.zeros((n_span_yrs, end_len, n_p2), dtype=float)
    pre_ok = np.zeros((n_span_yrs, n_p2), dtype=bool)
    pre_mc = np.zeros((n_span_yrs, n_p2), dtype=float)
    for k_yr in range(n_span_yrs):
        sh = 12 * k_yr
        rolled_log = np.roll(log_arr, sh, axis=0)[-end_len:, :]
        rolled_raw = np.roll(raw_arr, sh, axis=0)[-end_len:, :]
        for j in range(n_p2):
            r_col = gaussian_detrend_deseason_col(rolled_log[:, j], end_mos, end_yrs, sigma_mo=12.0)
            pre_res[k_yr, :, j] = r_col
            pre_ok[k_yr, j] = np.std(r_col) > 1e-8
            pre_mc[k_yr, j] = float(np.mean(rolled_raw[:, j]))

    null2 = np.zeros(n_sim)
    iu2 = np.triu_indices(n_p2, k=1)
    n_pairs2 = n_p2 * (n_p2 - 1) // 2
    for s in range(n_sim):
        k_shifts = rng.integers(0, n_span_yrs, size=n_p2)
        mat_s = np.empty((end_len, n_p2), dtype=float)
        ok_s = np.empty(n_p2, dtype=bool)
        mc_s = np.empty(n_p2, dtype=float)
        for j in range(n_p2):
            kj = int(k_shifts[j])
            mat_s[:, j] = pre_res[kj, :, j]
            ok_s[j] = pre_ok[kj, j]
            mc_s[j] = pre_mc[kj, j]
        if ok_s.sum() < 2:
            null2[s] = 0.0
            continue
        cm = np.nan_to_num(np.corrcoef(mat_s[:, ok_s].T), nan=0.0)
        if def_name == "fixed_panel_zero0":
            iu_ok = np.triu_indices(int(ok_s.sum()), k=1)
            null2[s] = float(np.sum(cm[iu_ok]) / max(n_pairs2, 1))
        elif def_name == "active_sigma12":
            iu_ok = np.triu_indices(int(ok_s.sum()), k=1)
            null2[s] = float(np.mean(cm[iu_ok]))
        else:
            mc_ok = mc_s[ok_s]
            iu_ok = np.triu_indices(int(ok_s.sum()), k=1)
            w_ok = np.sqrt(np.outer(mc_ok, mc_ok))[iu_ok]
            w_s = float(np.sum(w_ok))
            null2[s] = float(np.sum(w_ok * cm[iu_ok]) / w_s) if w_s > 0 else 0.0

    p_null2 = float((np.sum(null2 >= obs_end_sync) + 1) / (n_sim + 1))

    return dict(
        circ_resid_null_med=round(float(np.median(null1)), 4),
        circ_resid_null_p95=round(float(np.percentile(null1, 95)), 4),
        circ_resid_p_end=round(p_null1, 4),
        circ_yr_null_med=round(float(np.median(null2)), 4),
        circ_yr_null_p95=round(float(np.percentile(null2, 95)), 4),
        circ_yr_p_end=round(p_null2, 4),
    )


def temporal_surrogates_and_nonoverlap(
    obs_yrs: np.ndarray, obs_vals: np.ndarray, obs_tau: float, rng: np.random.Generator, n_surr: int = 500
) -> dict:
    """
    1. IAAFT (Schreiber & Schmitz 1996, n=500) + FT phase-randomized (n=500) surrogates on the
       rolling spatial synchrony series (two-sided empirical P-value on |tau|).
    2. Non-overlapping 5-year block Kendall tau across ALL 5 phase offsets k in {0, 1, 2, 3, 4}.
    """
    n_len = len(obs_vals)
    # IAAFT & FT surrogates
    iaaft_taus = np.empty(n_surr)
    ft_taus = np.empty(n_surr)
    iters = np.empty(n_surr)
    for s in range(n_surr):
        x_iaaft, n_it = iaaft_surrogate(obs_vals, rng, max_iter=200)
        iaaft_taus[s] = stats.kendalltau(obs_yrs, x_iaaft).statistic
        iters[s] = n_it
        x_ft = ft_phase_surrogate(obs_vals, rng)
        ft_taus[s] = stats.kendalltau(obs_yrs, x_ft).statistic

    p_iaaft = float((np.sum(np.abs(iaaft_taus) >= abs(obs_tau) - 1e-12) + 1) / (n_surr + 1))
    p_ft = float((np.sum(np.abs(ft_taus) >= abs(obs_tau) - 1e-12) + 1) / (n_surr + 1))

    # Non-overlapping 5-year blocks across all 5 phase offsets
    yr_to_val = {int(y): float(v) for y, v in zip(obs_yrs, obs_vals)}
    y_min, y_max = int(obs_yrs[0]), int(obs_yrs[-1])
    no_taus = []
    no_ps = []
    no_ns = []
    for k in range(5):
        sub_y = [y for y in range(y_min + k, y_max + 1, 5) if y in yr_to_val]
        if len(sub_y) >= 3:
            sub_v = [yr_to_val[y] for y in sub_y]
            t_k, p_k = fast_kendall_tau(np.array(sub_y), np.array(sub_v))
            if np.isfinite(t_k):
                no_taus.append(t_k)
                no_ps.append(p_k)
                no_ns.append(len(sub_y))

    if no_taus:
        same_sign = float(np.mean([np.sign(t) == np.sign(obs_tau) for t in no_taus]))
        return dict(
            p_iaaft_tau=round(p_iaaft, 4),
            p_ft_tau=round(p_ft, 4),
            iaaft_mean_iters=round(float(np.mean(iters)), 1),
            nonoverlap_offsets_used=len(no_taus),
            nonoverlap_n_blocks_min=int(min(no_ns)),
            nonoverlap_n_blocks_max=int(max(no_ns)),
            nonoverlap_tau_mean=round(float(np.mean(no_taus)), 3),
            nonoverlap_tau_min=round(float(np.min(no_taus)), 3),
            nonoverlap_tau_max=round(float(np.max(no_taus)), 3),
            nonoverlap_p_median=round(float(np.median(no_ps)), 4),
            nonoverlap_same_sign_frac=round(same_sign, 2),
        )
    return dict(
        p_iaaft_tau=round(p_iaaft, 4),
        p_ft_tau=round(p_ft, 4),
        iaaft_mean_iters=round(float(np.mean(iters)), 1),
        nonoverlap_offsets_used=0,
        nonoverlap_n_blocks_min=0,
        nonoverlap_n_blocks_max=0,
        nonoverlap_tau_mean=np.nan,
        nonoverlap_tau_min=np.nan,
        nonoverlap_tau_max=np.nan,
        nonoverlap_p_median=np.nan,
        nonoverlap_same_sign_frac=np.nan,
    )


# =============================================================================
# TASKS 1 & 2 DRIVER
# =============================================================================
def run_tasks_1_and_2(df_pm: pd.DataFrame, df_prov: pd.DataFrame, rng: np.random.Generator):
    print("\n=== Running Task 1 (Spatial Definitions Audit) & Task 2 (Network Bootstrap & Nulls) ===")
    all_31 = sorted(df_prov.index.tolist())
    core_27 = [a for a in all_31 if a not in SPLIT_PROVINCES]
    dmat = build_distance_matrix(df_prov, all_31)

    pair_masks = {
        "all": np.ones_like(dmat, dtype=bool),
        "lt900km": (dmat > 0) & (dmat < 900.0),
        "mid_900_1600km": (dmat >= 900.0) & (dmat <= 1600.0),
        "gt1600km": dmat > 1600.0,
    }
    np.fill_diagonal(pair_masks["all"], False)

    all_yms = [y * 100 + m for y in range(1980, 2026) for m in range(1, 13)]
    end_years_all = list(range(1984, 2026))

    rolling_rows = []
    # Cache precomputed sigma=12 and sigma=18 window dicts per (disease, version)
    win_cache_12: dict[tuple[str, str], dict[int, dict]] = {}
    win_cache_18: dict[tuple[str, str], dict[int, dict]] = {}
    piv_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for ver, col in [("strict", "cases_strict"), ("augmented", "cases_augmented")]:
        fix_roll_panel = core_27 if ver == "strict" else all_31
        for d in SIX_PATHOGENS:
            sub = df_pm[(df_pm.disease == d) & df_pm[col].notna()].copy()
            piv = sub.pivot(index="ym", columns="adcode", values=col).sort_index()
            piv_cache[(d, ver)] = piv
            win_cache_12[(d, ver)] = {}
            win_cache_18[(d, ver)] = {}

            for ey in end_years_all:
                w12 = extract_window_matrices(piv, all_yms, ey, all_31, fix_roll_panel, sigma_mo=12.0)
                w18 = extract_window_matrices(piv, all_yms, ey, all_31, fix_roll_panel, sigma_mo=18.0)
                win_cache_12[(d, ver)][ey] = w12
                win_cache_18[(d, ver)][ey] = w18

                r_act12 = mean_corr_from_mats(w12["act_cmat"], w12["act_valid"])
                r_act18 = mean_corr_from_mats(w18["act_cmat"], w18["act_valid"])
                r_ge12_12 = mean_corr_from_mats(w12["act_cmat"], w12["ge12_valid"])
                r_ge12_18 = mean_corr_from_mats(w18["act_cmat"], w18["ge12_valid"])
                r_fix0 = mean_corr_from_mats(w12["fix_cmat"], w12["fix_valid"])
                r_volw = mean_corr_from_mats(w12["act_cmat"], w12["act_valid"], wmat=w12["vol_wmat"])

                # Distance bands for rolling table
                r_act12_s = mean_corr_from_mats(w12["act_cmat"], w12["act_valid"], pair_mask=pair_masks["lt900km"])
                r_act12_m = mean_corr_from_mats(w12["act_cmat"], w12["act_valid"], pair_mask=pair_masks["mid_900_1600km"])
                r_act12_l = mean_corr_from_mats(w12["act_cmat"], w12["act_valid"], pair_mask=pair_masks["gt1600km"])
                r_fix0_s = mean_corr_from_mats(w12["fix_cmat"], w12["fix_valid"], pair_mask=pair_masks["lt900km"])
                r_fix0_m = mean_corr_from_mats(w12["fix_cmat"], w12["fix_valid"], pair_mask=pair_masks["mid_900_1600km"])
                r_fix0_l = mean_corr_from_mats(w12["fix_cmat"], w12["fix_valid"], pair_mask=pair_masks["gt1600km"])

                def r4(v):
                    return round(float(v), 4) if np.isfinite(v) else np.nan

                rolling_rows.append(
                    dict(
                        disease=d,
                        version=ver,
                        end_year=ey,
                        n_obs_prov=w12["n_obs_prov"],
                        n_active_prov=w12["n_act_prov"],
                        n_ge12nz_prov=w12["n_ge12_prov"],
                        n_fixed_panel_prov=w12["n_fix_prov"],
                        n_fixed_active_prov=w12["n_fix_active"],
                        zero_pm_pct=round(float(w12["zero_pm_pct"]), 2) if np.isfinite(w12["zero_pm_pct"]) else np.nan,
                        active_sigma12=r4(r_act12),
                        active_sigma18=r4(r_act18),
                        active_ge12nz_sigma12=r4(r_ge12_12),
                        active_ge12nz_sigma18=r4(r_ge12_18),
                        fixed_panel_zero0=r4(r_fix0),
                        volume_weighted=r4(r_volw),
                        active_sigma12_lt900km=r4(r_act12_s),
                        active_sigma12_900_1600km=r4(r_act12_m),
                        active_sigma12_gt1600km=r4(r_act12_l),
                        fixed_panel_lt900km=r4(r_fix0_s),
                        fixed_panel_900_1600km=r4(r_fix0_m),
                        fixed_panel_gt1600km=r4(r_fix0_l),
                    )
                )

    df_roll = pd.DataFrame(rolling_rows)
    df_roll.to_csv(OUT_DIR / "ct9_spatial_rolling_3defs.csv", index=False)

    # --- Task 1: Episode-level definitions sensitivity table ---
    def_list = [
        ("active_sigma12", 12.0),
        ("active_sigma18", 18.0),
        ("active_ge12nz_sigma12", 12.0),
        ("active_ge12nz_sigma18", 18.0),
        ("fixed_panel_zero0", 12.0),
        ("volume_weighted", 12.0),
    ]
    sens_rows = []
    for ep_lbl, d, y0, y1 in EPISODES:
        for ver in ["strict", "augmented"]:
            piv = piv_cache[(d, ver)]
            # Episode-specific constant fixed panel: 31 prov for augmented or post-2004 strict; 27 core for pre-1998 strict
            ep_fix_panel = core_27 if (ver == "strict" and y0 < 1998) else all_31
            # Recompute episode-specific fixed_panel_zero0 if ep_fix_panel differs from rolling default (i.e. post-2004 strict uses all 31!)
            sub_r = df_roll[(df_roll.disease == d) & (df_roll.version == ver) & (df_roll.end_year.between(y0, y1))].copy()
            if ver == "strict" and y0 >= 2004:
                # Recompute fixed_panel_zero0 on all 31 provinces for post-2004 strict episodes
                fp31_vals = []
                for ey in sub_r["end_year"].values:
                    w_ep = extract_window_matrices(piv, all_yms, int(ey), all_31, all_31, sigma_mo=12.0)
                    fp31_vals.append(mean_corr_from_mats(w_ep["fix_cmat"], w_ep["fix_valid"]))
                sub_r["fixed_panel_zero0"] = fp31_vals

            for def_name, sig in def_list:
                g = sub_r.dropna(subset=[def_name])
                if len(g) < 4:
                    sens_rows.append(
                        dict(
                            episode=ep_lbl,
                            disease=d,
                            version=ver,
                            definition=def_name,
                            sigma_mo=sig,
                            n_panel_prov=len(ep_fix_panel) if def_name == "fixed_panel_zero0" else int(sub_r["n_obs_prov"].median()),
                            n_yrs=len(g),
                            year_first=int(g["end_year"].iloc[0]) if len(g) > 0 else np.nan,
                            year_last=int(g["end_year"].iloc[-1]) if len(g) > 0 else np.nan,
                            sync_start=np.nan,
                            sync_end=np.nan,
                            delta_sync=np.nan,
                            tau_sync=np.nan,
                            p_naive_tau=np.nan,
                            min_active_prov=int(g["n_active_prov"].min()) if len(g) > 0 else 0,
                            max_active_prov=int(g["n_active_prov"].max()) if len(g) > 0 else 0,
                        )
                    )
                    continue
                tau, p_tau = fast_kendall_tau(g["end_year"].values, g[def_name].values)
                s0 = float(g[def_name].iloc[0])
                s1 = float(g[def_name].iloc[-1])
                sens_rows.append(
                    dict(
                        episode=ep_lbl,
                        disease=d,
                        version=ver,
                        definition=def_name,
                        sigma_mo=sig,
                        n_panel_prov=len(ep_fix_panel) if def_name == "fixed_panel_zero0" else int(round(g["n_obs_prov"].median())),
                        n_yrs=len(g),
                        year_first=int(g["end_year"].iloc[0]),
                        year_last=int(g["end_year"].iloc[-1]),
                        sync_start=round(s0, 4),
                        sync_end=round(s1, 4),
                        delta_sync=round(s1 - s0, 4),
                        tau_sync=round(tau, 4),
                        p_naive_tau=round(p_tau, 5),
                        min_active_prov=int(g["n_ge12nz_prov"].min()) if "ge12nz" in def_name else int(g["n_active_prov"].min()),
                        max_active_prov=int(g["n_ge12nz_prov"].max()) if "ge12nz" in def_name else int(g["n_active_prov"].max()),
                    )
                )

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(OUT_DIR / "ct9_spatial_definitions_sensitivity.csv", index=False)

    # --- Task 2: Network Bootstrap, Circular-Shift Nulls, IAAFT, Non-Overlapping & Distance Bands ---
    code_to_idx = {a: i for i, a in enumerate(all_31)}
    boot_rows = []
    dist_rows = []

    for ep_lbl, d, y0, y1 in EPISODES:
        ep_years = np.arange(y0, y1 + 1)
        for ver in ["strict", "augmented"]:
            piv = piv_cache[(d, ver)]
            ep_fix_panel = core_27 if (ver == "strict" and y0 < 1998) else all_31
            ep_fix_idx = np.array([code_to_idx[a] for a in ep_fix_panel], dtype=int)
            all_31_idx = np.arange(len(all_31), dtype=int)

            # Collect per-year window dicts for this episode
            w_list = []
            for ey in ep_years:
                if ver == "strict" and y0 >= 2004:
                    w_ey = extract_window_matrices(piv, all_yms, int(ey), all_31, all_31, sigma_mo=12.0)
                else:
                    w_ey = win_cache_12[(d, ver)][int(ey)]
                w_list.append(w_ey)

            act_c_stack = np.stack([w["act_cmat"] for w in w_list], axis=0)
            act_v_stack = np.stack([w["act_valid"] for w in w_list], axis=0)
            vol_w_stack = np.stack([w["vol_wmat"] for w in w_list], axis=0)
            fix_c_stack = np.stack([w["fix_cmat"] for w in w_list], axis=0)
            fix_v_stack = np.stack([w["fix_valid"] for w in w_list], axis=0)

            # Determine active sample pool for active_sigma12 / volume_weighted (all provinces ever active in episode)
            ever_act = np.where(np.any(act_v_stack, axis=(0, 2)))[0]
            if len(ever_act) < 8:
                ever_act = all_31_idx

            # A. Main distance_band='all' across 3 core definitions
            for def_name in ["active_sigma12", "fixed_panel_zero0", "volume_weighted"]:
                if def_name == "active_sigma12":
                    cs, vs, ws, pool = act_c_stack, act_v_stack, None, ever_act
                elif def_name == "volume_weighted":
                    cs, vs, ws, pool = act_c_stack, act_v_stack, vol_w_stack, ever_act
                else:
                    cs, vs, ws, pool = fix_c_stack, fix_v_stack, None, ep_fix_idx

                bres = province_network_bootstrap_episode(
                    ep_years, cs, vs, ws, pair_masks["all"], pool, rng, n_boot=1000
                )
                if not bres.get("ok"):
                    continue

                # Circular-shift spatial nulls on end-of-episode window
                end_w_idx = int(np.where(ep_years == bres["end_year"])[0][0])
                cnull = circular_shift_end_window_nulls(
                    w_list[end_w_idx],
                    piv,
                    all_yms,
                    y0,
                    bres["end_year"],
                    def_name,
                    all_31,
                    ep_fix_panel,
                    bres["sync_end"],
                    rng,
                    n_sim=500,
                )

                # Temporal IAAFT/FT surrogates + Non-overlapping 5-year block check
                tsurr = temporal_surrogates_and_nonoverlap(
                    bres["obs_yrs"], bres["obs_vals"], bres["tau_sync"], rng, n_surr=500
                )

                row_dict = dict(
                    episode=ep_lbl,
                    disease=d,
                    version=ver,
                    definition=def_name,
                    distance_band="all",
                    n_prov_pool=len(pool),
                    n_yrs=bres["n_yrs"],
                    start_year=bres["start_year"],
                    end_year=bres["end_year"],
                    sync_start=round(bres["sync_start"], 4),
                    sync_start_ci_lo=round(bres["sync_start_ci_lo"], 4),
                    sync_start_ci_hi=round(bres["sync_start_ci_hi"], 4),
                    sync_end=round(bres["sync_end"], 4),
                    sync_end_ci_lo=round(bres["sync_end_ci_lo"], 4),
                    sync_end_ci_hi=round(bres["sync_end_ci_hi"], 4),
                    delta_sync=round(bres["delta_sync"], 4),
                    delta_ci_lo=round(bres["delta_ci_lo"], 4),
                    delta_ci_hi=round(bres["delta_ci_hi"], 4),
                    p_boot_delta=round(bres["p_boot_delta"], 4),
                    tau_sync=round(bres["tau_sync"], 4),
                    p_naive_tau=round(bres["p_naive_tau"], 5),
                    tau_ci_lo=round(bres["tau_ci_lo"], 4),
                    tau_ci_hi=round(bres["tau_ci_hi"], 4),
                    p_boot_tau=round(bres["p_boot_tau"], 4),
                    **cnull,
                    **tsurr,
                )
                boot_rows.append(row_dict)

            # B. Distance-stratified verification (<900 km, 900-1,600 km, >1,600 km)
            for def_name in ["active_sigma12", "fixed_panel_zero0"]:
                if def_name == "active_sigma12":
                    cs, vs, pool = act_c_stack, act_v_stack, ever_act
                else:
                    cs, vs, pool = fix_c_stack, fix_v_stack, ep_fix_idx

                for band in ["lt900km", "mid_900_1600km", "gt1600km"]:
                    bres = province_network_bootstrap_episode(
                        ep_years, cs, vs, None, pair_masks[band], pool, rng, n_boot=1000
                    )
                    if not bres.get("ok"):
                        continue
                    d_row = dict(
                        episode=ep_lbl,
                        disease=d,
                        version=ver,
                        definition=def_name,
                        distance_band=band,
                        n_prov_pool=len(pool),
                        n_yrs=bres["n_yrs"],
                        start_year=bres["start_year"],
                        end_year=bres["end_year"],
                        sync_start=round(bres["sync_start"], 4),
                        sync_start_ci_lo=round(bres["sync_start_ci_lo"], 4),
                        sync_start_ci_hi=round(bres["sync_start_ci_hi"], 4),
                        sync_end=round(bres["sync_end"], 4),
                        sync_end_ci_lo=round(bres["sync_end_ci_lo"], 4),
                        sync_end_ci_hi=round(bres["sync_end_ci_hi"], 4),
                        delta_sync=round(bres["delta_sync"], 4),
                        delta_ci_lo=round(bres["delta_ci_lo"], 4),
                        delta_ci_hi=round(bres["delta_ci_hi"], 4),
                        p_boot_delta=round(bres["p_boot_delta"], 4),
                        tau_sync=round(bres["tau_sync"], 4),
                        p_naive_tau=round(bres["p_naive_tau"], 5),
                        tau_ci_lo=round(bres["tau_ci_lo"], 4),
                        tau_ci_hi=round(bres["tau_ci_hi"], 4),
                        p_boot_tau=round(bres["p_boot_tau"], 4),
                    )
                    dist_rows.append(d_row)
                    boot_rows.append(d_row)

    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(OUT_DIR / "ct9_spatial_network_bootstrap_and_nulls.csv", index=False)
    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(OUT_DIR / "ct9_spatial_distance_stratified.csv", index=False)

    print(f"  Saved ct9_spatial_rolling_3defs.csv ({len(df_roll)} rows)")
    print(f"  Saved ct9_spatial_definitions_sensitivity.csv ({len(df_sens)} rows)")
    print(f"  Saved ct9_spatial_network_bootstrap_and_nulls.csv ({len(df_boot)} rows)")
    print(f"  Saved ct9_spatial_distance_stratified.csv ({len(df_dist)} rows)")
    return df_sens, df_boot, df_dist


# =============================================================================
# TASK 3: EXPANDED MULTI-PATHOGEN OxCGRT ROBUSTNESS & NEGATIVE CONTROLS
# =============================================================================
def run_task_3(
    df_pm15: pd.DataFrame,
    df_prov: pd.DataFrame,
    df_od20: pd.DataFrame,
    ox_prov: pd.DataFrame,
    df_pop: pd.DataFrame,
    rng: np.random.Generator,
):
    print("\n=== Running Task 3 (Expanded Multi-Pathogen OxCGRT Negative Controls & Robustness) ===")
    od_in = df_od20.groupby("residence_adcode")["persons"].sum()
    pop20 = df_pop[df_pop.year == 2020].set_index("adcode")["pop"]
    urb20 = df_pop[df_pop.year == 2020].set_index("adcode")["urb"]
    pop_piv = df_pop.pivot(index="adcode", columns="year", values="pop")
    pop_piv[2025] = pop_piv[2024]

    rows = []

    def eval_reg(
        disease: str,
        p_class: str,
        spec_name: str,
        outcome_name: str,
        exp_col: str,
        cov_cols: list[str],
        df_sub: pd.DataFrame,
    ):
        y = df_sub[outcome_name].values.astype(float)
        X = np.column_stack([np.ones(len(df_sub)), zscore(df_sub[exp_col].values)] + [zscore(df_sub[c].values) for c in cov_cols])
        res = ols_with_hc3(y, X)
        p_perm = freedman_lane_perm_p(y, X, target_col=1, rng=rng, n_perm=2000)

        # Leave-one-province-out jackknife
        n = len(df_sub)
        locs = df_sub["location"].values
        j_betas = np.empty(n)
        j_p_ols = np.empty(n)
        j_p_hc3 = np.empty(n)
        drop_map = {}
        for i in range(n):
            m = np.arange(n) != i
            Xi = np.column_stack(
                [np.ones(n - 1), zscore(df_sub[exp_col].values[m])]
                + [zscore(df_sub[c].values[m]) for c in cov_cols]
            )
            ri = ols_with_hc3(y[m], Xi)
            j_betas[i] = float(ri["beta"][1])
            j_p_ols[i] = float(ri["p_ols"][1])
            j_p_hc3[i] = float(ri["p_hc3"][1])
            drop_map[str(locs[i])] = (j_betas[i], j_p_ols[i], j_p_hc3[i])

        # Province whose removal causes largest absolute beta change
        delta_b = np.abs(j_betas - float(res["beta"][1]))
        infl_idx = int(np.argmax(delta_b))
        infl_loc = str(locs[infl_idx])

        def get_drop(name: str, idx_t: int) -> float:
            return round(drop_map[name][idx_t], 4) if name in drop_map else np.nan

        rows.append(
            dict(
                disease=disease,
                pathogen_class=p_class,
                specification=spec_name,
                outcome=outcome_name,
                exposure=exp_col,
                covariates="+".join(cov_cols),
                n_prov=n,
                r2=round(float(res["r2"]), 4),
                beta=round(float(res["beta"][1]), 4),
                se_ols=round(float(res["se_ols"][1]), 4),
                p_ols=round(float(res["p_ols"][1]), 5),
                se_hc3=round(float(res["se_hc3"][1]), 4),
                p_hc3=round(float(res["p_hc3"][1]), 5),
                p_perm_2000=round(p_perm, 4),
                jackknife_beta_min=round(float(np.min(j_betas)), 4),
                jackknife_beta_max=round(float(np.max(j_betas)), 4),
                jackknife_p_ols_min=round(float(np.min(j_p_ols)), 5),
                jackknife_p_ols_max=round(float(np.max(j_p_ols)), 5),
                jackknife_p_hc3_min=round(float(np.min(j_p_hc3)), 5),
                jackknife_p_hc3_max=round(float(np.max(j_p_hc3)), 5),
                most_influential_drop_prov=infl_loc,
                beta_drop_most_influential=round(float(j_betas[infl_idx]), 4),
                p_ols_drop_most_influential=round(float(j_p_ols[infl_idx]), 5),
                beta_drop_Shanghai=get_drop("Shanghai", 0),
                beta_drop_Xinjiang=get_drop("Xinjiang", 0),
                beta_drop_Tibet=get_drop("Tibet", 0),
                beta_drop_Yunnan=get_drop("Yunnan", 0),
            )
        )

    yrs5 = np.array([2015, 2016, 2017, 2018, 2019], dtype=float)
    for d, p_class in EIGHT_PATHOGENS:
        # Structural zero-case months omitted in PHSDC 2015-2017 (verified |sum_prov - sum_nat| = 0)
        sub_yr = (
            df_pm15[df_pm15.disease == d]
            .groupby(["adcode", "year"])["cases_strict"]
            .sum(min_count=1)
            .unstack()
            .reindex(index=df_prov.index, columns=range(2015, 2026))
            .fillna(0.0)
        )
        base1819 = sub_yr[[2018, 2019]].mean(axis=1)
        base1519 = sub_yr[[2015, 2016, 2017, 2018, 2019]].mean(axis=1)
        npi2022 = sub_yr[[2020, 2021, 2022]].mean(axis=1)
        post2325 = sub_yr[[2023, 2024, 2025]].mean(axis=1)

        # Pre-shock 2015-2019 linear log-incidence trend per province
        slopes = {}
        for a in sub_yr.index:
            rates = np.array([sub_yr.loc[a, yr] * 1e5 / float(pop_piv.loc[a, yr]) for yr in range(2015, 2020)])
            slopes[a] = float(np.polyfit(yrs5 - 2017.0, np.log(rates + 0.01), 1)[0])

        df_t = (
            pd.DataFrame(
                {
                    "base1819": base1819,
                    "base1519": base1519,
                    "npi": npi2022,
                    "post": post2325,
                    "pop20": pop20,
                    "log_pop20": np.log(pop20),
                    "urb20": urb20,
                    "lat": df_prov["lat"],
                    "lon": df_prov["lon"],
                    "od_in_share": od_in.reindex(df_prov.index).fillna(0.0) / pop20,
                    "pretrend_15_19": pd.Series(slopes),
                    "location": df_prov["location"],
                }
            )
            .join(ox_prov)
            .dropna()
        )
        df_t["log_supp_20_22_vs_18_19"] = np.log((df_t["npi"] + 0.5) / (df_t["base1819"] + 0.5))
        df_t["log_hyst_23_25_vs_18_19"] = np.log((df_t["post"] + 0.5) / (df_t["base1819"] + 0.5))
        df_t["log_hyst_23_25_vs_15_19"] = np.log((df_t["post"] + 0.5) / (df_t["base1519"] + 0.5))
        df_t["log_base_rate_18_19"] = np.log((df_t["base1819"] * 1e5 / df_t["pop20"]) + 0.01)
        df_t["log_base_rate_15_19"] = np.log((df_t["base1519"] * 1e5 / df_t["pop20"]) + 0.01)
        df_t["log_post_rate_23_25"] = np.log((df_t["post"] * 1e5 / df_t["pop20"]) + 0.01)

        # Match spec3 threshold (`base1819 >= 3`) for orig_spec3 replication, and use all 31 (or active>=1 for ECM/JE) for full 2015-2019 panel
        df_orig = df_t[df_t["base1819"] >= 3].copy()
        df_panel = df_t.copy() if d not in ("ECM", "JE") else df_t[df_t["base1519"] >= 1.0].copy()

        # (0) Exact replication of spec3 original specs (with HC3, perm, jackknife!)
        if len(df_orig) >= 12:
            eval_reg(d, p_class, "orig_spec3_replicated", "log_supp_20_22_vs_18_19", "str_20_22", ["urb20", "lon", "lat"], df_orig)
            eval_reg(d, p_class, "orig_spec3_replicated", "log_hyst_23_25_vs_18_19", "str_20_22", ["urb20", "lon", "lat"], df_orig)
            eval_reg(d, p_class, "orig_spec3_ratio_free", "log_post_rate_23_25", "str_20_22", ["log_base_rate_18_19", "urb20", "lon", "lat"], df_orig)
            eval_reg(d, p_class, "orig_spec3_plus_pretrend", "log_hyst_23_25_vs_18_19", "str_20_22", ["urb20", "lon", "lat", "pretrend_15_19"], df_orig)

        # (i) New Baseline spec: str_20_22 adjusting for 2015-2019 incidence, log pop, urbanization, OD inflow
        base_covs = ["log_base_rate_15_19", "log_pop20", "urb20", "od_in_share"]
        for out_col in ["log_supp_20_22_vs_18_19", "log_hyst_23_25_vs_18_19", "log_hyst_23_25_vs_15_19", "log_post_rate_23_25"]:
            eval_reg(d, p_class, "baseline_15_19_covs", out_col, "str_20_22", base_covs, df_panel)

        # (ii) Adding pre-shock 2015-2019 linear incidence trend + placebo check
        trend_covs = base_covs + ["pretrend_15_19"]
        for out_col in ["log_supp_20_22_vs_18_19", "log_hyst_23_25_vs_18_19", "log_hyst_23_25_vs_15_19", "log_post_rate_23_25"]:
            eval_reg(d, p_class, "baseline_plus_pretrend", out_col, "str_20_22", trend_covs, df_panel)
        eval_reg(d, p_class, "placebo_pretrend_balance", "pretrend_15_19", "str_20_22", ["log_pop20", "urb20", "od_in_share"], df_panel)

        # (iii) Alternative exposure metrics (school_closing, high_str_days >= 70, str_2022)
        for alt_exp in ["sch_20_22", "high_str_days", "str_2022"]:
            # Under both new baseline covariates and original spec3 covariates for core outcomes
            for out_col in ["log_supp_20_22_vs_18_19", "log_hyst_23_25_vs_18_19", "log_post_rate_23_25"]:
                eval_reg(d, p_class, f"alt_exp_{alt_exp}_basecovs", out_col, alt_exp, base_covs, df_panel)
            if len(df_orig) >= 12 and d in ("Measles", "Hepatitis A", "JE", "Hepatitis B", "Rubella", "Mumps", "Pertussis"):
                eval_reg(d, p_class, f"alt_exp_{alt_exp}_origcovs", "log_supp_20_22_vs_18_19", alt_exp, ["urb20", "lon", "lat"], df_orig)
                eval_reg(d, p_class, f"alt_exp_{alt_exp}_origcovs", "log_hyst_23_25_vs_18_19", alt_exp, ["urb20", "lon", "lat"], df_orig)

    df_ox_out = pd.DataFrame(rows)
    df_ox_out.to_csv(OUT_DIR / "ct9_oxcgrt_hysteresis_robustness.csv", index=False)
    print(f"  Saved ct9_oxcgrt_hysteresis_robustness.csv ({len(df_ox_out)} rows)")
    return df_ox_out


# =============================================================================
# TASK 4: EXPANDED PERTUSSIS WAVEFRONT MULTIVARIABLE & SPATIAL AUDIT
# =============================================================================
def run_task_4(
    df_pm15: pd.DataFrame,
    df_prov: pd.DataFrame,
    df_pop: pd.DataFrame,
    df_nbr: pd.DataFrame,
    rng: np.random.Generator,
):
    print("\n=== Running Task 4 (Pertussis Wavefront Multivariable, Permutation & Moran's I Audit) ===")
    wf = pd.read_csv(SPEC_TAB / "spec3_pertussis_wavefront_31prov.csv")
    wf["adcode"] = wf["adcode"].astype(str)

    pop20 = df_pop[df_pop.year == 2020].set_index("adcode")["pop"]
    pert_pre = (
        df_pm15[(df_pm15.disease == "Pertussis") & df_pm15.year.between(2015, 2019)]
        .groupby("adcode")["cases_strict"]
        .sum()
        / 5.0
    )
    wf["pre_inc_1519"] = wf["adcode"].map(lambda a: float(pert_pre.get(a, 0.0) * 1e5 / float(pop20.loc[a])))
    wf["log_pre_inc_1519"] = np.log(wf["pre_inc_1519"] + 0.01)

    # Precompute neighbor pairs (undirected, including Hainan <-> Guangdong)
    nbr_pairs = set()
    for _, r in df_nbr.iterrows():
        a, b = str(r["source_adcode"]), str(r["target_adcode"])
        nbr_pairs.add((a, b))
        nbr_pairs.add((b, a))

    def build_spatial_weights(sub_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        codes = sub_df["adcode"].tolist()
        n = len(codes)
        w_inv = np.zeros((n, n), dtype=float)
        w_con = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                dkm = haversine_km(
                    float(sub_df["lat"].iloc[i]),
                    float(sub_df["lon"].iloc[i]),
                    float(sub_df["lat"].iloc[j]),
                    float(sub_df["lon"].iloc[j]),
                )
                w_inv[i, j] = 1.0 / max(dkm, 50.0)
                if (codes[i], codes[j]) in nbr_pairs:
                    w_con[i, j] = 1.0
        # Row-standardize where row sum > 0
        rs_inv = w_inv.sum(axis=1, keepdims=True)
        w_inv = np.divide(w_inv, np.where(rs_inv > 0, rs_inv, 1.0))
        rs_con = w_con.sum(axis=1, keepdims=True)
        w_con = np.divide(w_con, np.where(rs_con > 0, rs_con, 1.0))
        return w_inv, w_con

    subsets = [
        ("All_31_provinces", wf.copy()),
        ("Excl_NE_Jilin_Liaoning_n29", wf[~wf["location"].isin(["Jilin", "Liaoning"])].copy()),
        ("Excl_NE_and_Tibet_n28", wf[~wf["location"].isin(["Jilin", "Liaoning", "Tibet"])].copy()),
    ]

    model_specs = [
        ("full_multivar_lon", ["lon", "lat", "urban_2023", "od_in_share", "str_2022", "log_pre_inc_1519"]),
        ("full_multivar_distwest", ["dist_westward_km", "lat", "urban_2023", "od_in_share", "str_2022", "log_pre_inc_1519"]),
        ("head_to_head_lon_urb", ["lon", "urban_2023"]),
        ("head_to_head_distwest_urb", ["dist_westward_km", "urban_2023"]),
        ("bivariate_lon", ["lon"]),
        ("bivariate_distwest", ["dist_westward_km"]),
        ("bivariate_urban", ["urban_2023"]),
        ("bivariate_lat", ["lat"]),
        ("bivariate_od_in_share", ["od_in_share"]),
        ("bivariate_str_2022", ["str_2022"]),
        ("bivariate_log_pre_inc", ["log_pre_inc_1519"]),
    ]

    wf_rows = []
    for sub_lbl, sub_df in subsets:
        sub_df = sub_df.reset_index(drop=True)
        w_inv, w_con = build_spatial_weights(sub_df)
        n = len(sub_df)

        for tgt in ["com_mo", "peak_mo", "onset_50pct_mo"]:
            y = sub_df[tgt].values.astype(float)
            m_raw_inv, p_raw_inv_2s, p_raw_inv_pos = morans_i_perm(y, w_inv, rng, n_perm=2000)
            m_raw_con, p_raw_con_2s, p_raw_con_pos = morans_i_perm(y, w_con, rng, n_perm=2000)

            for m_lbl, pred_cols in model_specs:
                X_preds = np.column_stack([zscore(sub_df[c].values) for c in pred_cols])
                X = np.column_stack([np.ones(n), X_preds])
                res = ols_with_hc3(y, X)
                vifs = compute_vif(X_preds)

                # Moran's I on OLS residuals
                m_res_inv, p_res_inv_2s, p_res_inv_pos = morans_i_perm(res["resid"], w_inv, rng, n_perm=2000)
                m_res_con, p_res_con_2s, p_res_con_pos = morans_i_perm(res["resid"], w_con, rng, n_perm=2000)

                for j, pcol in enumerate(pred_cols):
                    col_idx = j + 1
                    p_perm = freedman_lane_perm_p(y, X, target_col=col_idx, rng=rng, n_perm=2000)

                    # Jackknife on this predictor
                    j_b = np.empty(n)
                    j_p = np.empty(n)
                    for i in range(n):
                        msk = np.arange(n) != i
                        Xi = np.column_stack([np.ones(n - 1)] + [zscore(sub_df[c].values[msk]) for c in pred_cols])
                        ri = ols_with_hc3(y[msk], Xi)
                        j_b[i] = float(ri["beta"][col_idx])
                        j_p[i] = float(ri["p_ols"][col_idx])

                    wf_rows.append(
                        dict(
                            subset=sub_lbl,
                            n_prov=n,
                            timing_metric=tgt,
                            model_spec=m_lbl,
                            predictor=pcol,
                            r2=round(float(res["r2"]), 4),
                            adj_r2=round(float(res["adj_r2"]), 4),
                            beta_std=round(float(res["beta"][col_idx]), 4),
                            se_ols=round(float(res["se_ols"][col_idx]), 4),
                            p_ols=round(float(res["p_ols"][col_idx]), 5),
                            se_hc3=round(float(res["se_hc3"][col_idx]), 4),
                            p_hc3=round(float(res["p_hc3"][col_idx]), 5),
                            p_perm_2000=round(p_perm, 4),
                            vif=round(float(vifs[j]), 2),
                            jackknife_beta_min=round(float(np.min(j_b)), 4),
                            jackknife_beta_max=round(float(np.max(j_b)), 4),
                            jackknife_p_ols_max=round(float(np.max(j_p)), 5),
                            moran_I_raw_invdist=round(m_raw_inv, 4),
                            moran_p_raw_invdist=round(p_raw_inv_2s, 4),
                            moran_I_raw_contig=round(m_raw_con, 4),
                            moran_p_raw_contig=round(p_raw_con_2s, 4),
                            moran_I_resid_invdist=round(m_res_inv, 4),
                            moran_p_resid_invdist=round(p_res_inv_2s, 4),
                            moran_I_resid_contig=round(m_res_con, 4),
                            moran_p_resid_contig=round(p_res_con_2s, 4),
                        )
                    )

    df_wf_out = pd.DataFrame(wf_rows)
    df_wf_out.to_csv(OUT_DIR / "ct9_wavefront_rigor.csv", index=False)
    print(f"  Saved ct9_wavefront_rigor.csv ({len(df_wf_out)} rows)")
    return df_wf_out


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def main():
    rng = np.random.default_rng(20260409)
    conn = sqlite3.connect(DB_PATH)

    df_pm = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict, cases_augmented
        FROM case_province_month
        WHERE scope = 'province' AND year >= 1980
          AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    df_pm["ym"] = df_pm["year"] * 100 + df_pm["month"]

    df_pm15 = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope = 'province' AND year BETWEEN 2015 AND 2025
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    df_prov = pd.read_sql_query(
        """
        SELECT adcode, location, region,
               population_latitude_2010 AS lat, population_longitude_2010 AS lon
        FROM dim_province WHERE scope = 'province'
        """,
        conn,
    ).set_index("adcode")
    df_od20 = pd.read_sql_query(
        "SELECT hukou_adcode, residence_adcode, persons FROM mobility_census_od WHERE structural_diagonal = 0 AND year = 2020",
        conn,
    )
    df_ox_daily = pd.read_sql_query(
        "SELECT adcode, date, stringency, school_closing FROM policy_daily_2020_2022",
        conn,
    )
    df_pop = pd.read_sql_query(
        "SELECT adcode, year, population_year_end_persons AS pop, urban_share_pct AS urb FROM cov_province_year WHERE year BETWEEN 2015 AND 2024",
        conn,
    )
    df_nbr = pd.read_sql_query(
        "SELECT source_adcode, target_adcode FROM dim_province_neighbor",
        conn,
    )
    conn.close()

    df_ox_daily["year"] = pd.to_datetime(df_ox_daily["date"]).dt.year
    ox_prov = (
        df_ox_daily.groupby("adcode")
        .agg(
            str_20_22=("stringency", "mean"),
            sch_20_22=("school_closing", "mean"),
            high_str_days=("stringency", lambda s: int((s >= 70).sum())),
        )
        .join(
            df_ox_daily[df_ox_daily.year == 2022]
            .groupby("adcode")
            .agg(str_2022=("stringency", "mean"))
        )
    )

    df_sens, df_boot, df_dist = run_tasks_1_and_2(df_pm, df_prov, rng)
    df_ox_out = run_task_3(df_pm15, df_prov, df_od20, ox_prov, df_pop, rng)
    df_wf_out = run_task_4(df_pm15, df_prov, df_pop, df_nbr, rng)

    print("\n================ CONCISE VERIFICATION SUMMARY ================")
    print("\n[Task 1] Strict-panel episode Kendall tau across definitions:")
    piv_t1 = df_sens[df_sens.version == "strict"].pivot(index="episode", columns="definition", values="tau_sync")
    print(piv_t1[["active_sigma12", "active_sigma18", "active_ge12nz_sigma12", "fixed_panel_zero0", "volume_weighted"]].to_string())

    print("\n[Task 2] Strict-panel Network Bootstrap, Circular-Shift & IAAFT (distance_band='all', active_sigma12 & fixed_panel_zero0):")
    b_show = df_boot[
        (df_boot.version == "strict")
        & (df_boot.distance_band == "all")
        & (df_boot.definition.isin(["active_sigma12", "fixed_panel_zero0"]))
    ][
        [
            "episode",
            "definition",
            "sync_end",
            "delta_sync",
            "p_boot_delta",
            "tau_sync",
            "tau_ci_lo",
            "tau_ci_hi",
            "p_boot_tau",
            "circ_resid_p_end",
            "circ_yr_p_end",
            "p_iaaft_tau",
            "nonoverlap_tau_mean",
        ]
    ]
    print(b_show.to_string(index=False))

    print("\n[Task 3] OxCGRT Stringency Audit — Measles vs Negative Controls:")
    ox_show = df_ox_out[
        df_ox_out.specification.isin(["orig_spec3_replicated", "baseline_15_19_covs", "baseline_plus_pretrend", "placebo_pretrend_balance"])
        & df_ox_out.outcome.isin(["log_supp_20_22_vs_18_19", "log_hyst_23_25_vs_18_19", "log_post_rate_23_25", "pretrend_15_19"])
    ][
        ["disease", "specification", "outcome", "n_prov", "beta", "p_ols", "p_hc3", "p_perm_2000", "jackknife_beta_min", "jackknife_beta_max", "most_influential_drop_prov"]
    ]
    print(ox_show[ox_show.disease.isin(["Measles", "Hepatitis A", "JE", "Hepatitis B", "Rubella"])].to_string(index=False))

    print("\n[Task 4] Pertussis Wavefront Multivariable & Moran's I:")
    wf_show = df_wf_out[
        df_wf_out.model_spec.isin(["full_multivar_lon", "head_to_head_lon_urb"])
        & df_wf_out.predictor.isin(["lon", "urban_2023", "str_2022", "od_in_share", "log_pre_inc_1519"])
    ][
        ["subset", "timing_metric", "model_spec", "predictor", "r2", "beta_std", "p_ols", "p_hc3", "p_perm_2000", "vif", "moran_I_raw_invdist", "moran_p_raw_invdist", "moran_I_resid_invdist", "moran_p_resid_invdist"]
    ]
    print(wf_show.to_string(index=False))


if __name__ == "__main__":
    main()
