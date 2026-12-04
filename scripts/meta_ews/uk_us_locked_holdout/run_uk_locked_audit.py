#!/usr/bin/env python3
"""
Strict Zero-Retraining UK Eligibility Audit & Native-Resolution Multi-Family EWS Diagnostic.

Governance & Protocol Rules:
1. NEVER retrains, edits, or refits ANY frozen Phase 1 model (`frozen_locked_bundle.pkl`)
   or threshold (`frozen_thresholds.json`).
2. NEVER interpolates quarterly/annual counts into monthly counts, and NEVER forces
   <48-month series (12m NOIDs, 27m UKHSA monthly pertussis, 36m UKHSA monthly measles)
   into frozen 60-month monthly meta-learners (dimensional & baseline mismatch).
3. Audits all 6 UK streams against the locked 60-month monthly eligibility gate & <200/yr
   scaling floor.
4. Evaluates strictly resolution-native, zero-look-ahead multi-family single indicators
   (CSD, Information/Nonlinear, Epi Growth, plus 9-region Masuda spatial metrics) on:
   (a) UKHSA England Quarterly Pertussis (2012Q1-2026Q2, 58 quarters, 20-quarter = 5-yr window);
   (b) UKHSA England + 9-Region Weekly Measles (2023-09-25 to 2026-10-05, 159 lag-free weeks,
       52-week = 1-yr exploratory window).
5. Runs strict bit-for-bit zero-look-ahead future-perturbation audits (`max |diff| == 0.0`).
"""

import os
import sys
import json
import glob
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau, skew
from scipy.ndimage import gaussian_filter1d

BASE_DIR = "/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/meta_ews"
OUT_DIR = os.path.join(BASE_DIR, "uk_us_locked_holdout")
UK_IN_DIR = "/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/ext_validation/input/uk"

sys.path.insert(0, BASE_DIR)
from indicators import (
    fast_spearman_ar1,
    fast_pearson_lag_k,
    permutation_entropy_inv,
    sample_entropy_inv,
)


def _native_spectral_reddening(x: np.ndarray) -> float:
    """Resolution-native log spectral reddening ratio (low <= 1/6 vs high >= 1/4 cycles/step)."""
    xc = x - np.mean(x)
    if np.std(xc) < 1e-10 or len(xc) < 12:
        return 0.0
    freqs = np.fft.rfftfreq(len(xc), d=1.0)
    pwr = np.abs(np.fft.rfft(xc)) ** 2
    low = pwr[(freqs > 0) & (freqs <= 1.0 / 6.0)].sum()
    high = pwr[freqs >= 1.0 / 4.0].sum()
    return float(np.log((low + 1e-9) / (high + 1e-9)))


def _native_dfa_alpha(x: np.ndarray) -> float:
    """Resolution-native DFA-1 scaling exponent alpha (handles both N=20 quarterly and N=52 weekly)."""
    n = len(x)
    if n < 16 or np.std(x) < 1e-12:
        return 0.5
    y = np.cumsum(x - float(np.mean(x)))
    cand = (4, 5, 6, 8, 10) if n < 30 else (4, 6, 8, 10, 12, 15, 20)
    scales = [s for s in cand if s <= max(n // 2, 4) and (n // s) >= 2]
    if len(scales) < 3:
        return 0.5
    log_s, log_f = [], []
    for s in scales:
        nb = n // s
        t_seg = np.arange(s, dtype=float)
        t_c = t_seg - t_seg.mean()
        t_ss = float(np.dot(t_c, t_c))
        seg_f = y[: nb * s].reshape(nb, s)
        seg_b = y[n - nb * s :].reshape(nb, s)
        segs = np.vstack([seg_f, seg_b])
        means = segs.mean(axis=1, keepdims=True)
        slopes = ((segs - means) @ t_c) / t_ss
        pred = means + slopes[:, None] * t_c[None, :]
        rms2 = float(np.mean((segs - pred) ** 2))
        log_s.append(np.log(float(s)))
        log_f.append(0.5 * np.log(rms2 + 1e-18))
    slope = float(np.polyfit(np.array(log_s), np.array(log_f), 1)[0])
    return float(np.clip(slope, 0.0, 2.5))


def _native_multilag_recovery(x: np.ndarray) -> float:
    """Exact Phase 1 multi-lag AR1-AR3 exponential recovery rate (-kappa_hat anchored at rho_0=1)."""
    rhos = [fast_pearson_lag_k(x, 1), fast_pearson_lag_k(x, 2), fast_pearson_lag_k(x, 3)]
    if not all(np.isfinite(rk) for rk in rhos):
        return 0.0
    num = sum(k * np.log(max(rk, 0.02)) for k, rk in enumerate(rhos, start=1))
    return float(num / 14.0)


# ---------------------------------------------------------------------------
# Resolution-Native Causal Detrending & Multi-Family Single Indicators
# ---------------------------------------------------------------------------

def causal_detrend_window(log_y: np.ndarray, period: int, mode: str = "linear_harm") -> np.ndarray:
    """Strictly within-window causal detrending (uses ONLY current window values)."""
    n = len(log_y)
    t = np.arange(n, dtype=float)
    t_c = (t - t.mean()) / max(t.std(), 1e-8)
    if mode == "linear_harm":
        if period == 4:  # quarterly: annual fundamental (4) + Nyquist (2)
            X = np.column_stack([
                np.ones(n), t_c,
                np.cos(2 * np.pi * t / 4.0), np.sin(2 * np.pi * t / 4.0),
                np.cos(np.pi * t),
            ])
        elif period == 52:  # weekly: 1st + 2nd annual harmonics
            X = np.column_stack([
                np.ones(n), t_c,
                np.cos(2 * np.pi * t / 52.1775), np.sin(2 * np.pi * t / 52.1775),
                np.cos(4 * np.pi * t / 52.1775), np.sin(4 * np.pi * t / 52.1775),
            ])
        else:
            X = np.column_stack([np.ones(n), t_c])
        beta, _, _, _ = np.linalg.lstsq(X, log_y, rcond=None)
        return log_y - X @ beta
    elif mode == "gauss":
        sigma = 2.0 if period == 4 else (10.0 if period == 52 else 4.0)
        smooth = gaussian_filter1d(log_y, sigma=sigma, mode="nearest")
        return log_y - smooth
    else:
        raise ValueError(f"Unknown detrend mode: {mode}")


def compute_native_window_indicators(raw_w: np.ndarray, period: int) -> dict:
    """Compute strictly zero-look-ahead multi-family indicators on a single native window."""
    y = np.asarray(raw_w, dtype=float)
    n = len(y)
    ly = np.log1p(np.maximum(y, 0.0))

    r_lin = causal_detrend_window(ly, period=period, mode="linear_harm")
    r_g = causal_detrend_window(ly, period=period, mode="gauss")

    # Classical CSD
    def _ar1_sp(r):
        if np.std(r[:-1]) < 1e-12 or np.std(r[1:]) < 1e-12:
            return 0.0
        val = spearmanr(r[:-1], r[1:]).statistic
        return 0.0 if not np.isfinite(val) else float(val)

    def _ar1_pr(r):
        if np.std(r[:-1]) < 1e-12 or np.std(r[1:]) < 1e-12:
            return 0.0
        val = np.corrcoef(r[:-1], r[1:])[0, 1]
        return 0.0 if not np.isfinite(val) else float(val)

    ar1_sp = fast_spearman_ar1(r_lin)
    ar1_sp = 0.0 if not np.isfinite(ar1_sp) else float(ar1_sp)
    ar1_sp_g = fast_spearman_ar1(r_g)
    ar1_sp_g = 0.0 if not np.isfinite(ar1_sp_g) else float(ar1_sp_g)
    ar1_pr = fast_pearson_lag_k(r_lin, 1)
    ar1_pr = 0.0 if not np.isfinite(ar1_pr) else float(ar1_pr)
    red_lin = _native_spectral_reddening(r_lin)
    red_g = _native_spectral_reddening(r_g)
    var_lin = float(np.log(np.var(r_lin, ddof=1) + 1e-4))
    sk_lin = float(np.clip(skew(r_lin, bias=False), -5.0, 5.0)) if np.std(r_lin) > 1e-12 else 0.0
    ml_rec = _native_multilag_recovery(r_lin)

    # Info / Nonlinear (oriented higher = more critical / persistent)
    pe_inv = permutation_entropy_inv(r_lin, order=3, delay=1)
    pe_inv = 0.0 if not np.isfinite(pe_inv) else float(pe_inv)
    se_inv = sample_entropy_inv(r_lin, m=2, r_frac=0.30)
    se_inv = 0.0 if not np.isfinite(se_inv) else float(se_inv)
    dfa_a = _native_dfa_alpha(r_lin)
    fano = float(np.log10(max(np.var(y, ddof=1) / (np.mean(y) + 1e-6), 0.0) + 1.0))
    active_frac = float(np.mean(y > 0))

    # Epi growth & curvature (annualized rate = slope * period)
    t_yr = np.arange(n, dtype=float) / float(period)
    t_yr = t_yr - t_yr.mean()
    X1 = np.column_stack([np.ones(n), t_yr])
    b1, _, _, _ = np.linalg.lstsq(X1, ly, rcond=None)
    log_gr = float(b1[1])
    X2 = np.column_stack([np.ones(n), t_yr, t_yr ** 2])
    b2, _, _, _ = np.linalg.lstsq(X2, ly, rcond=None)
    log_curv = float(2.0 * b2[2])

    ann_rate = float(np.mean(y) * period)

    return {
        "ann_cases_window": ann_rate,
        "below_200_yr": bool(ann_rate < 200.0),
        "csd_ar1_spearman": ar1_sp,
        "csd_ar1_spearman_wgauss": ar1_sp_g,
        "csd_ar1_pearson": ar1_pr,
        "csd_reddening": red_lin,
        "csd_reddening_wgauss": red_g,
        "csd_variance": var_lin,
        "csd_skewness": sk_lin,
        "csd_multilag_recovery": ml_rec,
        "info_perm_entropy_inv": pe_inv,
        "info_sample_entropy_inv": se_inv,
        "info_dfa_alpha": dfa_a,
        "info_fano_log": fano,
        "info_active_frac": active_frac,
        "epi_log_growth_rate": log_gr,
        "epi_log_curvature": log_curv,
    }


def compute_spatial_window_metrics(mat_w: np.ndarray, period: int, detrend: bool = True) -> dict:
    """
    Strictly zero-look-ahead Masuda-style multi-node spatial indicators on a (T, M) panel window.
    mat_w: shape (win_len, n_regions) raw counts.
    """
    T, M = mat_w.shape
    lmat = np.log1p(np.maximum(mat_w, 0.0))
    if detrend:
        rmat = np.column_stack([causal_detrend_window(lmat[:, j], period=period, mode="linear_harm") for j in range(M)])
    else:
        rmat = lmat.copy()

    # Valid (non-constant) regions inside current window
    stds = np.std(rmat, axis=0)
    valid = stds > 1e-10
    n_valid = int(np.sum(valid))
    if n_valid < 3:
        return {
            "n_valid_regions": n_valid,
            "sp_fixed_sync": np.nan,
            "sp_dominant_eig_share": np.nan,
            "sp_node_mixed_ar1": np.nan,
            "sp_node_mixed_var": np.nan,
        }

    R = rmat[:, valid]
    # Pairwise Spearman correlation matrix
    C = spearmanr(R, axis=0).statistic
    if np.ndim(C) == 0:
        C = np.array([[1.0]])
    C = np.nan_to_num(C, nan=0.0)
    np.fill_diagonal(C, 1.0)

    k = C.shape[0]
    iu = np.triu_indices(k, k=1)
    fixed_sync = float(np.mean(C[iu]))

    # Dominant eigenvalue share (lambda_1 - 1)/(k - 1), matching Phase 1 indicators.py exactly
    eigvals = np.linalg.eigvalsh(C)
    dom_eig = float(np.clip((np.max(eigvals) - 1.0) / max(k - 1, 1), 0.0, 1.0))

    # Masuda node-mixed AR(1) & variance: weighted by dominant eigenvector loadings (absolute, unit-sum)
    evals, evecs = np.linalg.eigh(C)
    v1 = np.abs(evecs[:, -1])
    w = v1 / max(np.sum(v1), 1e-12)

    node_ar1s = []
    node_vars = []
    for j in range(k):
        rj = R[:, j]
        if np.std(rj[:-1]) > 1e-12 and np.std(rj[1:]) > 1e-12:
            a1 = spearmanr(rj[:-1], rj[1:]).statistic
            a1 = 0.0 if not np.isfinite(a1) else float(a1)
        else:
            a1 = 0.0
        node_ar1s.append(a1)
        node_vars.append(float(np.log(np.var(rj) + 1e-6)))

    nm_ar1 = float(np.sum(w * np.asarray(node_ar1s)))
    nm_var = float(np.sum(w * np.asarray(node_vars)))

    return {
        "n_valid_regions": n_valid,
        "sp_fixed_sync": fixed_sync,
        "sp_dominant_eig_share": dom_eig,
        "sp_node_mixed_ar1": nm_ar1,
        "sp_node_mixed_var": nm_var,
    }


# ---------------------------------------------------------------------------
# IAAFT Surrogate Test & Region-Network Bootstrap
# ---------------------------------------------------------------------------

def iaaft_surrogate(x: np.ndarray, rng: np.random.Generator, n_iter: int = 40) -> np.ndarray:
    """Iterative Amplitude Adjusted Fourier Transform surrogate (preserves spectrum & marginal dist)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    x_sorted = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    s = rng.permutation(x)
    for _ in range(n_iter):
        S = np.fft.rfft(s)
        phases = np.angle(S)
        s_spec = np.fft.irfft(amp * np.exp(1j * phases), n=n)
        order = np.argsort(s_spec)
        s_new = np.empty(n, dtype=float)
        s_new[order] = x_sorted
        if np.allclose(s_new, s, atol=1e-10):
            break
        s = s_new
    return s


def run_iaaft_trend_test(raw_full: np.ndarray, win_len: int, period: int,
                         ep_indices: np.ndarray, metrics: list,
                         n_surr: int = 300, seed: int = 42) -> dict:
    """
    Generate IAAFT surrogates on log1p(raw_full) preserving amplitude & spectrum,
    recompute strictly causal trailing windows on each surrogate, and compute two-sided
    IAAFT P-values for Kendall's tau over ep_indices.
    """
    rng = np.random.default_rng(seed)
    log_full = np.log1p(np.maximum(raw_full, 0.0))

    # Observed rolling values & taus
    obs_rows = [compute_native_window_indicators(raw_full[i - win_len + 1: i + 1], period=period)
                for i in ep_indices]
    obs_df = pd.DataFrame(obs_rows)
    t_idx = np.arange(len(ep_indices), dtype=float)

    obs_tau = {}
    obs_p_k = {}
    for m in metrics:
        vals = obs_df[m].to_numpy(dtype=float)
        if np.nanstd(vals) < 1e-12:
            obs_tau[m], obs_p_k[m] = 0.0, 1.0
        else:
            res = kendalltau(t_idx, vals)
            obs_tau[m] = float(res.statistic) if np.isfinite(res.statistic) else 0.0
            obs_p_k[m] = float(res.pvalue) if np.isfinite(res.pvalue) else 1.0

    # Surrogate distribution
    surr_taus = {m: np.zeros(n_surr, dtype=float) for m in metrics}
    for s_i in range(n_surr):
        s_log = iaaft_surrogate(log_full, rng=rng, n_iter=30)
        s_raw = np.expm1(np.maximum(s_log, 0.0))
        s_rows = [compute_native_window_indicators(s_raw[i - win_len + 1: i + 1], period=period)
                  for i in ep_indices]
        s_df = pd.DataFrame(s_rows)
        for m in metrics:
            sv = s_df[m].to_numpy(dtype=float)
            if np.nanstd(sv) < 1e-12:
                surr_taus[m][s_i] = 0.0
            else:
                st = kendalltau(t_idx, sv).statistic
                surr_taus[m][s_i] = float(st) if np.isfinite(st) else 0.0

    out = {}
    for m in metrics:
        vals = obs_df[m].to_numpy(dtype=float)
        ot = obs_tau[m]
        p_iaaft = float((1 + np.sum(np.abs(surr_taus[m]) >= abs(ot))) / (n_surr + 1))
        out[m] = {
            "val_start": float(vals[0]),
            "val_end": float(vals[-1]),
            "median": float(np.median(vals)),
            "tau": ot,
            "p_kendall": obs_p_k[m],
            "p_iaaft": p_iaaft,
        }
    return out


def run_region_network_bootstrap(mat_full: np.ndarray, win_len: int, period: int,
                                 ep_indices: np.ndarray, detrend: bool,
                                 n_boot: int = 1000, seed: int = 123) -> dict:
    """
    1,000-replicate region-resampling bootstrap over the M regions (matching US 51-state
    network bootstrap protocol) for all 4 Masuda spatial metrics.
    """
    rng = np.random.default_rng(seed)
    M = mat_full.shape[1]
    sp_metrics = ["sp_fixed_sync", "sp_dominant_eig_share", "sp_node_mixed_ar1", "sp_node_mixed_var"]
    t_idx = np.arange(len(ep_indices), dtype=float)

    # Precompute exact per-window M x M Spearman corr matrix + M-length node AR1 & log-var vectors ONCE!
    # Resampling columns with replacement from precomputed C_full, node_ar1, node_var is 100% mathematically identical
    # and ~1000x faster than recomputing Spearman correlations inside the 1,000-replicate bootstrap loop.
    win_cache = []
    for idx in ep_indices:
        sub = mat_full[idx - win_len + 1: idx + 1, :]
        lsub = np.log1p(np.maximum(sub, 0.0))
        if detrend:
            rsub = np.column_stack([causal_detrend_window(lsub[:, j], period=period, mode="linear_harm")
                                    for j in range(M)])
        else:
            rsub = lsub
        stds = np.std(rsub, axis=0)
        valid_mask = stds > 1e-10
        C_full = np.eye(M, dtype=float)
        if np.sum(valid_mask) >= 2:
            Cv = spearmanr(rsub[:, valid_mask], axis=0).statistic
            if np.ndim(Cv) == 0:
                Cv = np.array([[1.0]])
            Cv = np.nan_to_num(Cv, nan=0.0)
            np.fill_diagonal(Cv, 1.0)
            v_idx = np.where(valid_mask)[0]
            C_full[np.ix_(v_idx, v_idx)] = Cv
        a1_full = np.zeros(M, dtype=float)
        v_full = np.zeros(M, dtype=float)
        for j in range(M):
            rj = rsub[:, j]
            if valid_mask[j]:
                a1 = fast_spearman_ar1(rj)
                a1_full[j] = 0.0 if not np.isfinite(a1) else float(a1)
            v_full[j] = float(np.log(np.var(rj, ddof=1) + 1e-4))
        win_cache.append((valid_mask, C_full, a1_full, v_full))

    def _score_panel(region_cols):
        series = {m: [] for m in sp_metrics}
        for valid_mask, C_full, a1_full, v_full in win_cache:
            cols_v = region_cols[valid_mask[region_cols]]
            k = len(cols_v)
            if k < 3:
                for m in sp_metrics:
                    series[m].append(np.nan)
                continue
            C = C_full[np.ix_(cols_v, cols_v)]
            iu = np.triu_indices(k, k=1)
            series["sp_fixed_sync"].append(float(np.mean(C[iu])))
            evals, evecs = np.linalg.eigh(C)
            series["sp_dominant_eig_share"].append(float(np.clip((np.max(evals) - 1.0) / max(k - 1, 1), 0.0, 1.0)))
            v1 = np.abs(evecs[:, -1])
            w = v1 / max(np.sum(v1), 1e-12)
            series["sp_node_mixed_ar1"].append(float(np.dot(w, a1_full[cols_v])))
            series["sp_node_mixed_var"].append(float(np.dot(w, v_full[cols_v])))
        return series

    obs_series = _score_panel(np.arange(M))
    obs_taus = {}
    for m in sp_metrics:
        v = np.asarray(obs_series[m], dtype=float)
        ok = np.isfinite(v)
        if ok.sum() < 5 or np.std(v[ok]) < 1e-12:
            obs_taus[m] = 0.0
        else:
            obs_taus[m] = float(kendalltau(t_idx[ok], v[ok]).statistic)

    boot_taus = {m: np.zeros(n_boot, dtype=float) for m in sp_metrics}
    for b in range(n_boot):
        # Resample M regions with replacement; ensure at least 3 distinct regions
        cols = rng.integers(0, M, size=M)
        while len(np.unique(cols)) < 3:
            cols = rng.integers(0, M, size=M)
        # Use unique indices with multiplicity weighting via columns directly
        bs = _score_panel(cols)
        for m in sp_metrics:
            v = np.asarray(bs[m], dtype=float)
            ok = np.isfinite(v)
            if ok.sum() < 5 or np.std(v[ok]) < 1e-12:
                boot_taus[m][b] = 0.0
            else:
                bt = kendalltau(t_idx[ok], v[ok]).statistic
                boot_taus[m][b] = float(bt) if np.isfinite(bt) else 0.0

    res = {}
    for m in sp_metrics:
        v = np.asarray(obs_series[m], dtype=float)
        ot = obs_taus[m]
        bt = boot_taus[m]
        ci_lo, ci_hi = float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))
        # Two-sided bootstrap p-value against tau=0
        p_pos = np.mean(bt >= 0.0)
        p_neg = np.mean(bt <= 0.0)
        p_boot = float(min(1.0, 2.0 * min(p_pos, p_neg)))
        if p_boot == 0.0:
            p_boot = float(1.0 / (n_boot + 1))
        res[m] = {
            "val_start": float(v[0]),
            "val_end": float(v[-1]),
            "tau": ot,
            "boot_ci_lo": ci_lo,
            "boot_ci_hi": ci_hi,
            "p_boot": p_boot,
        }
    return res


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("=" * 78)
    print("UK LOCKED ELIGIBILITY AUDIT & NATIVE-RESOLUTION MULTI-FAMILY EWS DIAGNOSTIC")
    print("=" * 78)

    # 1. Complete 6-Stream Eligibility & Scaling-Law Audit
    ext_audit = pd.read_csv(os.path.join(UK_IN_DIR, "uk_monthly_extraction_audit.csv"))
    ann_uk = pd.read_csv(os.path.join(UK_IN_DIR, "ukhsa_pertussis_annual_1994_2025_audited.csv"))

    # Add annual 1994-2025 audit row so all 7 UK artifacts are accounted for in one table
    ann_row = {
        "dataset": "UKHSA_Pertussis_Annual_1994_2025",
        "source_file": "input/uk/ukhsa_pertussis_annual_1994_2025_audited.csv",
        "output_csv": "input/uk/ukhsa_pertussis_annual_1994_2025_audited.csv",
        "native_resolution": "annual laboratory-confirmed (England)",
        "start_period": str(int(ann_uk["year"].min())),
        "end_period": str(int(ann_uk["year"].max())),
        "n_native_periods": len(ann_uk),
        "n_monthly_rows": 0,
        "missing_months_in_span": 0,
        "total_cases": float(ann_uk["cases_england_total"].sum()),
        "median_annual_cases": float(ann_uk["cases_england_total"].median()),
        "above_200_yr_floor": bool(ann_uk["cases_england_total"].median() >= 200.0),
        "conservation_diff": 0.0,
        "eligible_60m_monthly_ews": False,
        "eligibility_reason": (
            f"INELIGIBLE: annual resolution only (0 monthly rows); scale audit shows median "
            f"{ann_uk['cases_england_total'].median():.0f}/yr ({(ann_uk['cases_england_total']>=200).mean()*100:.1f}% yrs >=200/yr; "
            f"COVID-NPI trough 49 in 2021, 68 in 2022)"
        ),
    }
    full_audit = pd.concat([ext_audit, pd.DataFrame([ann_row])], ignore_index=True)
    full_audit["meta_ews_locked_60m_action"] = "EXCLUDED_FROM_60M_LOCKED_ROC_ZERO_INTERPOLATION"
    full_audit.loc[
        full_audit["dataset"].isin(["UKHSA_Pertussis_Quarterly_2012_2026", "UKHSA_API_Measles_England", "UKHSA_API_Measles_9Regions"]),
        "meta_ews_locked_60m_action",
    ] = "NATIVE_RESOLUTION_MULTI_INDICATOR_SENSITIVITY_ONLY"
    audit_path = os.path.join(OUT_DIR, "uk_complete_eligibility_and_scale_audit.csv")
    full_audit.to_csv(audit_path, index=False)
    print(f"[1] Saved {audit_path} ({len(full_audit)} UK streams; 0/{len(full_audit)} eligible for locked 60-month monthly meta-EWS)")

    # 2. UKHSA Quarterly Pertussis (2012Q1-2026Q2, 58 quarters, 20-quarter = 5-yr window)
    qdf = pd.read_csv(os.path.join(UK_IN_DIR, "uk_ukhsa_pertussis_quarterly_2012_2026.csv"))
    qdf = qdf.sort_values(["year", "quarter"]).reset_index(drop=True)
    qdf["period_str"] = qdf["year"].astype(int).astype(str) + "Q" + qdf["quarter"].astype(int).astype(str)
    q_raw = qdf["cases"].to_numpy(dtype=float)
    q_win = 20  # 5 years at native quarterly resolution

    q_metrics = [
        "csd_ar1_spearman", "csd_ar1_spearman_wgauss", "csd_ar1_pearson",
        "csd_reddening", "csd_reddening_wgauss", "csd_variance", "csd_skewness",
        "csd_multilag_recovery", "info_perm_entropy_inv", "info_sample_entropy_inv",
        "info_dfa_alpha", "info_fano_log", "epi_log_growth_rate", "epi_log_curvature",
    ]

    # Zero-look-ahead future-perturbation audit on Quarterly Pertussis (cutoff 2022Q4)
    q_cut_idx = int(qdf.index[qdf["period_str"] == "2022Q4"][0])
    q_pert = q_raw.copy()
    q_pert[q_cut_idx + 1:] = q_pert[q_cut_idx + 1:] * 50.0 + 9999.0
    q_max_diff = 0.0
    q_rows = []
    for i in range(q_win - 1, len(q_raw)):
        ind_o = compute_native_window_indicators(q_raw[i - q_win + 1: i + 1], period=4)
        if i <= q_cut_idx:
            ind_p = compute_native_window_indicators(q_pert[i - q_win + 1: i + 1], period=4)
            for m in q_metrics:
                q_max_diff = max(q_max_diff, abs(ind_o[m] - ind_p[m]))
        row = {"idx": i, "period": qdf.loc[i, "period_str"], "year": int(qdf.loc[i, "year"]),
               "quarter": int(qdf.loc[i, "quarter"]), "raw_cases_q": float(q_raw[i])}
        row.update(ind_o)
        q_rows.append(row)
    q_ews_df = pd.DataFrame(q_rows)
    q_ews_df.to_csv(os.path.join(OUT_DIR, "uk_pertussis_quarterly_multifamily_ews.csv"), index=False)
    print(f"[2] UK Quarterly Pertussis ZLA audit: n_pre_cutoff={q_cut_idx - q_win + 2}, max_abs_diff={q_max_diff:.2e}")

    # Episode-level IAAFT trends on Quarterly Pertussis (matching ext-validation boundaries!)
    q_episodes = [
        ("UK_Pertussis_Q_PreCOVID_2016Q4_2019Q4", "2016Q4", "2019Q4", "baseline_endemic"),
        ("UK_Pertussis_Q_Pre2024_Full_2018Q1_2023Q4", "2018Q1", "2023Q4", "positive_pre_resurgence_incl_NPI"),
        ("UK_Pertussis_Q_PostNPI_Rebound_2021Q1_2024Q1", "2021Q1", "2024Q1", "positive_post_NPI_rebound"),
        ("UK_Pertussis_Q_Post2024_Subsidence_2024Q2_2026Q2", "2024Q2", "2026Q2", "negative_post_peak_subsidence"),
    ]
    q_trend_rows = []
    for ep_id, p0, p1, regime in q_episodes:
        i0 = int(qdf.index[qdf["period_str"] == p0][0])
        i1 = int(qdf.index[qdf["period_str"] == p1][0])
        ep_idx = np.arange(i0, i1 + 1)
        n_below200 = int(q_ews_df[q_ews_df["idx"].isin(ep_idx)]["below_200_yr"].sum())
        res = run_iaaft_trend_test(q_raw, win_len=q_win, period=4, ep_indices=ep_idx,
                                   metrics=q_metrics, n_surr=400, seed=2026)
        for m in q_metrics:
            r = res[m]
            q_trend_rows.append({
                "episode_id": ep_id, "start_period": p0, "end_period": p1,
                "expected_regime": regime, "n_windows": len(ep_idx),
                "n_windows_below_200yr": n_below200, "indicator": m,
                "val_start": round(r["val_start"], 4), "val_end": round(r["val_end"], 4),
                "median": round(r["median"], 4), "tau": round(r["tau"], 4),
                "p_kendall": round(r["p_kendall"], 5), "p_iaaft": round(r["p_iaaft"], 5),
            })
    q_trend_df = pd.DataFrame(q_trend_rows)
    q_trend_df.to_csv(os.path.join(OUT_DIR, "uk_pertussis_quarterly_multifamily_trends.csv"), index=False)
    print(f"    Saved uk_pertussis_quarterly_multifamily_trends.csv ({len(q_trend_df)} rows)")

    # 3. UKHSA Weekly Measles National + 9 UKHSA Regions (159 lag-free onset weeks, 52-wk window)
    api_dir = os.path.join(UK_IN_DIR, "ukhsa_api")
    nat_json = os.path.join(api_dir, "Measles__Nation__England__measles_cases_casesByOnsetWeek.json")
    with open(nat_json) as f:
        nat_recs = json.load(f)
    nat_df = pd.DataFrame([
        {"date": r["date"], "cases": float(r["metric_value"])}
        for r in nat_recs
        if r.get("age") == "all" and r.get("sex") == "all" and not r.get("in_reporting_delay_period", False)
    ]).sort_values("date").drop_duplicates("date").reset_index(drop=True)

    # Load 9 UKHSA regions aligned strictly to the exact 159 lag-free national dates
    reg_files = sorted(glob.glob(os.path.join(api_dir, "Measles__UKHSA_Region__*.json")))
    reg_names = []
    reg_cols = []
    for rf in reg_files:
        with open(rf) as f:
            rrecs = json.load(f)
        gname = rrecs[0]["geography"]
        rdf = pd.DataFrame([
            {"date": r["date"], "cases": float(r["metric_value"])}
            for r in rrecs
            if r.get("age") == "all" and r.get("sex") == "all" and not r.get("in_reporting_delay_period", False)
        ]).drop_duplicates("date")
        merged = nat_df[["date"]].merge(rdf, on="date", how="left")
        merged["cases"] = merged["cases"].fillna(0.0)
        reg_names.append(gname)
        reg_cols.append(merged["cases"].to_numpy(dtype=float))
    reg_mat = np.column_stack(reg_cols)  # shape (159, 9)
    w_raw = nat_df["cases"].to_numpy(dtype=float)
    conservation_err = float(np.max(np.abs(reg_mat.sum(axis=1) - w_raw)))
    print(f"[3] UK Weekly Measles loaded: n_weeks={len(w_raw)} ({nat_df['date'].iloc[0]}..{nat_df['date'].iloc[-1]}), "
          f"n_regions={len(reg_names)}, sum_conservation_max_diff={conservation_err:.2e}")

    w_win = 52
    w_cut_idx = int(nat_df.index[nat_df["date"] == "2025-08-25"][0])
    w_pert = w_raw.copy()
    w_pert[w_cut_idx + 1:] = w_pert[w_cut_idx + 1:] * 50.0 + 9999.0
    reg_pert = reg_mat.copy()
    reg_pert[w_cut_idx + 1:, :] = reg_pert[w_cut_idx + 1:, :] * 50.0 + 9999.0

    w_max_diff = 0.0
    sp_max_diff = 0.0
    sp_metrics = ["sp_fixed_sync", "sp_dominant_eig_share", "sp_node_mixed_ar1", "sp_node_mixed_var"]
    w_rows = []
    for i in range(w_win - 1, len(w_raw)):
        ind_o = compute_native_window_indicators(w_raw[i - w_win + 1: i + 1], period=52)
        sp_raw_o = compute_spatial_window_metrics(reg_mat[i - w_win + 1: i + 1, :], period=52, detrend=False)
        sp_det_o = compute_spatial_window_metrics(reg_mat[i - w_win + 1: i + 1, :], period=52, detrend=True)
        if i <= w_cut_idx:
            ind_p = compute_native_window_indicators(w_pert[i - w_win + 1: i + 1], period=52)
            sp_raw_p = compute_spatial_window_metrics(reg_pert[i - w_win + 1: i + 1, :], period=52, detrend=False)
            sp_det_p = compute_spatial_window_metrics(reg_pert[i - w_win + 1: i + 1, :], period=52, detrend=True)
            for m in q_metrics:
                w_max_diff = max(w_max_diff, abs(ind_o[m] - ind_p[m]))
            for m in sp_metrics:
                sp_max_diff = max(sp_max_diff, abs(sp_raw_o[m] - sp_raw_p[m]), abs(sp_det_o[m] - sp_det_p[m]))
        row = {"idx": i, "date": nat_df.loc[i, "date"], "raw_cases_wk": float(w_raw[i])}
        row.update(ind_o)
        for m in sp_metrics:
            row[m + "_raw"] = sp_raw_o[m]
            row[m + "_detrend"] = sp_det_o[m]
        w_rows.append(row)
    w_ews_df = pd.DataFrame(w_rows)
    w_ews_df.to_csv(os.path.join(OUT_DIR, "uk_measles_weekly_9region_multifamily_ews.csv"), index=False)
    print(f"    UK Weekly Measles ZLA audit: n_pre_cutoff={w_cut_idx - w_win + 2}, "
          f"temp_max_diff={w_max_diff:.2e}, spat_max_diff={sp_max_diff:.2e}")

    # Save ZLA audit CSV
    zla_df = pd.DataFrame([
        {"series": "UK_Pertussis_Quarterly_2012_2026_MultiFamily14", "cutoff": "2022Q4",
         "n_pre_cutoff_windows": q_cut_idx - q_win + 2, "max_abs_diff": q_max_diff, "passed": q_max_diff == 0.0},
        {"series": "UK_Measles_Weekly_National_MultiFamily14", "cutoff": "2025-08-25",
         "n_pre_cutoff_windows": w_cut_idx - w_win + 2, "max_abs_diff": w_max_diff, "passed": w_max_diff == 0.0},
        {"series": "UK_Measles_Weekly_9Region_Spatial4_RawAndDetrend", "cutoff": "2025-08-25",
         "n_pre_cutoff_windows": w_cut_idx - w_win + 2, "max_abs_diff": sp_max_diff, "passed": sp_max_diff == 0.0},
    ])
    zla_df.to_csv(os.path.join(OUT_DIR, "uk_native_multifamily_zla_audit.csv"), index=False)

    # Weekly Measles episode-level IAAFT (temporal) + 1,000-rep region bootstrap (spatial)
    w_episodes = [
        ("UK_Measles_W_Post2024Retreat_202409_202510", "2024-09-16", "2025-10-27", "negative_post_2024_subsidence"),
        ("UK_Measles_W_Pre2026Wave_202507_202605", "2025-07-07", "2026-05-18", "positive_pre_2026_spring_wave"),
        ("UK_Measles_W_FullLagFree_202409_202610", "2024-09-16", "2026-10-05", "mixed_full_span"),
    ]
    w_trend_rows = []
    for ep_id, d0, d1, regime in w_episodes:
        i0 = int(nat_df.index[nat_df["date"] == d0][0])
        i1 = int(nat_df.index[nat_df["date"] == d1][0])
        ep_idx = np.arange(i0, i1 + 1)

        # Temporal IAAFT (200 surrogates on weekly series for fast turnaround)
        t_res = run_iaaft_trend_test(w_raw, win_len=w_win, period=52, ep_indices=ep_idx,
                                     metrics=q_metrics, n_surr=200, seed=2027)
        for m in q_metrics:
            r = t_res[m]
            w_trend_rows.append({
                "episode_id": ep_id, "start_date": d0, "end_date": d1,
                "expected_regime": regime, "domain": "Temporal_National_52w",
                "n_windows": len(ep_idx), "indicator": m,
                "val_start": round(r["val_start"], 4), "val_end": round(r["val_end"], 4),
                "tau": round(r["tau"], 4), "p_kendall": round(r["p_kendall"], 5),
                "p_surr_or_boot": round(r["p_iaaft"], 5), "boot_ci95": "",
            })

        # Spatial 9-region network bootstrap (both raw log1p and causal detrended)
        for det_flag, dom_label in [(False, "Spatial_9Region_RawLog1p"), (True, "Spatial_9Region_CausalDetrend")]:
            s_res = run_region_network_bootstrap(reg_mat, win_len=w_win, period=52,
                                                 ep_indices=ep_idx, detrend=det_flag,
                                                 n_boot=1000, seed=2028)
            for m in sp_metrics:
                r = s_res[m]
                w_trend_rows.append({
                    "episode_id": ep_id, "start_date": d0, "end_date": d1,
                    "expected_regime": regime, "domain": dom_label,
                    "n_windows": len(ep_idx), "indicator": m,
                    "val_start": round(r["val_start"], 4), "val_end": round(r["val_end"], 4),
                    "tau": round(r["tau"], 4), "p_kendall": np.nan,
                    "p_surr_or_boot": round(r["p_boot"], 5),
                    "boot_ci95": f"[{r['boot_ci_lo']:.3f}, {r['boot_ci_hi']:.3f}]",
                })

    w_trend_df = pd.DataFrame(w_trend_rows)
    w_trend_df.to_csv(os.path.join(OUT_DIR, "uk_measles_weekly_9region_multifamily_trends.csv"), index=False)
    print(f"    Saved uk_measles_weekly_9region_multifamily_trends.csv ({len(w_trend_df)} rows)")

    # Print quick summary
    print("\n--- UK Quarterly Pertussis Pre2024 (2018Q1-2023Q4, 10/24 wins <200/yr) ---")
    sub_q = q_trend_df[q_trend_df["episode_id"] == "UK_Pertussis_Q_Pre2024_Full_2018Q1_2023Q4"]
    print(sub_q[["indicator", "val_start", "val_end", "tau", "p_iaaft"]].to_string(index=False))

    print("\n--- UK Quarterly Pertussis PostNPI Rebound (2021Q1-2024Q1) ---")
    sub_q2 = q_trend_df[q_trend_df["episode_id"] == "UK_Pertussis_Q_PostNPI_Rebound_2021Q1_2024Q1"]
    print(sub_q2[["indicator", "val_start", "val_end", "tau", "p_iaaft"]].to_string(index=False))

    print("\n--- UK Weekly Measles Post-2024 Subsidence & Pre-2026 Wave (Selected Temporal + All Spatial) ---")
    sub_w = w_trend_df[
        (w_trend_df["episode_id"].isin(["UK_Measles_W_Post2024Retreat_202409_202510", "UK_Measles_W_Pre2026Wave_202507_202605"]))
        & (w_trend_df["indicator"].isin(["csd_ar1_spearman", "csd_multilag_recovery", "info_dfa_alpha", "info_sample_entropy_inv",
                                         "csd_variance", "epi_log_growth_rate",
                                         "sp_fixed_sync", "sp_dominant_eig_share", "sp_node_mixed_ar1", "sp_node_mixed_var"]))
    ]
    print(sub_w[["episode_id", "domain", "indicator", "val_start", "val_end", "tau", "p_surr_or_boot", "boot_ci95"]].to_string(index=False))


if __name__ == "__main__":
    main()
