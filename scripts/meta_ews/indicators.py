#!/usr/bin/env python3
"""
Strictly Zero-Look-Ahead Multi-Family Indicator Library (20 Temporal + 4 Spatial + 7 Regime Meta-Features)
for Disease-Agnostic Spatiotemporal Meta-EWS Benchmarking.

Every indicator is computed STRICTLY from the current 60-month window [T-59, T] (or 48-60 months when
early windows are truncated), with ZERO access to observations before or after the window.
Includes a bit-for-bit future-perturbation self-check proving max |diff| == 0 across all 24 indicators.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage, stats

# ==============================================================================
# Canonical Feature Lists & Theoretical Orientations (all oriented: higher = higher resurgence risk)
# ==============================================================================

TEMPORAL_CSD_COLS = [
    "csd_ar1_spearman",         # Lag-1 Spearman AR(1) on within-window linear-detrended residuals
    "csd_ar1_spearman_wgauss",  # Lag-1 Spearman AR(1) on within-window Gaussian (sigma=18mo) residuals
    "csd_ar1_pearson",          # Lag-1 Pearson AR(1) on within-window linear-detrended residuals
    "csd_reddening",            # Spectral reddening log(P_low / P_high)
    "csd_variance",             # Log residual variance log(Var(r) + 1e-4)
    "csd_skewness",             # Residual skewness (asymmetric upward excursions)
    "csd_multilag_recovery",    # Multi-lag AR1-AR3 exponential recovery rate (-kappa_hat; closer to 0 = slower recovery)
    "csd_ar1_within_trend",     # Within-window rolling 30-mo Spearman AR(1) slope (per yr)
    "csd_var_within_trend",     # Within-window rolling 30-mo log-variance slope (per yr)
]

TEMPORAL_INFO_COLS = [
    "info_perm_entropy_inv",    # 1 - normalized Permutation Entropy (m=3, tau=1) on r
    "info_sample_entropy_inv",  # Negative Sample Entropy (-SampEn, m=2, r_tol=0.30*sd) on r
    "info_dfa_alpha",           # Detrended Fluctuation Analysis (DFA-1) scaling exponent alpha on r
    "info_fano_log",            # Seasonally-adjusted log10 Fano factor (VMR + 1)
    "info_fadeout_active_frac", # Active-month fraction (1 - zero-month fraction)
    "info_fadeout_slope_inv",   # Negative annual fadeout-fraction slope inside 60-mo window
]

TEMPORAL_EPI_COLS = [
    "epi_cori_rt_mean",         # Within-60-mo disease-agnostic Cori renewal Rt (trailing 24-mo geom mean)
    "epi_cori_rt_slope",        # Within-60-mo log(Cori Rt) linear slope (per yr)
    "epi_farrington_z",         # Within-60-mo Farrington-Noufaily seasonal quasi-Poisson exceedance Z (4yr -> 5th yr)
    "epi_log_growth_rate",      # Deseasonalized log1p(cases) linear growth rate (per yr)
    "epi_log_curvature",        # Deseasonalized log1p(cases) quadratic acceleration (yr^-2)
]

SPATIAL_COLS = [
    "sp_fixed_sync",            # Strictly within-window fixed-panel pairwise spatial synchrony
    "sp_node_mixed_ar1",        # Masuda (2024) sentinel node-mixed AR(1) (sqrt-volume weighted)
    "sp_node_mixed_var",        # Masuda (2024) sentinel node-mixed log residual variance
    "sp_dominant_eig_share",    # Normalized leading eigenvalue share (lambda_1 - 1)/(N_obs - 1) of spatial corr matrix
]

ALL_TEMPORAL_COLS = TEMPORAL_CSD_COLS + TEMPORAL_INFO_COLS + TEMPORAL_EPI_COLS
ALL_SPATIOTEMPORAL_COLS = ALL_TEMPORAL_COLS + SPATIAL_COLS

META_FEATURE_COLS = [
    "meta_log_vol",             # log10(annual mean cases + 1)
    "meta_zero_frac",           # fraction of zero-case months in 60-mo window
    "meta_log_fano",            # log10(deseasonalized VMR + 1)
    "meta_ar1_sat",             # baseline AR(1) ceiling saturation clip((ar1 - 0.70)/0.25, 0, 1)
    "meta_seas_r1",             # seasonal concentration R1
    "meta_abs_trend",           # |log growth rate| (proxy for reporting ramp / steep transition)
    "meta_log_sd",              # std of log1p(cases)
]

INDICATOR_FAMILY = {}
for _c in TEMPORAL_CSD_COLS:
    INDICATOR_FAMILY[_c] = "Classical_CSD"
for _c in TEMPORAL_INFO_COLS:
    INDICATOR_FAMILY[_c] = "Info_Nonlinear"
for _c in TEMPORAL_EPI_COLS:
    INDICATOR_FAMILY[_c] = "Epi_Surveillance"
for _c in SPATIAL_COLS:
    INDICATOR_FAMILY[_c] = "Spatial_MultiNode"

# Generic disease-agnostic monthly renewal kernel [lag 1 mo, lag 2 mo]
AGNOSTIC_SI_WEIGHTS = np.array([0.85, 0.15], dtype=float)


# ==============================================================================
# Core Within-Window Detrending & Statistical Primitives (Zero Look-Ahead)
# ==============================================================================

def fast_spearman_ar1(x: np.ndarray) -> float:
    """Exact lag-1 Spearman rank correlation with tie-aware fallback (Module 2/8 parity)."""
    n = len(x)
    if n < 4:
        return np.nan
    a = x[:-1]
    b = x[1:]
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    m = n - 1
    oa = np.argsort(a)
    ob = np.argsort(b)
    sa = a[oa]
    sb = b[ob]
    if np.any(sa[1:] == sa[:-1]):
        ra = stats.rankdata(a)
    else:
        ra = np.empty(m, dtype=float)
        ra[oa] = np.arange(m, dtype=float)
    if np.any(sb[1:] == sb[:-1]):
        rb = stats.rankdata(b)
    else:
        rb = np.empty(m, dtype=float)
        rb[ob] = np.arange(m, dtype=float)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
    if denom < 1e-12:
        return np.nan
    return float(np.dot(ra, rb) / denom)


def fast_pearson_lag_k(x: np.ndarray, lag: int = 1) -> float:
    """Lag-k Pearson autocorrelation."""
    n = len(x)
    if n <= lag + 2:
        return np.nan
    a = x[:-lag]
    b = x[lag:]
    sa = np.std(a)
    sb = np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return np.nan
    return float(np.dot(a - a.mean(), b - b.mean()) / ((n - lag) * sa * sb))


def spectral_reddening(x: np.ndarray) -> float:
    """Log ratio of low-frequency (>=6 mo period) to high-frequency (<=4 mo period) spectral power."""
    xc = x - np.mean(x)
    if np.std(xc) < 1e-10 or len(xc) < 24:
        return np.nan
    freqs = np.fft.rfftfreq(len(xc), d=1.0)
    pwr = np.abs(np.fft.rfft(xc)) ** 2
    low = pwr[(freqs > 0) & (freqs <= 1.0 / 6.0)].sum()
    high = pwr[freqs >= 1.0 / 4.0].sum()
    return float(np.log((low + 1e-9) / (high + 1e-9)))


def detrend_within_window_linear(
    y_log_win: np.ndarray,
    months_win: np.ndarray,
    years_win: np.ndarray,
) -> np.ndarray:
    """Strictly zero-look-ahead within-window linear trend + calendar-month mean removal."""
    t = (years_win * 12 + (months_win - 1)).astype(float)
    t = t - t[0]
    if np.std(t) > 1e-12:
        slope, intercept = np.polyfit(t, y_log_win, 1)
        r = y_log_win - (intercept + slope * t)
    else:
        r = y_log_win - np.mean(y_log_win)
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


def detrend_within_window_gauss_nosplit(
    y_log_win: np.ndarray,
    months_win: np.ndarray,
    sigma_mo: float = 18.0,
) -> np.ndarray:
    """Strictly zero-look-ahead disease/country-agnostic within-window Gaussian smoother + deseasonalization."""
    if len(y_log_win) > 6:
        trend = ndimage.gaussian_filter1d(y_log_win.astype(float), sigma=sigma_mo, mode="nearest")
    else:
        trend = np.full(len(y_log_win), float(np.mean(y_log_win)))
    r = y_log_win - trend
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


def deseasonalize_series(x: np.ndarray, months_win: np.ndarray) -> np.ndarray:
    """Remove calendar-month seasonal deviations while preserving overall level."""
    out = x.astype(float).copy()
    g_mean = float(np.mean(out))
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            out[mk] = out[mk] - float(np.mean(out[mk])) + g_mean
    return out


# ==============================================================================
# Information-Theoretic & Nonlinear Complexity Indicators
# ==============================================================================

def permutation_entropy_inv(x: np.ndarray, order: int = 3, delay: int = 1) -> float:
    """
    1 - Normalized Bandt-Pompe Permutation Entropy (m=3, tau=1) in [0, 1].
    Higher = more ordinal regularity / critical slowing down.
    Strictly invariant to any strictly increasing nonlinear transform.
    """
    n = len(x)
    m_patterns = n - (order - 1) * delay
    if m_patterns < 10 or np.std(x) < 1e-12:
        return np.nan
    # Build embedded matrix (m_patterns x order)
    idx = np.arange(m_patterns)[:, None] + np.arange(order)[None, :] * delay
    emb = x[idx]
    # Deterministic tie-breaking via mergesort (standard Bandt-Pompe)
    ranks = np.argsort(emb, axis=1, kind="mergesort")
    # Encode permutation into integer hash
    if order == 3:
        codes = ranks[:, 0] * 9 + ranks[:, 1] * 3 + ranks[:, 2]
        denom = np.log(6.0)
    else:
        mult = order ** np.arange(order - 1, -1, -1)
        codes = ranks @ mult
        denom = float(np.sum(np.log(np.arange(1, order + 1))))
    _, counts = np.unique(codes, return_counts=True)
    probs = counts.astype(float) / float(m_patterns)
    h = -float(np.sum(probs * np.log(probs)))
    return float(np.clip(1.0 - h / denom, 0.0, 1.0))


def sample_entropy_inv(x: np.ndarray, m: int = 2, r_frac: float = 0.30) -> float:
    """
    Negative Sample Entropy (-SampEn) with Chebyshev distance and Laplace smoothing
    for finite 60-month windows. Higher (closer to 0) = more predictable / slowing down.
    Invariant to affine rescaling.
    """
    n = len(x)
    sd = float(np.std(x))
    if n < 20 or sd < 1e-12:
        return np.nan
    xs = (x - float(np.mean(x))) / sd
    tol = r_frac
    n_t = n - m
    # Templates of length m and m+1
    x_m = np.column_stack([xs[k : k + n_t] for k in range(m)])
    x_m1 = np.column_stack([xs[k : k + n_t] for k in range(m + 1)])

    # Pairwise Chebyshev distances (upper triangle i < j)
    diff_m = np.max(np.abs(x_m[:, None, :] - x_m[None, :, :]), axis=2)
    diff_m1 = np.max(np.abs(x_m1[:, None, :] - x_m1[None, :, :]), axis=2)
    iu = np.triu_indices(n_t, k=1)
    b_cnt = float(np.sum(diff_m[iu] <= tol))
    a_cnt = float(np.sum(diff_m1[iu] <= tol))
    # Laplace smoothing prevents -inf/nan when matches are scarce in N=60
    return float(np.log((a_cnt + 0.5) / (b_cnt + 0.5)))


def dfa_alpha(x: np.ndarray) -> float:
    """
    Detrended Fluctuation Analysis (DFA-1) scaling exponent alpha (Peng et al. 1994),
    using bidirectional segmentation for small-sample precision (N=48..60).
    White noise -> ~0.5; persistent / critical slowing down -> 1.0..1.5.
    Invariant to multiplicative scaling and linear trends.
    """
    n = len(x)
    if n < 24 or np.std(x) < 1e-12:
        return np.nan
    y = np.cumsum(x - float(np.mean(x)))
    scales = [s for s in (4, 6, 8, 10, 12, 15, 20) if s <= n // 3]
    if len(scales) < 3:
        return np.nan
    log_s = []
    log_f = []
    for s in scales:
        nb = n // s
        if nb < 2:
            continue
        t_seg = np.arange(s, dtype=float)
        t_c = t_seg - t_seg.mean()
        t_ss = float(np.dot(t_c, t_c))
        # Forward segments
        seg_f = y[: nb * s].reshape(nb, s)
        # Backward segments
        seg_b = y[n - nb * s :].reshape(nb, s)
        segs = np.vstack([seg_f, seg_b])
        # Vectorized local linear detrending per segment
        means = segs.mean(axis=1, keepdims=True)
        slopes = ((segs - means) @ t_c) / t_ss
        pred = means + slopes[:, None] * t_c[None, :]
        rms2 = float(np.mean((segs - pred) ** 2))
        log_s.append(np.log(float(s)))
        log_f.append(0.5 * np.log(rms2 + 1e-18))
    if len(log_s) < 3:
        return np.nan
    slope = float(np.polyfit(np.array(log_s), np.array(log_f), 1)[0])
    return float(np.clip(slope, 0.0, 2.5))


# ==============================================================================
# Epidemiological Surveillance Indicators (Strictly Within 60-Month Window)
# ==============================================================================

def compute_cori_rt_within_window(
    vals: np.ndarray,
    weights: np.ndarray = AGNOSTIC_SI_WEIGHTS,
    a0: float = 1.0,
    b0: float = 1.0,
) -> tuple[float, float]:
    """
    Strictly within-60-month Cori et al. (2013) Gamma-conjugate Bayesian renewal Rt
    with 12-month trailing seasonality averaging (exact parity with Module 6).
    Returns (cori_rt_mean_24mo_geom, cori_rt_log_slope_per_yr).
    """
    n = len(vals)
    if n < 24:
        return np.nan, np.nan
    lam = np.zeros(n, dtype=float)
    for t in range(2, n):
        lam[t] = weights[0] * vals[t - 1] + weights[1] * vals[t - 2]
    rt = np.full(n, np.nan, dtype=float)
    win = 12
    for t in range(win + 1, n):
        s_lam = float(np.sum(lam[t - win + 1 : t + 1]))
        if s_lam >= 5.0:
            num = a0 + float(np.sum(vals[t - win + 1 : t + 1]))
            den = b0 + s_lam
            rt[t] = num / den

    rt_24 = rt[max(0, n - 24) :]
    rt_24 = rt_24[np.isfinite(rt_24) & (rt_24 > 0)]
    cori_lvl = float(np.exp(np.mean(np.log(rt_24)))) if len(rt_24) >= 12 else np.nan

    valid = np.isfinite(rt) & (rt > 0)
    if valid.sum() >= 18:
        t_yr = np.arange(n, dtype=float)[valid] / 12.0
        cori_slp = float(stats.linregress(t_yr, np.log(rt[valid])).slope)
    else:
        cori_slp = np.nan
    return cori_lvl, cori_slp


def fit_farrington_within_window(vals: np.ndarray, mos: np.ndarray) -> float:
    """
    Strictly within-60-month Farrington-Noufaily seasonal quasi-Poisson GLM:
      Fit on preceding (N-12) months (typically 48 months = 4 yrs) with linear trend + 2 seasonal harmonics,
      downweight baseline outbreaks (s_res > 2.58), and compute mean standardized exceedance Z over
      the final 12 target months. Exact algorithm of Module 6, constrained strictly inside the 60-mo window.
    """
    n = len(vals)
    if n < 36:
        return np.nan
    vals_hist = vals[:-12].astype(float)
    mos_hist = mos[:-12].astype(float)
    vals_targ = vals[-12:].astype(float)
    mos_targ = mos[-12:].astype(float)

    if np.sum(vals_hist) < 20.0 or np.sum(vals_targ) < 1.0:
        return np.nan

    n_h = len(vals_hist)
    t_h = np.arange(n_h, dtype=float) / 12.0
    t_mean = float(np.mean(t_h))
    t_h_c = t_h - t_mean
    t_t_c = (np.arange(n_h, n_h + len(vals_targ), dtype=float) / 12.0) - t_mean

    def make_X(tc, m_arr):
        ang = 2.0 * np.pi * (m_arr - 0.5) / 12.0
        return np.column_stack([
            np.ones_like(tc),
            tc,
            np.cos(ang), np.sin(ang),
            np.cos(2.0 * ang), np.sin(2.0 * ang),
        ])

    Xh = make_X(t_h_c, mos_hist)
    Xt = make_X(t_t_c, mos_targ)
    y = vals_hist

    def irls_poisson(X, y_vec, w_obs):
        beta = np.zeros(X.shape[1])
        beta[0] = np.log(max(float(np.mean(y_vec)), 0.5))
        ridge = np.diag([0.0, 2e-2, 2e-3, 2e-3, 2e-3, 2e-3])
        for _ in range(25):
            eta = np.clip(X @ beta, -8.0, 18.0)
            mu = np.exp(eta)
            W = w_obs * mu
            H = (X.T * W[None, :]) @ X + ridge
            g = X.T @ (w_obs * (y_vec - mu)) - ridge @ beta
            try:
                step = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                break
            beta_new = beta + np.clip(step, -2.0, 2.0)
            if np.max(np.abs(beta_new - beta)) < 1e-6:
                beta = beta_new
                break
            beta = beta_new
        return beta

    w = np.ones(n_h, dtype=float)
    b1 = irls_poisson(Xh, y, w)
    mu1 = np.exp(np.clip(Xh @ b1, -8.0, 18.0))
    phi1 = max(1.0, float(np.sum((y - mu1) ** 2 / np.maximum(mu1, 0.5)) / max(n_h - Xh.shape[1], 1)))
    s_res = (y - mu1) / np.sqrt(phi1 * np.maximum(mu1, 0.5))
    w2 = np.where(s_res > 2.58, 1.0 / np.maximum(s_res ** 2, 1.0), 1.0)
    b2 = irls_poisson(Xh, y, w2)
    mu2 = np.exp(np.clip(Xh @ b2, -8.0, 18.0))
    phi2 = max(1.0, float(np.sum(w2 * (y - mu2) ** 2 / np.maximum(mu2, 0.5)) / max(float(np.sum(w2)) - Xh.shape[1], 1.0)))
    mu_t = np.exp(np.clip(Xt @ b2, -8.0, 18.0))
    z_m = (vals_targ - mu_t) / np.sqrt(phi2 * np.maximum(mu_t, 1.0))
    return float(np.clip(np.mean(z_m), -15.0, 30.0))


# ==============================================================================
# Unified 20-Indicator Temporal + 7 Meta-Feature Extractor (Single 60-mo Window)
# ==============================================================================

def compute_temporal_window_features(
    vals: np.ndarray,
    mos: np.ndarray,
    yrs: np.ndarray,
    si_weights: np.ndarray = AGNOSTIC_SI_WEIGHTS,
) -> dict:
    """
    Compute all 20 strictly zero-look-ahead temporal indicators + 7 regime meta-features
    from a single trailing monthly window (typically 60 months, min 48 months).
    Uses ZERO data outside (vals, mos, yrs).
    """
    vals = np.maximum(np.asarray(vals, dtype=float), 0.0)
    mos = np.asarray(mos, dtype=int)
    yrs = np.asarray(yrs, dtype=int)
    n = len(vals)

    out = {c: np.nan for c in ALL_TEMPORAL_COLS + META_FEATURE_COLS}
    ann_mean = float(vals.sum() / (n / 12.0)) if n > 0 else 0.0
    zero_frac = float(np.mean(vals <= 0.0)) if n > 0 else 1.0
    out["meta_log_vol"] = float(np.log10(ann_mean + 1.0))
    out["meta_zero_frac"] = zero_frac
    out["info_fadeout_active_frac"] = 1.0 - zero_frac

    if n < 24:
        return out

    # Fadeout slope across consecutive 12-month blocks inside the window
    n_yr_blk = n // 12
    if n_yr_blk >= 3:
        z_by_yr = np.array([float(np.mean(vals[k * 12 : (k + 1) * 12] <= 0.0)) for k in range(n_yr_blk)])
        t_blk = np.arange(n_yr_blk, dtype=float)
        out["info_fadeout_slope_inv"] = -float(np.polyfit(t_blk, z_by_yr, 1)[0])
    else:
        out["info_fadeout_slope_inv"] = 0.0

    # Seasonal concentration R1
    ang = 2.0 * np.pi * (mos - 0.5) / 12.0
    n_tot = float(np.sum(vals))
    if n_tot >= 20.0:
        r1 = float(np.abs(np.sum(vals * np.exp(1j * ang)) / n_tot))
    else:
        r1 = 0.0
    out["meta_seas_r1"] = float(np.clip(r1, 0.0, 1.0))

    # Deseasonalized count-scale Fano factor (VMR)
    c_deseas = deseasonalize_series(vals, mos)
    mean_c = float(np.mean(vals))
    if mean_c > 1e-6:
        vmr = float(np.var(c_deseas, ddof=1) / mean_c)
        fano_log = float(np.log10(max(vmr, 0.0) + 1.0))
    else:
        fano_log = 0.0
    out["info_fano_log"] = fano_log
    out["meta_log_fano"] = fano_log

    # Log-scale growth rate & quadratic curvature (strictly deseasonalized inside window)
    y_log = np.log1p(vals)
    out["meta_log_sd"] = float(np.std(y_log))
    y_des = deseasonalize_series(y_log, mos)
    t_yr = (yrs * 12 + (mos - 1)).astype(float) / 12.0
    t_yr_c = t_yr - float(np.mean(t_yr))
    if np.std(t_yr_c) > 1e-9:
        # Orthogonal linear + quadratic regression
        p1 = np.polyfit(t_yr_c, y_des, 1)
        p2 = np.polyfit(t_yr_c, y_des, 2)
        out["epi_log_growth_rate"] = float(np.clip(p1[0], -5.0, 5.0))
        out["epi_log_curvature"] = float(np.clip(p2[0], -5.0, 5.0))
        out["meta_abs_trend"] = abs(out["epi_log_growth_rate"])
    else:
        out["epi_log_growth_rate"] = 0.0
        out["epi_log_curvature"] = 0.0
        out["meta_abs_trend"] = 0.0

    # Cori renewal Rt & Farrington Z strictly inside the 60-month window
    rt_lvl, rt_slp = compute_cori_rt_within_window(vals, weights=si_weights)
    out["epi_cori_rt_mean"] = rt_lvl
    out["epi_cori_rt_slope"] = rt_slp
    out["epi_farrington_z"] = fit_farrington_within_window(vals, mos)

    # Guard for constant / near-zero series
    if ann_mean < 1e-6 or np.std(y_log) < 1e-10:
        out["meta_ar1_sat"] = 0.0
        return out

    # Within-window detrended & deseasonalized residuals
    r_lin = detrend_within_window_linear(y_log, mos, yrs)
    r_gauss = detrend_within_window_gauss_nosplit(y_log, mos, sigma_mo=18.0)

    if np.std(r_lin) >= 1e-9:
        ar1_sp = fast_spearman_ar1(r_lin)
        ar1_pe = fast_pearson_lag_k(r_lin, 1)
        ar2_pe = fast_pearson_lag_k(r_lin, 2)
        ar3_pe = fast_pearson_lag_k(r_lin, 3)

        out["csd_ar1_spearman"] = ar1_sp
        out["csd_ar1_pearson"] = ar1_pe
        out["csd_reddening"] = spectral_reddening(r_lin)
        out["csd_variance"] = float(np.log(float(np.var(r_lin, ddof=1)) + 1e-4))
        out["csd_skewness"] = float(np.clip(stats.skew(r_lin, bias=False), -5.0, 5.0))

        # Multi-lag AR1-AR3 recovery rate (-kappa_hat anchored at rho_0=1)
        rhos = [ar1_pe, ar2_pe, ar3_pe]
        if all(np.isfinite(rk) for rk in rhos):
            num = sum(k * np.log(max(rk, 0.02)) for k, rk in enumerate(rhos, start=1))
            out["csd_multilag_recovery"] = float(num / 14.0)

        # Within-window subwindow AR(1) and log-variance trends (4 overlapping half-windows)
        sub_len = max(24, n // 2)
        starts = np.linspace(0, n - sub_len, 4).round().astype(int)
        sub_ar1 = []
        sub_lvar = []
        sub_t = []
        for st in starts:
            seg = r_lin[st : st + sub_len]
            if np.std(seg) >= 1e-9:
                a_s = fast_spearman_ar1(seg)
                if np.isfinite(a_s):
                    sub_ar1.append(a_s)
                    sub_lvar.append(float(np.log(float(np.var(seg, ddof=1)) + 1e-4)))
                    sub_t.append(float(st) / 12.0)
        if len(sub_t) >= 3:
            out["csd_ar1_within_trend"] = float(np.polyfit(np.array(sub_t), np.array(sub_ar1), 1)[0])
            out["csd_var_within_trend"] = float(np.polyfit(np.array(sub_t), np.array(sub_lvar), 1)[0])
        else:
            out["csd_ar1_within_trend"] = 0.0
            out["csd_var_within_trend"] = 0.0

        # Information-theoretic / nonlinear complexity indicators
        out["info_perm_entropy_inv"] = permutation_entropy_inv(r_lin, order=3, delay=1)
        out["info_sample_entropy_inv"] = sample_entropy_inv(r_lin, m=2, r_frac=0.30)
        out["info_dfa_alpha"] = dfa_alpha(r_lin)

        # Baseline AR(1) ceiling saturation meta-feature
        if np.isfinite(ar1_sp):
            out["meta_ar1_sat"] = float(np.clip((ar1_sp - 0.70) / 0.25, 0.0, 1.0))
        else:
            out["meta_ar1_sat"] = 0.0
    else:
        out["meta_ar1_sat"] = 0.0

    if np.std(r_gauss) >= 1e-9:
        out["csd_ar1_spearman_wgauss"] = fast_spearman_ar1(r_gauss)

    return out


# ==============================================================================
# Spatial Multi-Node Indicators (Masuda 2024 + Fixed-Panel Synchrony, Zero Look-Ahead)
# ==============================================================================

def compute_spatial_window_features(
    mat_counts: np.ndarray,
    mos: np.ndarray,
    yrs: np.ndarray,
    min_obs_frac: float = 0.75,
    min_nodes: int = 4,
) -> dict:
    """
    Compute 4 strictly zero-look-ahead spatial multi-node indicators from a single
    trailing 60-month subnational count matrix `mat_counts` (shape T x P, NaNs allowed):
      1. sp_fixed_sync: Fixed-panel pairwise Pearson correlation (faded-out nodes -> r_ij = 0)
      2. sp_node_mixed_ar1: Masuda (2024) sentinel node-mixed AR(1) (sqrt-volume weighted)
      3. sp_node_mixed_var: Masuda (2024) sentinel node-mixed log residual variance
      4. sp_dominant_eig_share: Scale-free leading spatial eigenvalue share (lambda_1 - 1) / (N_obs - 1)

    Uses ZERO observations outside the current window (T x P).
    """
    out = {c: np.nan for c in SPATIAL_COLS}
    if mat_counts is None or mat_counts.ndim != 2:
        return out
    t_len, n_p = mat_counts.shape
    if t_len < 36 or n_p < min_nodes:
        return out

    obs_frac = np.mean(np.isfinite(mat_counts), axis=0)
    keep = obs_frac >= min_obs_frac
    n_obs = int(keep.sum())
    if n_obs < min_nodes:
        return out

    blk = mat_counts[:, keep].astype(float)
    res_mat = np.zeros((t_len, n_obs), dtype=float)
    node_means = np.zeros(n_obs, dtype=float)
    node_ar1 = np.zeros(n_obs, dtype=float)
    node_var = np.zeros(n_obs, dtype=float)
    active = np.zeros(n_obs, dtype=bool)

    for j in range(n_obs):
        col = blk[:, j]
        if np.any(~np.isfinite(col)):
            # Strictly within-window short-gap interpolation + zero fill (no external look-ahead)
            s_col = pd.Series(col).interpolate(limit=2).fillna(0.0).values
        else:
            s_col = col
        s_col = np.maximum(s_col, 0.0)
        node_means[j] = float(np.mean(s_col))
        y_l = np.log1p(s_col)
        if np.std(y_l) < 1e-9:
            continue
        r_j = detrend_within_window_linear(y_l, mos, yrs)
        sd_j = float(np.std(r_j))
        if sd_j > 1e-8:
            res_mat[:, j] = r_j
            active[j] = True
            a_j = fast_spearman_ar1(r_j)
            node_ar1[j] = a_j if np.isfinite(a_j) else 0.0
            node_var[j] = float(np.var(r_j, ddof=1))

    # Fixed-panel correlation matrix (faded-out zero-variance nodes have r_ij = 0, diag = 1)
    corr_mat = np.eye(n_obs, dtype=float)
    n_act = int(active.sum())
    if n_act >= 2:
        act_idx = np.where(active)[0]
        cm_act = np.corrcoef(res_mat[:, act_idx].T)
        cm_act = np.nan_to_num(cm_act, nan=0.0)
        np.fill_diagonal(cm_act, 1.0)
        for ia, ui in enumerate(act_idx):
            for ib, uj in enumerate(act_idx):
                if ia != ib:
                    corr_mat[ui, uj] = float(cm_act[ia, ib])

    iu = np.triu_indices(n_obs, k=1)
    out["sp_fixed_sync"] = float(np.mean(corr_mat[iu]))

    # Leading eigenvalue share (normalized to [0, 1] independent of N_obs!)
    eigvals = np.linalg.eigvalsh(corr_mat)
    lam1 = float(np.max(eigvals))
    out["sp_dominant_eig_share"] = float(np.clip((lam1 - 1.0) / max(n_obs - 1.0, 1.0), 0.0, 1.0))

    # Masuda (2024) sentinel-node mixed AR(1) and log-variance (sqrt-volume weighting downweights ultra-sparse noise)
    if n_act >= 1:
        w = np.sqrt(np.maximum(node_means, 0.0)) * active.astype(float)
        w_sum = float(np.sum(w))
        if w_sum > 1e-12:
            w /= w_sum
            out["sp_node_mixed_ar1"] = float(np.sum(w * node_ar1))
            out["sp_node_mixed_var"] = float(np.log(float(np.sum(w * node_var)) + 1e-4))
        else:
            out["sp_node_mixed_ar1"] = 0.0
            out["sp_node_mixed_var"] = float(np.log(1e-4))
    else:
        out["sp_node_mixed_ar1"] = 0.0
        out["sp_node_mixed_var"] = float(np.log(1e-4))

    return out


# ==============================================================================
# Bit-for-Bit Zero-Look-Ahead Future-Perturbation Proof
# ==============================================================================

def verify_zero_lookahead_series(
    vals: np.ndarray,
    yrs: np.ndarray,
    mos: np.ndarray,
    cutoff_yr: int,
    mat_subnat: np.ndarray | None = None,
    window_years: int = 5,
    min_months: int = 48,
) -> dict:
    """
    Corrupts all observations strictly after `cutoff_yr` by x1000 + huge spikes,
    recomputes all 20 temporal + 7 meta-features (+ 4 spatial if mat_subnat provided)
    for every window with end_year <= cutoff_yr, and verifies max |diff| == 0.
    """
    rng = np.random.default_rng(12345)
    vals_p = vals.copy().astype(float)
    fut = yrs > cutoff_yr
    if fut.any():
        vals_p[fut] = vals_p[fut] * 1000.0 + rng.uniform(5000.0, 50000.0, size=int(fut.sum()))

    mat_p = None
    if mat_subnat is not None:
        mat_p = mat_subnat.copy().astype(float)
        if fut.any():
            mat_p[fut, :] = np.where(
                np.isfinite(mat_p[fut, :]),
                mat_p[fut, :] * 1000.0 + rng.uniform(500.0, 5000.0, size=(int(fut.sum()), mat_p.shape[1])),
                np.nan,
            )

    max_diffs = {c: 0.0 for c in ALL_SPATIOTEMPORAL_COLS + META_FEATURE_COLS}
    n_checked = 0
    yr_min = int(yrs.min())
    for ey in range(yr_min + window_years - 1, cutoff_yr + 1):
        wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
        if int(wk.sum()) < min_months:
            continue
        f_orig = compute_temporal_window_features(vals[wk], mos[wk], yrs[wk])
        f_pert = compute_temporal_window_features(vals_p[wk], mos[wk], yrs[wk])
        if mat_subnat is not None:
            f_orig.update(compute_spatial_window_features(mat_subnat[wk, :], mos[wk], yrs[wk]))
            f_pert.update(compute_spatial_window_features(mat_p[wk, :], mos[wk], yrs[wk]))
        n_checked += 1
        for k, v_o in f_orig.items():
            v_p = f_pert[k]
            if np.isfinite(v_o) and np.isfinite(v_p):
                max_diffs[k] = max(max_diffs[k], abs(float(v_o) - float(v_p)))
            elif np.isfinite(v_o) != np.isfinite(v_p):
                max_diffs[k] = np.inf

    overall_max = max(max_diffs.values()) if max_diffs else 0.0
    return dict(n_checked=n_checked, max_abs_diff_all=overall_max, per_feature_max_diff=max_diffs)


if __name__ == "__main__":
    # Quick smoke test on random series + subnational panel
    rng = np.random.default_rng(42)
    yrs = np.repeat(np.arange(2000, 2020), 12)
    mos = np.tile(np.arange(1, 13), 20)
    vals = rng.poisson(120.0, size=len(yrs)).astype(float)
    mat = rng.poisson(10.0, size=(len(yrs), 12)).astype(float)
    rep = verify_zero_lookahead_series(vals, yrs, mos, cutoff_yr=2012, mat_subnat=mat)
    print(f"Smoke test zero-look-ahead: n_checked={rep['n_checked']}, max_abs_diff={rep['max_abs_diff_all']:.2e}")
    assert rep["max_abs_diff_all"] < 1e-14
    f = compute_temporal_window_features(vals[:60], mos[:60], yrs[:60])
    f.update(compute_spatial_window_features(mat[:60, :], mos[:60], yrs[:60]))
    print(f"Computed {len(ALL_TEMPORAL_COLS)} temporal + {len(SPATIAL_COLS)} spatial + {len(META_FEATURE_COLS)} meta features.")
    for k, v in f.items():
        print(f"  {k:28s}: {v:.4f}" if np.isfinite(v) else f"  {k:28s}: NaN")
