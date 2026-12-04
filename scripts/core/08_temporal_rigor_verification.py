"""
Module 8: Temporal EWS Rigor Verification Suite for Nature Communications Revision

Implements four independent methodological verification analyses with deterministic RNG seeds:
1. True IAAFT Surrogates (Schreiber & Schmitz 1996, max_iter=200, n_surr=500) vs
   Standard FT Phase-Randomized Surrogates (n_surr=500) vs
   Stationary AR(1) Parametric Bootstrap Null (n_surr=500)
   across all 10 historical episodes from Module 2.
   -> ct8_iaaft_vs_ft_surrogates.csv

2. Strictly Zero-Look-Ahead Causal Detrending & Deseasonalization vs Original Segmented Two-Sided:
   - Pipeline (a): One-sided trailing Gaussian kernel smoother (sigma=18 mo, s <= t, reset at Jan 2004)
     + trailing 10-yr past-only calendar-month deseasonalization (s <= t)
   - Pipeline (b): Pure within-window (local 60-month) linear trend removal + within-window
     calendar-month mean removal (zero data outside [T-59, T])
   - Pipeline (c): Within-window (local 60-month) Gaussian smoother (sigma=18 mo, split at 2004) +
     within-window calendar-month mean removal (zero data outside [T-59, T], zero phase-lag bias)
   Includes an automated perturbation proof verifying bit-for-bit zero look-ahead.
   Evaluates ROC AUC across all 3 benchmark strata and episode Kendall tau across all 10 episodes
   for Spearman AR(1), Spectral Reddening, and Hybrid Ensemble (combining truly causal EWS +
   Cori Rt + Farrington Z from ct6_multimodel_surveillance_series.csv).
   -> ct8_truly_causal_ews_roc.csv

3. Non-Overlapping Windows, Block/Cluster Bootstrap & Strict Temporal-Split Prospective Validation:
   (a) Strictly non-overlapping 5-year windows across all 5 phase offsets k in {0,1,2,3,4} AND
       strictly non-overlapping 3-year (W=36 mo) windows across all 3 phase offsets k in {0,1,2}.
   (b) Within-episode Circular Block Bootstrap (L=3 yr and L=5 yr, B=2,000), Stratified Episode-Cluster
       Bootstrap (B=2,000), and Pathogen-Cluster Bootstrap (B=2,000) for conservative 95% CIs of AUC
       and paired delta-AUC vs Naive Annual Cases and Cori Renewal Rt.
   (c) Strict Temporal-Split Prospective Validation (Pre-2004 calibration -> Post-2004 out-of-time test):
       freezes 10% FPR threshold and pre-2004-trained logistic ensemble weights using ONLY pre-2004
       windows, then evaluates prospectively on Post-2004 Pertussis (2004-2019 & 2004-2014) vs ECM.
   Evaluated for all surveillance models AND both original and truly causal EWS variants.
   -> ct8_roc_nonoverlap_cluster_prospective.csv

4. Extended Observation-Process Null Simulations (1,000 replicates each):
   Tests 4 realistic observation distortion models (+ combined worst-case) across Pertussis
   (wP 1994-2003 -> aP 2008-2014), Diphtheria (1970-79 -> 1990-99), ECM (1980-89 -> 2010-19),
   and Polio (1980-89 -> 1994-99):
   (i) Binomial thinning
   (ii) Negative Binomial overdispersion (k in {20, 10, 5})
   (iii) Reporting-delay convolution (truncated geometric mean 0.5 & 1.2 mo; discrete Gamma mean 1.2 mo)
   (iv) Time-varying ascertainment ramp (+50% and +100% linear rise on thinned baseline)
   Plus verification under both original and strictly causal within-window detrending on Pertussis.
   -> ct8_observation_process_nulls.csv
"""

import sqlite3
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, optimize, stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
OUT_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIX_PATHOGENS = ["Polio", "Diphtheria", "ECM", "JE", "Measles", "Pertussis"]

EPISODES = [
    ("Polio_PreResurg_1983_1990", "Polio", 1983, 1990, "Pre-Re-Emergence"),
    ("Polio_TrueElim_1991_1999", "Polio", 1991, 1999, "True Elimination"),
    ("Diphtheria_TrueElim_1980_1999", "Diphtheria", 1980, 1999, "True Elimination"),
    ("ECM_DeepRetreat_1985_2019", "ECM", 1985, 2019, "Deep Subcritical Retreat"),
    ("JE_DeepRetreat_1990_2025", "JE", 1990, 2025, "Exogenous Retreat"),
    ("Measles_KnifeEdge_1980_2019", "Measles", 1980, 2019, "Knife-Edge Trapped"),
    ("Pertussis_wP_Retreat_1980_1999", "Pertussis", 1980, 1999, "wP Suppression"),
    ("Pertussis_PreSurge_1999_2013", "Pertussis", 1999, 2013, "Latent Re-Emergence (Pre-Surge)"),
    ("Pertussis_PostAP_2008_2019", "Pertussis", 2008, 2019, "Latent Re-Emergence (Post-aP)"),
    ("Pertussis_FullReem_1999_2019", "Pertussis", 1999, 2019, "Latent Re-Emergence (Pre-2024)"),
]


# ==============================================================================
# Core EWS & Detrending Functions
# ==============================================================================

def fast_spearman_ar1(x: np.ndarray) -> float:
    """Exact lag-1 Spearman correlation (fast path for continuous untied arrays, exact tie-aware fallback)."""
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


def spectral_reddening(x: np.ndarray) -> float:
    """Log ratio of low-frequency (>6 mo period) to high-frequency (<4 mo period) spectral power."""
    xc = x - np.mean(x)
    if np.std(xc) < 1e-10 or len(xc) < 24:
        return np.nan
    freqs = np.fft.rfftfreq(len(xc), d=1.0)
    pwr = np.abs(np.fft.rfft(xc)) ** 2
    low = pwr[(freqs > 0) & (freqs <= 1.0 / 6.0)].sum()
    high = pwr[freqs >= 1.0 / 4.0].sum()
    return float(np.log((low + 1e-9) / (high + 1e-9)))


def detrend_original_twosided(y_log: np.ndarray, months: np.ndarray, years: np.ndarray, sigma_mo: float = 18.0) -> np.ndarray:
    """Exact Module 2 detrender: segmented two-sided Gaussian (split at 2004) + full-decade calendar-month means."""
    y = y_log.astype(float).copy()
    trend = np.zeros_like(y)
    m_pre = years < 2004
    m_post = years >= 2004
    if m_pre.sum() > 6:
        trend[m_pre] = ndimage.gaussian_filter1d(y[m_pre], sigma=sigma_mo, mode="nearest")
    elif m_pre.sum() > 0:
        trend[m_pre] = np.mean(y[m_pre])
    if m_post.sum() > 6:
        trend[m_post] = ndimage.gaussian_filter1d(y[m_post], sigma=sigma_mo, mode="nearest")
    elif m_post.sum() > 0:
        trend[m_post] = np.mean(y[m_post])
    resid = y - trend
    dec = (years // 10) * 10
    for d_val in np.unique(dec):
        md = dec == d_val
        for mo in range(1, 13):
            mk = md & (months == mo)
            if mk.sum() >= 2:
                resid[mk] -= np.mean(resid[mk])
    return resid


def detrend_causal_onesided_gauss(y_log: np.ndarray, months: np.ndarray, years: np.ndarray, sigma_mo: float = 18.0) -> np.ndarray:
    """
    Pipeline (a): 100% strictly zero-look-ahead one-sided trailing Gaussian kernel smoother
    (sigma=18 mo, weights strictly for s <= t within the same <2004 / >=2004 regime) +
    trailing 10-year past-only calendar-month deseasonalization (strictly s <= t).
    """
    y = y_log.astype(float).copy()
    n = len(y)
    tau = years * 12 + (months - 1)
    reg = (years >= 2004).astype(int)
    trend = np.zeros(n, dtype=float)
    idx = np.arange(n)
    for t in range(n):
        m = (idx <= t) & (reg == reg[t])
        dt = (tau[t] - tau[m]).astype(float)
        w = np.exp(-0.5 * (dt / sigma_mo) ** 2)
        trend[t] = float(np.sum(w * y[m]) / np.sum(w))
    r_tr = y - trend
    resid = np.zeros(n, dtype=float)
    for t in range(n):
        mk = (idx <= t) & (months == months[t]) & ((years[t] - years) <= 9)
        if mk.sum() >= 2:
            resid[t] = r_tr[t] - float(np.mean(r_tr[mk]))
        else:
            resid[t] = r_tr[t]
    return resid


def detrend_within_window_linear(y_log_win: np.ndarray, months_win: np.ndarray, years_win: np.ndarray) -> np.ndarray:
    """
    Pipeline (b): Pure within-window (local trailing window) linear trend removal +
    within-window calendar-month mean removal. Uses ZERO observations outside the window.
    """
    t = (years_win * 12 + (months_win - 1)).astype(float)
    t = t - t[0]
    slope, intercept = np.polyfit(t, y_log_win, 1)
    r = y_log_win - (intercept + slope * t)
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


def detrend_within_window_gauss(y_log_win: np.ndarray, months_win: np.ndarray, years_win: np.ndarray, sigma_mo: float = 18.0) -> np.ndarray:
    """
    Pipeline (c): Strictly causal within-window Gaussian smoother (sigma=18 mo, split at 2004 if straddling)
    + within-window calendar-month mean removal. Uses ZERO observations outside the trailing window [T-W+1, T],
    avoiding both future look-ahead and one-sided phase-lag slope bias.
    """
    n = len(y_log_win)
    trend = np.zeros(n, dtype=float)
    m_pre = years_win < 2004
    m_post = years_win >= 2004
    if m_pre.sum() > 6:
        trend[m_pre] = ndimage.gaussian_filter1d(y_log_win[m_pre], sigma=sigma_mo, mode="nearest")
    elif m_pre.sum() > 0:
        trend[m_pre] = float(np.mean(y_log_win[m_pre]))
    if m_post.sum() > 6:
        trend[m_post] = ndimage.gaussian_filter1d(y_log_win[m_post], sigma=sigma_mo, mode="nearest")
    elif m_post.sum() > 0:
        trend[m_post] = float(np.mean(y_log_win[m_post]))
    r = y_log_win - trend
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


def label_outcome_standard(disease: str, end_year: int) -> int:
    """Exact Module 2 / Module 6 outcome labels."""
    if (disease == "Polio" and 1984 <= end_year <= 1990) or (disease == "Pertussis" and 2004 <= end_year <= 2019):
        return 1
    if (
        (disease == "Polio" and 1991 <= end_year <= 1999)
        or (disease == "Diphtheria" and 1980 <= end_year <= 1999)
        or (disease == "ECM" and 1988 <= end_year <= 2019)
        or (disease == "Pertussis" and 1990 <= end_year <= 1999)
    ):
        return 0
    return -1


def compute_rolling_ews_table(
    raw_store: dict,
    detrender: str,
    window_years: int = 5,
    min_months: int = 48,
    sigma_mo: float = 18.0,
) -> pd.DataFrame:
    """Compute rolling trailing EWS across all 6 pathogens for a given detrender and window length."""
    rows = []
    start_ey = 1950 + window_years
    for d in SIX_PATHOGENS:
        vals, yrs, mos = raw_store[d]
        ylog = np.log1p(vals)
        if detrender == "original_twosided_gauss":
            r_full = detrend_original_twosided(ylog, mos, yrs, sigma_mo=sigma_mo)
        elif detrender == "causal_onesided_gauss":
            r_full = detrend_causal_onesided_gauss(ylog, mos, yrs, sigma_mo=sigma_mo)
        else:
            r_full = None

        for ey in range(start_ey, 2026):
            wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
            if wk.sum() < min_months:
                continue
            vw = vals[wk]
            ann_mean = float(vw.sum() / (len(vw) / 12.0))
            if ann_mean < 1.0:
                rows.append(dict(disease=d, end_year=ey, ann_mean=ann_mean, ar1_spearman=np.nan, reddening=np.nan))
                continue
            if detrender in ("original_twosided_gauss", "causal_onesided_gauss"):
                rw = r_full[wk]
            elif detrender == "causal_within_linear":
                rw = detrend_within_window_linear(ylog[wk], mos[wk], yrs[wk])
            elif detrender == "causal_within_gauss":
                rw = detrend_within_window_gauss(ylog[wk], mos[wk], yrs[wk], sigma_mo=sigma_mo)
            else:
                raise ValueError(f"Unknown detrender: {detrender}")

            if np.std(rw) < 1e-9 or len(rw) < 24:
                ar1_s, red = np.nan, np.nan
            else:
                ar1_s = fast_spearman_ar1(rw)
                red = spectral_reddening(rw)
            rows.append(dict(disease=d, end_year=ey, ann_mean=ann_mean, ar1_spearman=ar1_s, reddening=red))

    df = pd.DataFrame(rows)
    # Strictly causal expanding-past empirical CDF across all 6 pathogens up to end_year
    for c in ["ar1_spearman", "reddening"]:
        df[c + "_causal_cdf"] = np.nan
    for ey in sorted(df["end_year"].unique()):
        hm = df["end_year"] <= ey
        cm = df["end_year"] == ey
        for c in ["ar1_spearman", "reddening"]:
            ref = np.sort(df.loc[hm, c].dropna().values)
            cv = df.loc[cm, c].values
            if len(ref) >= 10:
                cdf = np.searchsorted(ref, cv, side="right") / float(len(ref))
                cdf = np.where(np.isfinite(cv), cdf, 0.5)
            else:
                cdf = np.full(len(cv), 0.5)
            df.loc[cm, c + "_causal_cdf"] = cdf
    df["ews_causal_cdf"] = 0.5 * df["ar1_spearman_causal_cdf"] + 0.5 * df["reddening_causal_cdf"]
    return df


def verify_zero_lookahead(raw_store: dict) -> dict:
    """
    Formal mathematical perturbation test proving bit-for-bit zero look-ahead:
    Corrupts all observations strictly after 2012 (year > 2012) by x1000 + spikes,
    recomputes every detrender on Pertussis & ECM, and verifies max |diff| for end_year <= 2012.
    """
    cutoff_yr = 2012
    perturbed_store = {}
    rng_p = np.random.default_rng(999)
    for d in SIX_PATHOGENS:
        vals, yrs, mos = raw_store[d]
        vp = vals.copy()
        fut = yrs > cutoff_yr
        vp[fut] = vp[fut] * 1000.0 + rng_p.uniform(5000.0, 50000.0, size=fut.sum())
        perturbed_store[d] = (vp, yrs, mos)

    report = {}
    for det in ["original_twosided_gauss", "causal_onesided_gauss", "causal_within_linear", "causal_within_gauss"]:
        df_orig = compute_rolling_ews_table(raw_store, det)
        df_pert = compute_rolling_ews_table(perturbed_store, det)
        m = df_orig.merge(df_pert, on=["disease", "end_year"], suffixes=("_o", "_p"))
        m_pre = m[m.end_year <= cutoff_yr].dropna(subset=["ar1_spearman_o", "ar1_spearman_p"])
        max_ar1_diff = float(np.max(np.abs(m_pre["ar1_spearman_o"] - m_pre["ar1_spearman_p"])))
        max_red_diff = float(np.max(np.abs(m_pre["reddening_o"] - m_pre["reddening_p"])))
        report[det] = (max_ar1_diff, max_red_diff)
        if det != "original_twosided_gauss":
            assert max_ar1_diff < 1e-14 and max_red_diff < 1e-14, (
                f"LOOK-AHEAD LEAK DETECTED in {det}: ar1_diff={max_ar1_diff}, red_diff={max_red_diff}"
            )
    return report


# ==============================================================================
# Statistical Utility Functions (AUC, Exact Mann-Whitney, Bootstraps, Logistic)
# ==============================================================================

def fast_auc_from_arrays(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def exact_auc_mw(y_true: np.ndarray, scores: np.ndarray):
    """Exact Mann-Whitney ROC AUC, exact/asymptotic two-sided p-value, and TPR at <=10% FPR."""
    mask = np.isfinite(scores)
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan, np.nan, len(pos), len(neg)
    u_stat, p_mw = stats.mannwhitneyu(pos, neg, alternative="two-sided", method="auto")
    auc = float(u_stat / (len(pos) * len(neg)))
    # TPR at <= 10% FPR
    thresh = np.sort(np.unique(s))[::-1]
    tpr10 = 0.0
    for th in thresh:
        fpr = float(np.mean(neg >= th))
        tpr = float(np.mean(pos >= th))
        if fpr <= 0.10 + 1e-9:
            tpr10 = max(tpr10, tpr)
    return auc, float(p_mw), tpr10, len(pos), len(neg)


def stratified_boot_auc_ci(y_true: np.ndarray, scores: np.ndarray, rng: np.random.Generator, n_boot: int = 1000):
    mask = np.isfinite(scores)
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan
    boots = np.empty(n_boot)
    for b in range(n_boot):
        bp = rng.choice(pos, size=len(pos), replace=True)
        bn = rng.choice(neg, size=len(neg), replace=True)
        boots[b] = fast_auc_from_arrays(bp, bn)
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fit_ridge_logistic_balanced(X_tr: np.ndarray, y_tr: np.ndarray, C_reg: float = 0.5):
    """Class-balanced L2-regularized logistic regression (exact Module 6 solver)."""
    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_imp = X_tr.copy()
    for j in range(X_imp.shape[1]):
        X_imp[:, j] = np.where(np.isfinite(X_imp[:, j]), X_imp[:, j], med[j])
    mu = X_imp.mean(axis=0)
    sd = np.maximum(X_imp.std(axis=0), 1e-6)
    Z_tr = (X_imp - mu) / sd

    n = len(y_tr)
    w_pos = 0.5 / max(np.sum(y_tr == 1), 1)
    w_neg = 0.5 / max(np.sum(y_tr == 0), 1)
    sw = np.where(y_tr == 1, w_pos, w_neg) * n

    def loss_and_grad(w):
        b0 = w[0]
        bw = w[1:]
        logits = np.clip(b0 + Z_tr @ bw, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        nll = -np.mean(sw * (y_tr * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y_tr) * np.log(np.clip(1.0 - p, 1e-12, 1.0))))
        reg = 0.5 / C_reg * float(np.sum(bw ** 2)) / n
        err = sw * (p - y_tr) / n
        g0 = float(np.sum(err))
        gw = Z_tr.T @ err + (bw / (C_reg * n))
        return nll + reg, np.concatenate([[g0], gw])

    res = optimize.minimize(loss_and_grad, np.zeros(X_tr.shape[1] + 1), jac=True, method="BFGS")
    return res.x, med, mu, sd


def predict_ridge_logistic(X_te: np.ndarray, w_opt: np.ndarray, med: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    X_imp = X_te.copy()
    for j in range(X_imp.shape[1]):
        X_imp[:, j] = np.where(np.isfinite(X_imp[:, j]), X_imp[:, j], med[j])
    Z_te = (X_imp - mu) / sd
    logits = np.clip(w_opt[0] + Z_te @ w_opt[1:], -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-logits))


# ==============================================================================
# Task 1: True IAAFT vs Standard FT vs Stationary AR(1) Null Surrogates
# ==============================================================================

def generate_iaaft_surrogate(
    x_c: np.ndarray,
    x_sorted: np.ndarray,
    target_amp: np.ndarray,
    amp_norm: float,
    rng: np.random.Generator,
    max_iter: int = 200,
    spec_tol: float = 1e-5,
):
    """
    Genuine Iterative Amplitude-Adjusted Fourier Transform (Schreiber & Schmitz 1996, PRL 77:635).
    Alternates spectral amplitude matching and exact empirical marginal rank matching until
    rank order reaches a fixed point or relative spectral L2 error < spec_tol (or max_iter).
    Returns: (surrogate, n_iters, converged_flag, rel_spec_l2_err).
    """
    n = len(x_c)
    s = rng.permutation(x_c)
    prev_order = None
    converged = False
    n_iters = max_iter
    spec_err = np.nan

    for it in range(1, max_iter + 1):
        S = np.fft.rfft(s)
        mag = np.abs(S)
        # Preserve exact Hermitian real symmetry at DC & Nyquist
        phase_unit = np.where(mag > 1e-15, S / np.where(mag > 1e-15, mag, 1.0), 1.0 + 0.0j)
        s_spec = np.fft.irfft(target_amp * phase_unit, n=n)

        order = np.argsort(s_spec, kind="mergesort")
        s_new = np.empty(n, dtype=float)
        s_new[order] = x_sorted

        if prev_order is not None and np.array_equal(order, prev_order):
            s = s_new
            n_iters = it
            converged = True
            spec_err = float(np.linalg.norm(np.abs(np.fft.rfft(s)) - target_amp) / amp_norm)
            break

        # Also check spectral error every 5 iterations (or final)
        if it % 5 == 0 or it == max_iter:
            spec_err = float(np.linalg.norm(np.abs(np.fft.rfft(s_new)) - target_amp) / amp_norm)
            if spec_err < spec_tol:
                s = s_new
                n_iters = it
                converged = True
                break

        s = s_new
        prev_order = order

    if not np.isfinite(spec_err):
        spec_err = float(np.linalg.norm(np.abs(np.fft.rfft(s)) - target_amp) / amp_norm)
    return s, n_iters, converged, spec_err


def generate_ft_surrogate(n: int, target_amp: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Standard phase-randomized Fourier surrogate (exact linear spectrum, Gaussianized marginal)."""
    ph = rng.uniform(0.0, 2.0 * np.pi, size=len(target_amp))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(target_amp * np.exp(1j * ph), n=n)


def generate_ar1_surrogate(n: int, phi: float, sigma_eps: float, rng: np.random.Generator) -> np.ndarray:
    """Exact stationary Gaussian AR(1) null surrogate preserving lag-1 autocorrelation phi."""
    s = np.empty(n, dtype=float)
    std_stat = sigma_eps / np.sqrt(max(1.0 - phi * phi, 1e-6))
    s[0] = rng.normal(0.0, std_stat)
    eps = rng.normal(0.0, sigma_eps, size=n - 1)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + eps[t - 1]
    return s


def compute_window_taus_on_series(r_series: np.ndarray, window_slices: list[np.ndarray], end_years: np.ndarray) -> tuple[float, float]:
    """Compute Kendall tau of rolling 60-mo Spearman AR(1) and Spectral Reddening on a residual segment."""
    ar1_vals = np.empty(len(window_slices), dtype=float)
    red_vals = np.empty(len(window_slices), dtype=float)
    for i, sl in enumerate(window_slices):
        rs = r_series[sl]
        ar1_vals[i] = fast_spearman_ar1(rs)
        red_vals[i] = spectral_reddening(rs)
    ok_a = np.isfinite(ar1_vals)
    ok_r = np.isfinite(red_vals)
    tau_a = float(stats.kendalltau(end_years[ok_a], ar1_vals[ok_a])[0]) if ok_a.sum() >= 5 else 0.0
    tau_r = float(stats.kendalltau(end_years[ok_r], red_vals[ok_r])[0]) if ok_r.sum() >= 5 else 0.0
    return tau_a, tau_r


def run_task1_iaaft(raw_store: dict, df_ct2_ep: pd.DataFrame, rng: np.random.Generator, n_surr: int = 500) -> pd.DataFrame:
    """Task 1: IAAFT vs FT vs AR(1)-null across all 10 episodes (n_surr=500)."""
    print("\n[Task 1] Running IAAFT (max_iter=200) vs FT vs AR(1) Surrogates (n_surr=500, 10 episodes)...")
    t0 = time.time()

    # Recompute exact original Module 2 residuals
    resid_orig = {}
    for d in SIX_PATHOGENS:
        vals, yrs, mos = raw_store[d]
        resid_orig[d] = detrend_original_twosided(np.log1p(vals), mos, yrs, sigma_mo=18.0)

    ct2_lookup = df_ct2_ep.set_index("episode")
    rows = []

    for elbl, d, y0, y1, cat in EPISODES:
        vals, yrs, mos = raw_store[d]
        r_all = resid_orig[d]
        sub_mask = (yrs >= y0 - 4) & (yrs <= y1)
        r_sub = r_all[sub_mask]
        y_sub = yrs[sub_mask]
        n = len(r_sub)

        end_years = np.arange(y0, y1 + 1)
        window_slices = []
        ey_valid = []
        for ey in end_years:
            wk = np.where((y_sub >= ey - 4) & (y_sub <= ey))[0]
            if len(wk) >= 48:
                window_slices.append(wk)
                ey_valid.append(ey)
        ey_valid = np.array(ey_valid, dtype=int)

        # Exact observed Kendall taus + naive Kendall p
        ar1_obs = np.array([fast_spearman_ar1(r_sub[sl]) for sl in window_slices])
        red_obs = np.array([spectral_reddening(r_sub[sl]) for sl in window_slices])
        obs_tau_ar1, p_naive_ar1 = stats.kendalltau(ey_valid, ar1_obs)
        obs_tau_red, p_naive_red = stats.kendalltau(ey_valid, red_obs)

        # Prepare spectral & marginal targets
        x_c = r_sub - np.mean(r_sub)
        x_sorted = np.sort(x_c)
        target_amp = np.abs(np.fft.rfft(x_c))
        amp_norm = float(np.linalg.norm(target_amp) + 1e-12)
        obs_lag1_p = float(np.corrcoef(x_c[:-1], x_c[1:])[0, 1])

        # Stationary AR(1) OLS fit
        phi_hat = float(np.clip(np.dot(x_c[:-1], x_c[1:]) / max(np.dot(x_c[:-1], x_c[:-1]), 1e-12), -0.99, 0.99))
        eps = x_c[1:] - phi_hat * x_c[:-1]
        sigma_eps = float(np.std(eps, ddof=1))

        # 1) FT surrogates
        ft_taus_a = np.empty(n_surr)
        ft_taus_r = np.empty(n_surr)
        ft_ks = np.empty(n_surr)
        ft_spec_err = np.empty(n_surr)
        ft_lag1_err = np.empty(n_surr)

        # 2) IAAFT surrogates
        ia_taus_a = np.empty(n_surr)
        ia_taus_r = np.empty(n_surr)
        ia_iters = np.empty(n_surr, dtype=int)
        ia_conv = np.empty(n_surr, dtype=bool)
        ia_ks = np.empty(n_surr)
        ia_spec_err = np.empty(n_surr)
        ia_lag1_err = np.empty(n_surr)

        # 3) AR(1) parametric null surrogates
        ar_taus_a = np.empty(n_surr)
        ar_taus_r = np.empty(n_surr)

        for s in range(n_surr):
            # FT
            s_ft = generate_ft_surrogate(n, target_amp, rng)
            ft_taus_a[s], ft_taus_r[s] = compute_window_taus_on_series(s_ft, window_slices, ey_valid)
            ft_ks[s] = float(stats.ks_2samp(s_ft, x_c).statistic)
            ft_spec_err[s] = float(np.linalg.norm(np.abs(np.fft.rfft(s_ft)) - target_amp) / amp_norm)
            ft_lag1_err[s] = abs(float(np.corrcoef(s_ft[:-1], s_ft[1:])[0, 1]) - obs_lag1_p)

            # IAAFT
            s_ia, n_it, conv, sp_err = generate_iaaft_surrogate(x_c, x_sorted, target_amp, amp_norm, rng, max_iter=200)
            ia_taus_a[s], ia_taus_r[s] = compute_window_taus_on_series(s_ia, window_slices, ey_valid)
            ia_iters[s] = n_it
            ia_conv[s] = conv
            ia_ks[s] = float(stats.ks_2samp(s_ia, x_c).statistic)
            ia_spec_err[s] = sp_err
            ia_lag1_err[s] = abs(float(np.corrcoef(s_ia[:-1], s_ia[1:])[0, 1]) - obs_lag1_p)

            # AR(1) parametric null
            s_ar = generate_ar1_surrogate(n, phi_hat, sigma_eps, rng)
            ar_taus_a[s], ar_taus_r[s] = compute_window_taus_on_series(s_ar, window_slices, ey_valid)

        def emp_ps(null_taus, obs_t):
            p_two = float((np.sum(np.abs(null_taus) >= abs(obs_t)) + 1.0) / (n_surr + 1.0))
            if obs_t >= 0:
                p_one = float((np.sum(null_taus >= obs_t) + 1.0) / (n_surr + 1.0))
            else:
                p_one = float((np.sum(null_taus <= obs_t) + 1.0) / (n_surr + 1.0))
            return p_two, p_one

        for m_name, obs_t, p_nv, ft_t, ia_t, ar_t, ct2_col in [
            ("ar1_spearman", obs_tau_ar1, p_naive_ar1, ft_taus_a, ia_taus_a, ar_taus_a, "p_surrogate_ar1s"),
            ("reddening", obs_tau_red, p_naive_red, ft_taus_r, ia_taus_r, ar_taus_r, "p_surrogate_red"),
        ]:
            p_ft_2, p_ft_1 = emp_ps(ft_t, obs_t)
            p_ia_2, p_ia_1 = emp_ps(ia_t, obs_t)
            p_ar_2, p_ar_1 = emp_ps(ar_t, obs_t)
            ct2_p = float(ct2_lookup.loc[elbl, ct2_col]) if elbl in ct2_lookup.index else np.nan
            rows.append(
                dict(
                    episode=elbl,
                    disease=d,
                    category=cat,
                    years=f"{y0}-{y1}",
                    n_yrs=len(ey_valid),
                    n_months=n,
                    metric=m_name,
                    obs_tau=round(float(obs_t), 4),
                    p_kendall_naive=round(float(p_nv), 5),
                    p_ft_two_sided=round(p_ft_2, 4),
                    p_ft_one_sided=round(p_ft_1, 4),
                    p_iaaft_two_sided=round(p_ia_2, 4),
                    p_iaaft_one_sided=round(p_ia_1, 4),
                    p_ar1_two_sided=round(p_ar_2, 4),
                    p_ar1_one_sided=round(p_ar_1, 4),
                    ct2_orig_p_ft400=round(ct2_p, 4),
                    ar1_phi_hat=round(phi_hat, 4),
                    n_surr=n_surr,
                    iaaft_mean_iters=round(float(np.mean(ia_iters)), 2),
                    iaaft_conv_frac=round(float(np.mean(ia_conv)), 4),
                    iaaft_marginal_ks_mean=round(float(np.mean(ia_ks)), 6),
                    ft_marginal_ks_mean=round(float(np.mean(ft_ks)), 4),
                    iaaft_spec_l2_err_mean=round(float(np.mean(ia_spec_err)), 5),
                    ft_spec_l2_err_mean=round(float(np.mean(ft_spec_err)), 6),
                    iaaft_lag1_abs_err_mean=round(float(np.mean(ia_lag1_err)), 5),
                    ft_lag1_abs_err_mean=round(float(np.mean(ft_lag1_err)), 5),
                )
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "ct8_iaaft_vs_ft_surrogates.csv", index=False)
    print(f"  Completed Task 1 in {time.time() - t0:.1f}s -> ct8_iaaft_vs_ft_surrogates.csv ({len(df_out)} rows)")
    return df_out


# ==============================================================================
# Task 2: Truly Zero-Look-Ahead Causal Detrending & Deseasonalization
# ==============================================================================

def build_detrender_series_dict(raw_store: dict, df_ct6: pd.DataFrame, window_years: int = 5, min_months: int = 48) -> dict:
    """
    Build full panel series for all 4 detrenders merged with Cori Rt, Farrington Z, TSIR from ct6.
    Returns dict[detrender_name] -> DataFrame with EWS + causal CDFs + Hybrid Ensemble + outcome_label.
    """
    ct6_cols = [
        "disease", "end_year",
        "cori_rt_level", "cori_rt_slope", "farrington_z", "tsir_susc_drift",
        "cori_rt_level_causal_cdf", "farrington_z_causal_cdf", "tsir_susc_drift_causal_cdf",
    ]
    df_ct6_sub = df_ct6[ct6_cols].copy()

    out = {}
    for det in ["original_twosided_gauss", "causal_onesided_gauss", "causal_within_linear", "causal_within_gauss"]:
        df_e = compute_rolling_ews_table(raw_store, det, window_years=window_years, min_months=min_months)
        df_m = df_e.merge(df_ct6_sub, on=["disease", "end_year"], how="left")
        df_m["ens_hybrid_ews_rt_farr"] = (
            0.70 * df_m["ews_causal_cdf"]
            + 0.15 * df_m["cori_rt_level_causal_cdf"]
            + 0.15 * df_m["farrington_z_causal_cdf"]
        )
        df_m["outcome_label"] = [label_outcome_standard(r.disease, r.end_year) for r in df_m.itertuples()]
        out[det] = df_m
    return out


def get_benchmark_strata(df_m: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    df_cls = df_m[df_m.outcome_label.isin([0, 1])].copy()
    sub_all = df_cls[df_cls.ann_mean <= 15000].copy()
    sub_matched = df_cls[df_cls.ann_mean.between(1000, 10000)].copy()
    sub_presurge = df_cls[
        ((df_cls.outcome_label == 1) & (((df_cls.disease == "Pertussis") & (df_cls.end_year <= 2014)) | ((df_cls.disease == "Polio") & (df_cls.end_year <= 1989))))
        | ((df_cls.outcome_label == 0) & (df_cls.ann_mean.between(1000, 10000)))
    ].copy()
    return [
        ("All_Suppression_<=15k", sub_all),
        ("Matched_Volume_1k_10k", sub_matched),
        ("Strictly_PreSurge_vs_MatchedElim", sub_presurge),
    ]


def run_task2_causal_ews(series_dict: dict, leak_report: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Task 2: Compare original vs truly causal detrenders on ROC AUC (3 strata) and Episode Kendall tau (10 episodes)."""
    print("\n[Task 2] Evaluating Truly Zero-Look-Ahead Causal Detrenders (ROC AUC & Episode Kendall Tau)...")
    t0 = time.time()

    rows = []
    detrenders = ["original_twosided_gauss", "causal_onesided_gauss", "causal_within_linear", "causal_within_gauss"]
    roc_metrics = [
        ("Spearman_AR1", "ar1_spearman"),
        ("Spectral_Reddening", "reddening"),
        ("Composite_EWS_CausalCDF", "ews_causal_cdf"),
        ("Hybrid_EWS_Rt_Farr_Ensemble", "ens_hybrid_ews_rt_farr"),
    ]

    # Store original estimates for exact delta_vs_original
    orig_roc_vals = {}
    orig_tau_vals = {}

    # Part A: ROC AUC across 3 strata
    for det in detrenders:
        df_m = series_dict[det]
        leak_ar1, leak_red = leak_report[det]
        for s_lbl, df_s in get_benchmark_strata(df_m):
            y = df_s["outcome_label"].values
            for m_lbl, col in roc_metrics:
                sc = df_s[col].values
                auc, p_mw, tpr10, n_pos, n_neg = exact_auc_mw(y, sc)
                ci_lo, ci_hi = stratified_boot_auc_ci(y, sc, rng, n_boot=1000)
                if det == "original_twosided_gauss":
                    orig_roc_vals[(s_lbl, m_lbl)] = auc
                orig_v = orig_roc_vals[(s_lbl, m_lbl)]
                rows.append(
                    dict(
                        analysis_type="ROC_AUC",
                        detrender=det,
                        zero_lookahead_verified=(leak_ar1 < 1e-14 and leak_red < 1e-14),
                        lookahead_max_diff_ar1=round(leak_ar1, 6),
                        stratum_or_episode=s_lbl,
                        metric=m_lbl,
                        n_pos_or_yrs=n_pos,
                        n_neg=n_neg,
                        estimate=round(auc, 4) if np.isfinite(auc) else np.nan,
                        ci_lo=round(ci_lo, 4) if np.isfinite(ci_lo) else np.nan,
                        ci_hi=round(ci_hi, 4) if np.isfinite(ci_hi) else np.nan,
                        p_value=round(p_mw, 6) if np.isfinite(p_mw) else np.nan,
                        tpr_at_10fpr=round(tpr10, 4) if np.isfinite(tpr10) else np.nan,
                        val_start=np.nan,
                        val_end=np.nan,
                        orig_estimate=round(orig_v, 4) if np.isfinite(orig_v) else np.nan,
                        delta_vs_orig=round(auc - orig_v, 4) if np.isfinite(auc) and np.isfinite(orig_v) else np.nan,
                    )
                )

    # Part B: Episode Kendall Tau across all 10 episodes
    ep_metrics = [
        ("Spearman_AR1", "ar1_spearman"),
        ("Spectral_Reddening", "reddening"),
        ("Hybrid_EWS_Rt_Farr_Ensemble", "ens_hybrid_ews_rt_farr"),
    ]
    for det in detrenders:
        df_m = series_dict[det]
        leak_ar1, leak_red = leak_report[det]
        for elbl, d, y0, y1, _cat in EPISODES:
            g = df_m[(df_m.disease == d) & (df_m.end_year.between(y0, y1))].sort_values("end_year")
            for m_lbl, col in ep_metrics:
                gs = g.dropna(subset=[col])
                if len(gs) >= 5:
                    tau, p_k = stats.kendalltau(gs["end_year"], gs[col])
                    v_start = float(gs[col].iloc[0])
                    v_end = float(gs[col].iloc[-1])
                else:
                    tau, p_k, v_start, v_end = np.nan, np.nan, np.nan, np.nan
                if det == "original_twosided_gauss":
                    orig_tau_vals[(elbl, m_lbl)] = tau
                orig_v = orig_tau_vals[(elbl, m_lbl)]
                rows.append(
                    dict(
                        analysis_type="Episode_Kendall_Tau",
                        detrender=det,
                        zero_lookahead_verified=(leak_ar1 < 1e-14 and leak_red < 1e-14),
                        lookahead_max_diff_ar1=round(leak_ar1, 6),
                        stratum_or_episode=elbl,
                        metric=m_lbl,
                        n_pos_or_yrs=len(gs),
                        n_neg=np.nan,
                        estimate=round(float(tau), 4) if np.isfinite(tau) else np.nan,
                        ci_lo=np.nan,
                        ci_hi=np.nan,
                        p_value=round(float(p_k), 6) if np.isfinite(p_k) else np.nan,
                        tpr_at_10fpr=np.nan,
                        val_start=round(v_start, 4) if np.isfinite(v_start) else np.nan,
                        val_end=round(v_end, 4) if np.isfinite(v_end) else np.nan,
                        orig_estimate=round(float(orig_v), 4) if np.isfinite(orig_v) else np.nan,
                        delta_vs_orig=round(float(tau - orig_v), 4) if np.isfinite(tau) and np.isfinite(orig_v) else np.nan,
                    )
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "ct8_truly_causal_ews_roc.csv", index=False)
    print(f"  Completed Task 2 in {time.time() - t0:.1f}s -> ct8_truly_causal_ews_roc.csv ({len(df_out)} rows)")
    return df_out


# ==============================================================================
# Task 3: Non-Overlapping Windows, Block/Cluster Bootstrap & Prospective Split
# ==============================================================================

def assemble_unified_panel(series_dict: dict) -> pd.DataFrame:
    """Merge all 4 detrenders' EWS & Hybrid scores alongside classical surveillance baselines into one panel."""
    base = series_dict["original_twosided_gauss"][
        [
            "disease", "end_year", "ann_mean", "outcome_label",
            "cori_rt_level", "farrington_z", "tsir_susc_drift",
            "ar1_spearman", "reddening", "ens_hybrid_ews_rt_farr",
        ]
    ].rename(
        columns={
            "ar1_spearman": "ar1_orig",
            "reddening": "red_orig",
            "ens_hybrid_ews_rt_farr": "hybrid_orig",
        }
    )
    for det, suf in [
        ("causal_onesided_gauss", "causal1s"),
        ("causal_within_linear", "withinlin"),
        ("causal_within_gauss", "withingauss"),
    ]:
        sub = series_dict[det][["disease", "end_year", "ar1_spearman", "reddening", "ens_hybrid_ews_rt_farr"]].rename(
            columns={
                "ar1_spearman": f"ar1_{suf}",
                "reddening": f"red_{suf}",
                "ens_hybrid_ews_rt_farr": f"hybrid_{suf}",
            }
        )
        base = base.merge(sub, on=["disease", "end_year"], how="left")
    return base


UNIFIED_MODELS = [
    ("Naive_Annual_Cases", "ann_mean", "Baseline"),
    ("Cori_Renewal_Rt", "cori_rt_level", "Renewal_Rt"),
    ("Farrington_Exceedance_Z", "farrington_z", "Aberration"),
    ("TSIR_Susceptible_Drift", "tsir_susc_drift", "SemiMech_TSIR"),
    ("Spearman_AR1_Orig", "ar1_orig", "EWS_Orig"),
    ("Spectral_Reddening_Orig", "red_orig", "EWS_Orig"),
    ("Hybrid_EWS_Rt_Farr_Orig", "hybrid_orig", "Hybrid_Orig"),
    ("Spearman_AR1_CausalOneSided", "ar1_causal1s", "EWS_CausalOneSided"),
    ("Spectral_Reddening_CausalOneSided", "red_causal1s", "EWS_CausalOneSided"),
    ("Hybrid_EWS_Rt_Farr_CausalOneSided", "hybrid_causal1s", "Hybrid_CausalOneSided"),
    ("Spearman_AR1_CausalWithinLin", "ar1_withinlin", "EWS_CausalWithinLin"),
    ("Spectral_Reddening_CausalWithinLin", "red_withinlin", "EWS_CausalWithinLin"),
    ("Hybrid_EWS_Rt_Farr_CausalWithinLin", "hybrid_withinlin", "Hybrid_CausalWithinLin"),
    ("Spearman_AR1_CausalWithinGauss", "ar1_withingauss", "EWS_CausalWithinGauss"),
    ("Spectral_Reddening_CausalWithinGauss", "red_withingauss", "EWS_CausalWithinGauss"),
    ("Hybrid_EWS_Rt_Farr_CausalWithinGauss", "hybrid_withingauss", "Hybrid_CausalWithinGauss"),
]


def build_class_circular_blocks(ep_groups: list[np.ndarray], block_len: int) -> list[np.ndarray]:
    """
    Build all contiguous within-episode circular blocks of length min(L, n_e).
    Each episode contributes n_e circular starting blocks so observation marginal weights
    are exact (reduces strictly to stratified i.i.d. bootstrap at L=1) while preserving
    contiguous within-episode temporal autocorrelation and avoiding variance collapse on
    short episodes (n_e = 4-6 yr).
    """
    blocks = []
    for idx_arr in ep_groups:
        n_e = len(idx_arr)
        L = min(block_len, n_e)
        for st in range(n_e):
            blocks.append(idx_arr[(st + np.arange(L)) % n_e])
    return blocks


def draw_cbb_indices(
    pos_blocks: list[np.ndarray],
    neg_blocks: list[np.ndarray],
    n_pos: int,
    n_neg: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Class-stratified multi-episode Circular Block Bootstrap index generator."""
    pi, tot_p = [], 0
    n_pb = len(pos_blocks)
    while tot_p < n_pos:
        blk = pos_blocks[int(rng.integers(0, n_pb))]
        pi.append(blk)
        tot_p += len(blk)
    ni, tot_n = [], 0
    n_nb = len(neg_blocks)
    while tot_n < n_neg:
        blk = neg_blocks[int(rng.integers(0, n_nb))]
        ni.append(blk)
        tot_n += len(blk)
    return np.concatenate([np.concatenate(pi)[:n_pos], np.concatenate(ni)[:n_neg]])


def draw_episode_cluster_indices(pos_eps: list[np.ndarray], neg_eps: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Stratified Episode-Cluster Bootstrap: resample positive episodes and negative episodes intact with replacement."""
    p_draw = rng.integers(0, len(pos_eps), size=len(pos_eps))
    n_draw = rng.integers(0, len(neg_eps), size=len(neg_eps))
    return np.concatenate([pos_eps[i] for i in p_draw] + [neg_eps[j] for j in n_draw])


def draw_pathogen_cluster_indices(path_groups: list[np.ndarray], y_all: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Pathogen-Cluster Bootstrap: resample pathogens with replacement, conditioned on both classes present."""
    k = len(path_groups)
    while True:
        draw = rng.integers(0, k, size=k)
        idx = np.concatenate([path_groups[i] for i in draw])
        ys = y_all[idx]
        if np.any(ys == 1) and np.any(ys == 0):
            return idx


def paired_boot_p(obs_diff: float, boot_diffs: np.ndarray) -> float:
    valid = boot_diffs[np.isfinite(boot_diffs)]
    b = len(valid)
    if b == 0 or not np.isfinite(obs_diff):
        return np.nan
    if abs(obs_diff) < 1e-12:
        return 1.0
    if obs_diff > 0:
        p_one = (np.sum(valid <= 0.0) + 1.0) / (b + 1.0)
    else:
        p_one = (np.sum(valid >= 0.0) + 1.0) / (b + 1.0)
    return float(min(1.0, 2.0 * p_one))


def run_task3_validation(
    raw_store: dict,
    df_ct6: pd.DataFrame,
    series_5yr: dict,
    rng: np.random.Generator,
    n_boot: int = 2000,
) -> pd.DataFrame:
    """Task 3: Non-overlapping 5yr & 3yr windows, Block/Cluster Bootstraps (B=2000), Strict Pre->Post 2004 Split."""
    print("\n[Task 3] Running Non-Overlapping Windows, Block/Cluster Bootstraps (B=2,000), & Pre->Post-2004 Prospective Split...")
    t0 = time.time()

    df_5 = assemble_unified_panel(series_5yr)
    series_3yr = build_detrender_series_dict(raw_store, df_ct6, window_years=3, min_months=30)
    df_3 = assemble_unified_panel(series_3yr)

    rows = []

    # ------------------------------------------------------------------
    # 3(a) Non-Overlapping 5-year (all 5 offsets) & 3-year (all 3 offsets)
    # ------------------------------------------------------------------
    for val_type, df_panel, period in [
        ("NonOverlap_5yr_All5Offsets", df_5, 5),
        ("NonOverlap_3yr_W36m_All3Offsets", df_3, 3),
    ]:
        for s_lbl, df_s in get_benchmark_strata(df_panel):
            for m_lbl, col, fam in UNIFIED_MODELS:
                aucs_k, p_mw_k, npos_k, nneg_k = [], [], [], []
                for k in range(period):
                    sub_k = df_s[(df_s["end_year"] % period) == k]
                    auc, p_mw, _tpr, n_p, n_n = exact_auc_mw(sub_k["outcome_label"].values, sub_k[col].values)
                    aucs_k.append(auc)
                    p_mw_k.append(p_mw)
                    npos_k.append(n_p)
                    nneg_k.append(n_n)
                aucs_arr = np.array(aucs_k, dtype=float)
                pmw_arr = np.array(p_mw_k, dtype=float)
                ok = np.isfinite(aucs_arr)
                ok_p = np.isfinite(pmw_arr) & (pmw_arr > 0)
                # Wilson (2019) harmonic mean p-value (valid under arbitrary dependence across phase offsets)
                p_hmp = float(ok_p.sum() / np.sum(1.0 / pmw_arr[ok_p])) if ok_p.sum() > 0 else np.nan
                rows.append(
                    dict(
                        validation_type=val_type,
                        stratum=s_lbl,
                        model=m_lbl,
                        family=fam,
                        n_pos=f"{min(npos_k)}-{max(npos_k)}",
                        n_neg=f"{min(nneg_k)}-{max(nneg_k)}",
                        auc=round(float(np.nanmean(aucs_arr)), 4) if ok.any() else np.nan,
                        ci_lo_or_min=round(float(np.nanmin(aucs_arr)), 4) if ok.any() else np.nan,
                        ci_hi_or_max=round(float(np.nanmax(aucs_arr)), 4) if ok.any() else np.nan,
                        p_mw_or_hmp=round(p_hmp, 5) if np.isfinite(p_hmp) else np.nan,
                        p_mw_median=round(float(np.nanmedian(pmw_arr)), 5) if ok_p.any() else np.nan,
                        p_mw_range=f"[{np.nanmin(pmw_arr):.4f}, {np.nanmax(pmw_arr):.4f}]" if ok_p.any() else "",
                        n_offsets_p05=int(np.sum(pmw_arr[ok_p] < 0.05)),
                        offset_aucs=";".join(f"{a:.3f}" if np.isfinite(a) else "nan" for a in aucs_arr),
                        delta_vs_cases=np.nan,
                        delta_cases_ci="",
                        p_vs_cases=np.nan,
                        delta_vs_cori_rt=np.nan,
                        delta_rt_ci="",
                        p_vs_cori_rt=np.nan,
                        pre2004_th_10fpr=np.nan,
                        oot_sensitivity=np.nan,
                        oot_specificity=np.nan,
                        first_alarm_yr=np.nan,
                        first_sustained_2yr_alarm=np.nan,
                        lead_time_sustained_yr=np.nan,
                        notes=f"exact_MW_across_{period}_offsets",
                    )
                )

    # ------------------------------------------------------------------
    # 3(b) Block & Cluster Bootstraps (B = 2,000 replicates)
    # ------------------------------------------------------------------
    for s_lbl, df_s in get_benchmark_strata(df_5):
        df_s = df_s.sort_values(["disease", "outcome_label", "end_year"]).reset_index(drop=True)
        y_all = df_s["outcome_label"].values.astype(int)
        n_pos_tot = int((y_all == 1).sum())
        n_neg_tot = int((y_all == 0).sum())

        # Group indices by contiguous (disease, outcome_label) episode and by pathogen
        ep_groups = []
        pos_eps = []
        neg_eps = []
        for (_d, y_lbl), g in df_s.groupby(["disease", "outcome_label"], sort=True):
            idx_e = g.sort_values("end_year").index.values
            ep_groups.append(idx_e)
            if y_lbl == 1:
                pos_eps.append(idx_e)
            else:
                neg_eps.append(idx_e)
        path_groups = [g.index.values for _, g in df_s.groupby("disease", sort=True)]

        # Precompute score arrays for all models
        score_mat = {m_lbl: df_s[col].values.astype(float) for m_lbl, col, _ in UNIFIED_MODELS}
        point_aucs = {}
        for m_lbl, col, _ in UNIFIED_MODELS:
            auc_pt, _, _, _, _ = exact_auc_mw(y_all, score_mat[m_lbl])
            point_aucs[m_lbl] = auc_pt

        pos_blocks_L3 = build_class_circular_blocks(pos_eps, 3)
        neg_blocks_L3 = build_class_circular_blocks(neg_eps, 3)
        pos_blocks_L5 = build_class_circular_blocks(pos_eps, 5)
        neg_blocks_L5 = build_class_circular_blocks(neg_eps, 5)

        for boot_type in ["Circular_Block_Boot_L3", "Circular_Block_Boot_L5", "Episode_Cluster_Boot", "Pathogen_Cluster_Boot"]:
            # Generate B paired index arrays once per (stratum, boot_type)
            boot_aucs = {m_lbl: np.full(n_boot, np.nan) for m_lbl, _, _ in UNIFIED_MODELS}
            for b in range(n_boot):
                if boot_type == "Circular_Block_Boot_L3":
                    idx = draw_cbb_indices(pos_blocks_L3, neg_blocks_L3, n_pos_tot, n_neg_tot, rng)
                elif boot_type == "Circular_Block_Boot_L5":
                    idx = draw_cbb_indices(pos_blocks_L5, neg_blocks_L5, n_pos_tot, n_neg_tot, rng)
                elif boot_type == "Episode_Cluster_Boot":
                    idx = draw_episode_cluster_indices(pos_eps, neg_eps, rng)
                else:
                    idx = draw_pathogen_cluster_indices(path_groups, y_all, rng)

                yb = y_all[idx]
                pos_m = yb == 1
                neg_m = yb == 0
                for m_lbl, _, _ in UNIFIED_MODELS:
                    sb = score_mat[m_lbl][idx]
                    sp = sb[pos_m]
                    sn = sb[neg_m]
                    sp = sp[np.isfinite(sp)]
                    sn = sn[np.isfinite(sn)]
                    if len(sp) > 0 and len(sn) > 0:
                        boot_aucs[m_lbl][b] = fast_auc_from_arrays(sp, sn)

            b_cases = boot_aucs["Naive_Annual_Cases"]
            b_rt = boot_aucs["Cori_Renewal_Rt"]

            for m_lbl, _col, fam in UNIFIED_MODELS:
                ba = boot_aucs[m_lbl]
                ba_ok = ba[np.isfinite(ba)]
                obs_a = point_aucs[m_lbl]

                diff_c = ba - b_cases
                dc_ok = diff_c[np.isfinite(diff_c)]
                obs_dc = obs_a - point_aucs["Naive_Annual_Cases"]
                p_dc = paired_boot_p(obs_dc, dc_ok)

                diff_r = ba - b_rt
                dr_ok = diff_r[np.isfinite(diff_r)]
                obs_dr = obs_a - point_aucs["Cori_Renewal_Rt"]
                p_dr = paired_boot_p(obs_dr, dr_ok)

                rows.append(
                    dict(
                        validation_type=boot_type,
                        stratum=s_lbl,
                        model=m_lbl,
                        family=fam,
                        n_pos=str(n_pos_tot),
                        n_neg=str(n_neg_tot),
                        auc=round(obs_a, 4) if np.isfinite(obs_a) else np.nan,
                        ci_lo_or_min=round(float(np.percentile(ba_ok, 2.5)), 4) if len(ba_ok) > 0 else np.nan,
                        ci_hi_or_max=round(float(np.percentile(ba_ok, 97.5)), 4) if len(ba_ok) > 0 else np.nan,
                        p_mw_or_hmp=np.nan,
                        p_mw_median=np.nan,
                        p_mw_range="",
                        n_offsets_p05=np.nan,
                        offset_aucs="",
                        delta_vs_cases=round(obs_dc, 4) if np.isfinite(obs_dc) else np.nan,
                        delta_cases_ci=f"[{np.percentile(dc_ok, 2.5):.4f}, {np.percentile(dc_ok, 97.5):.4f}]" if len(dc_ok) > 0 else "",
                        p_vs_cases=round(p_dc, 4) if np.isfinite(p_dc) else np.nan,
                        delta_vs_cori_rt=round(obs_dr, 4) if np.isfinite(obs_dr) else np.nan,
                        delta_rt_ci=f"[{np.percentile(dr_ok, 2.5):.4f}, {np.percentile(dr_ok, 97.5):.4f}]" if len(dr_ok) > 0 else "",
                        p_vs_cori_rt=round(p_dr, 4) if np.isfinite(p_dr) else np.nan,
                        pre2004_th_10fpr=np.nan,
                        oot_sensitivity=np.nan,
                        oot_specificity=np.nan,
                        first_alarm_yr=np.nan,
                        first_sustained_2yr_alarm=np.nan,
                        lead_time_sustained_yr=np.nan,
                        notes=f"B={n_boot}_n_ep_pos={len(pos_eps)}_n_ep_neg={len(neg_eps)}_n_path={len(path_groups)}",
                    )
                )

    # ------------------------------------------------------------------
    # 3(c) Strict Temporal-Split Prospective Validation (Pre-2004 -> Post-2004)
    # ------------------------------------------------------------------
    # Pre-2004 labeled dataset: Polio 1983-1990 (y=1), Polio 1991-1999 (y=0),
    # Diphtheria 1980-1999 (y=0), ECM 1988-2003 (y=0), wP-Pertussis 1990-1999 (y=0)
    def label_pre2004(row):
        d, y = row["disease"], row["end_year"]
        if d == "Polio" and 1983 <= y <= 1990:
            return 1
        if (
            (d == "Polio" and 1991 <= y <= 1999)
            or (d == "Diphtheria" and 1980 <= y <= 1999)
            or (d == "ECM" and 1988 <= y <= 2003)
            or (d == "Pertussis" and 1990 <= y <= 1999)
        ):
            return 0
        return -1

    def label_post2004(row):
        d, y = row["disease"], row["end_year"]
        if d == "Pertussis" and 2004 <= y <= 2019:
            return 1
        if d == "ECM" and 2004 <= y <= 2019:
            return 0
        return -1

    df_5p = df_5.copy()
    df_5p["lbl_pre"] = df_5p.apply(label_pre2004, axis=1)
    df_5p["lbl_post"] = df_5p.apply(label_post2004, axis=1)
    df_pert_post = df_5p[(df_5p.disease == "Pertussis") & (df_5p.end_year.between(2004, 2024))].sort_values("end_year").copy()

    prospective_configs = [
        (
            "Post2004_Matched_1k_10k",
            df_5p[(df_5p.lbl_pre.isin([0, 1])) & (df_5p.ann_mean.between(1000, 10000))],
            df_5p[(df_5p.lbl_post.isin([0, 1])) & (df_5p.ann_mean.between(1000, 10000))],
        ),
        (
            "Post2004_PreSurge_2004_2014_vs_MatchedECM",
            df_5p[(df_5p.lbl_pre.isin([0, 1])) & (df_5p.ann_mean.between(1000, 10000))],
            df_5p[
                ((df_5p.lbl_post == 1) & (df_5p.end_year <= 2014))
                | ((df_5p.lbl_post == 0) & (df_5p.ann_mean.between(1000, 10000)))
            ],
        ),
        (
            "Post2004_AllLow_<=15k",
            df_5p[(df_5p.lbl_pre.isin([0, 1])) & (df_5p.ann_mean <= 15000)],
            df_5p[(df_5p.lbl_post.isin([0, 1])) & (df_5p.ann_mean <= 15000)],
        ),
        (
            "Post2004_PreSurge_2004_2014_vs_AllECM",
            df_5p[(df_5p.lbl_pre.isin([0, 1])) & (df_5p.ann_mean <= 15000)],
            df_5p[
                ((df_5p.lbl_post == 1) & (df_5p.end_year <= 2014))
                | ((df_5p.lbl_post == 0) & (df_5p.ann_mean <= 15000))
            ],
        ),
    ]

    def first_alarms_from_series(years_arr: np.ndarray, vals_arr: np.ndarray, threshold: float):
        hits = sorted(years_arr[np.isfinite(vals_arr) & (vals_arr >= threshold)].tolist())
        first_any = float(hits[0]) if len(hits) > 0 else np.nan
        first_sust = np.nan
        for k in range(len(hits) - 1):
            if hits[k + 1] == hits[k] + 1:
                first_sust = float(hits[k])
                break
        lead_sust = float(2024.0 - first_sust) if np.isfinite(first_sust) else 0.0
        return first_any, first_sust, lead_sust

    for p_stratum, df_cal, df_te in prospective_configs:
        cal_neg = df_cal[df_cal.lbl_pre == 0]
        cal_pos = df_cal[df_cal.lbl_pre == 1]
        y_te = df_te["lbl_post"].values.astype(int)

        # 1) All fixed / single models using frozen Pre-2004 90th-percentile threshold
        for m_lbl, col, fam in UNIFIED_MODELS:
            cal_neg_v = cal_neg[col].dropna().values
            th90 = float(np.percentile(cal_neg_v, 90)) if len(cal_neg_v) >= 3 else np.nan
            s_te = df_te[col].values.astype(float)
            auc_te, p_mw_te, _tpr10, n_p, n_n = exact_auc_mw(y_te, s_te)
            pos_te = s_te[(y_te == 1) & np.isfinite(s_te)]
            neg_te = s_te[(y_te == 0) & np.isfinite(s_te)]
            sens = float(np.mean(pos_te >= th90)) if len(pos_te) > 0 and np.isfinite(th90) else np.nan
            spec = float(np.mean(neg_te < th90)) if len(neg_te) > 0 and np.isfinite(th90) else np.nan
            f_any, f_sust, lead_s = first_alarms_from_series(
                df_pert_post["end_year"].values, df_pert_post[col].values.astype(float), th90
            )
            rows.append(
                dict(
                    validation_type="Prospective_TemporalSplit_Pre04_to_Post04",
                    stratum=p_stratum,
                    model=m_lbl,
                    family=fam,
                    n_pos=str(n_p),
                    n_neg=str(n_n),
                    auc=round(auc_te, 4) if np.isfinite(auc_te) else np.nan,
                    ci_lo_or_min=np.nan,
                    ci_hi_or_max=np.nan,
                    p_mw_or_hmp=round(p_mw_te, 5) if np.isfinite(p_mw_te) else np.nan,
                    p_mw_median=np.nan,
                    p_mw_range="",
                    n_offsets_p05=np.nan,
                    offset_aucs="",
                    delta_vs_cases=np.nan,
                    delta_cases_ci="",
                    p_vs_cases=np.nan,
                    delta_vs_cori_rt=np.nan,
                    delta_rt_ci="",
                    p_vs_cori_rt=np.nan,
                    pre2004_th_10fpr=round(th90, 4) if np.isfinite(th90) else np.nan,
                    oot_sensitivity=round(sens, 4) if np.isfinite(sens) else np.nan,
                    oot_specificity=round(spec, 4) if np.isfinite(spec) else np.nan,
                    first_alarm_yr=f_any,
                    first_sustained_2yr_alarm=f_sust,
                    lead_time_sustained_yr=lead_s,
                    notes=f"cal_pre04_pos={len(cal_pos)}_neg={len(cal_neg)}",
                )
            )

        # 2) Pre-2004 trained L2-logistic ensemble (strictly calibrated weights + threshold on Pre-2004 ONLY!)
        for suf, tag in [
            ("orig", "Orig"),
            ("causal1s", "CausalOneSided"),
            ("withinlin", "CausalWithinLin"),
            ("withingauss", "CausalWithinGauss"),
        ]:
            feat_cols = [f"ar1_{suf}", f"red_{suf}", "cori_rt_level", "farrington_z"]
            X_cal = df_cal[feat_cols].values.astype(float)
            y_cal = df_cal["lbl_pre"].values.astype(float)
            w_opt, med, mu, sd = fit_ridge_logistic_balanced(X_cal, y_cal, C_reg=0.5)

            p_cal_neg = predict_ridge_logistic(cal_neg[feat_cols].values.astype(float), w_opt, med, mu, sd)
            th90 = float(np.percentile(p_cal_neg, 90))

            p_te = predict_ridge_logistic(df_te[feat_cols].values.astype(float), w_opt, med, mu, sd)
            auc_te, p_mw_te, _tpr10, n_p, n_n = exact_auc_mw(y_te, p_te)
            sens = float(np.mean(p_te[y_te == 1] >= th90))
            spec = float(np.mean(p_te[y_te == 0] < th90))

            p_pert = predict_ridge_logistic(df_pert_post[feat_cols].values.astype(float), w_opt, med, mu, sd)
            f_any, f_sust, lead_s = first_alarms_from_series(df_pert_post["end_year"].values, p_pert, th90)
            w_str = ",".join(f"{v:.2f}" for v in w_opt[1:])
            rows.append(
                dict(
                    validation_type="Prospective_TemporalSplit_Pre04_to_Post04",
                    stratum=p_stratum,
                    model=f"Pre04_Logistic_EWS_Rt_Farr_{tag}",
                    family=f"Pre04_Trained_Logistic_{tag}",
                    n_pos=str(n_p),
                    n_neg=str(n_n),
                    auc=round(auc_te, 4) if np.isfinite(auc_te) else np.nan,
                    ci_lo_or_min=np.nan,
                    ci_hi_or_max=np.nan,
                    p_mw_or_hmp=round(p_mw_te, 5) if np.isfinite(p_mw_te) else np.nan,
                    p_mw_median=np.nan,
                    p_mw_range="",
                    n_offsets_p05=np.nan,
                    offset_aucs="",
                    delta_vs_cases=np.nan,
                    delta_cases_ci="",
                    p_vs_cases=np.nan,
                    delta_vs_cori_rt=np.nan,
                    delta_rt_ci="",
                    p_vs_cori_rt=np.nan,
                    pre2004_th_10fpr=round(th90, 4),
                    oot_sensitivity=round(sens, 4),
                    oot_specificity=round(spec, 4),
                    first_alarm_yr=f_any,
                    first_sustained_2yr_alarm=f_sust,
                    lead_time_sustained_yr=lead_s,
                    notes=f"cal_pre04_pos={len(cal_pos)}_neg={len(cal_neg)};w_ar1_red_rt_farr=[{w_str}]",
                )
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "ct8_roc_nonoverlap_cluster_prospective.csv", index=False)
    print(f"  Completed Task 3 in {time.time() - t0:.1f}s -> ct8_roc_nonoverlap_cluster_prospective.csv ({len(df_out)} rows)")
    return df_out


# ==============================================================================
# Task 4: Extended Observation-Process Null Simulations
# ==============================================================================

def make_truncated_geometric_kernel(mean_delay: float, max_d: int = 3) -> np.ndarray:
    """Exact discrete truncated geometric weights on d in {0, ..., max_d} matching mean_delay."""
    d = np.arange(max_d + 1, dtype=float)
    def err(r):
        w = r ** d
        return float(np.sum(d * w) / np.sum(w) - mean_delay)
    r_opt = optimize.brentq(err, 1e-6, 100.0, xtol=1e-12)
    w = r_opt ** d
    return w / np.sum(w)


def make_discrete_gamma_kernel(mean_delay: float, shape: float = 2.0, max_d: int = 3) -> np.ndarray:
    """Unimodal discrete Gamma-like delay kernel on d in {0, ..., max_d} matching mean_delay."""
    d = np.arange(max_d + 1, dtype=float)
    def weights_from_scale(beta: float) -> np.ndarray:
        logw = stats.gamma.logpdf(d + 0.5, a=shape, scale=beta)
        logw -= np.max(logw)
        w = np.exp(logw)
        return w / np.sum(w)
    def err(beta: float) -> float:
        w = weights_from_scale(beta)
        return float(np.sum(d * w) - mean_delay)
    b_opt = optimize.brentq(err, 0.05, 50.0, xtol=1e-12)
    return weights_from_scale(b_opt)


def apply_delay_convolution(vals_full: np.ndarray, base_idx: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Convolve true monthly counts C_t with delay kernel g_0..g_3 using actual preceding months."""
    max_d = len(kernel) - 1
    out = np.zeros(len(base_idx), dtype=float)
    for k, idx_t in enumerate(base_idx):
        s = 0.0
        for d in range(max_d + 1):
            src = max(0, idx_t - d)
            s += kernel[d] * vals_full[src]
        out[k] = s
    return out


def draw_negbin_by_mean_k(mu: np.ndarray, k: float, rng: np.random.Generator) -> np.ndarray:
    """Exact Negative Binomial draw with E[Y] = mu and Var[Y] = mu + mu^2 / k."""
    out = np.zeros(len(mu), dtype=int)
    pos = mu > 0
    if np.any(pos):
        p = k / (k + mu[pos])
        out[pos] = rng.negative_binomial(k, p)
    return out


def run_task4_observation_nulls(raw_store: dict, rng: np.random.Generator, n_sim: int = 1000) -> pd.DataFrame:
    """Task 4: 1,000-replicate extended observation-process nulls across Pertussis, Diphtheria, ECM, Polio."""
    print("\n[Task 4] Running Extended Observation-Process Null Simulations (1,000 replicates each)...")
    t0 = time.time()

    g_geom_05 = make_truncated_geometric_kernel(0.50, max_d=3)
    g_geom_12 = make_truncated_geometric_kernel(1.20, max_d=3)
    g_gamma_12 = make_discrete_gamma_kernel(1.20, shape=2.0, max_d=3)

    print("  Delay kernels (d=0..3):")
    print(f"    Geom  0.50 mo: {np.round(g_geom_05, 4)} (mean={np.dot(np.arange(4), g_geom_05):.4f})")
    print(f"    Geom  1.20 mo: {np.round(g_geom_12, 4)} (mean={np.dot(np.arange(4), g_geom_12):.4f})")
    print(f"    Gamma 1.20 mo: {np.round(g_gamma_12, 4)} (mean={np.dot(np.arange(4), g_gamma_12):.4f})")

    transitions = [
        ("Pertussis_wP94_03_to_aP08_14", "Pertussis", 1994, 2003, 2008, 2014, ["original_twosided_gauss", "causal_within_linear"]),
        ("Pertussis_LenMatch_wP97_03_to_aP08_14", "Pertussis", 1997, 2003, 2008, 2014, ["original_twosided_gauss"]),
        ("Diphtheria_70s_to_90s", "Diphtheria", 1970, 1979, 1990, 1999, ["original_twosided_gauss"]),
        ("ECM_80s_to_10s", "ECM", 1980, 1989, 2010, 2019, ["original_twosided_gauss"]),
        ("Polio_80s_to_94_99", "Polio", 1980, 1989, 1994, 1999, ["original_twosided_gauss"]),
    ]

    obs_specs = [
        ("Binomial_Thinning", "p=p_thin"),
        ("NegBin_k20", "k=20"),
        ("NegBin_k10", "k=10"),
        ("NegBin_k5", "k=5"),
        ("Delay_Geom_0.5mo", f"g={np.round(g_geom_05,3).tolist()}"),
        ("Delay_Geom_1.2mo", f"g={np.round(g_geom_12,3).tolist()}"),
        ("Delay_Gamma_1.2mo", f"g={np.round(g_gamma_12,3).tolist()}"),
        ("Ascertainment_Ramp_Plus50pct", "linear_+50pct_mean_matched"),
        ("Ascertainment_Ramp_Plus100pct", "linear_+100pct_mean_matched"),
        ("Combined_NegBin10_Delay0.5_Ramp100", "k=10+delay0.5+ramp100pct"),
    ]

    rows = []

    for tr_lbl, d, b0, b1, t0_yr, t1_yr, det_list in transitions:
        vals, yrs, mos = raw_store[d]
        mb_idx = np.where((yrs >= b0) & (yrs <= b1))[0]
        mt_idx = np.where((yrs >= t0_yr) & (yrs <= t1_yr))[0]
        vb, yr_b, mo_b = vals[mb_idx], yrs[mb_idx], mos[mb_idx]
        vt, yr_t, mo_t = vals[mt_idx], yrs[mt_idx], mos[mt_idx]
        p_thin = float(np.clip(float(vt.mean()) / max(float(vb.mean()), 1.0), 0.0, 1.0))

        vb_int = np.round(vb).astype(int)
        vb_del05 = np.round(apply_delay_convolution(vals, mb_idx, g_geom_05)).astype(int)
        vb_del12 = np.round(apply_delay_convolution(vals, mb_idx, g_geom_12)).astype(int)
        vb_delg12 = np.round(apply_delay_convolution(vals, mb_idx, g_gamma_12)).astype(int)
        vb_del05_f = apply_delay_convolution(vals, mb_idx, g_geom_05)

        n_b = len(vb)
        frac = np.linspace(0.0, 1.0, n_b)
        p_ramp50 = np.clip((p_thin / 1.25) * (1.0 + 0.50 * frac), 0.0, 1.0)
        p_ramp100 = np.clip((p_thin / 1.50) * (1.0 + 1.00 * frac), 0.0, 1.0)

        for det in det_list:
            def detrend_fn(y_arr, mo_arr, yr_arr):
                if det == "original_twosided_gauss":
                    return detrend_original_twosided(np.log1p(y_arr), mo_arr, yr_arr, sigma_mo=18.0)
                return detrend_within_window_linear(np.log1p(y_arr), mo_arr, yr_arr)

            rb = detrend_fn(vb, mo_b, yr_b)
            rt = detrend_fn(vt, mo_t, yr_t)
            base_ar1 = fast_spearman_ar1(rb)
            targ_ar1 = fast_spearman_ar1(rt)
            base_red = spectral_reddening(rb)
            targ_red = spectral_reddening(rt)

            for obs_name, obs_param in obs_specs:
                sim_ar1 = np.empty(n_sim, dtype=float)
                sim_red = np.empty(n_sim, dtype=float)
                for s in range(n_sim):
                    if obs_name == "Binomial_Thinning":
                        y_sim = rng.binomial(vb_int, p_thin)
                    elif obs_name == "NegBin_k20":
                        y_sim = draw_negbin_by_mean_k(p_thin * vb, 20.0, rng)
                    elif obs_name == "NegBin_k10":
                        y_sim = draw_negbin_by_mean_k(p_thin * vb, 10.0, rng)
                    elif obs_name == "NegBin_k5":
                        y_sim = draw_negbin_by_mean_k(p_thin * vb, 5.0, rng)
                    elif obs_name == "Delay_Geom_0.5mo":
                        y_sim = rng.binomial(vb_del05, p_thin)
                    elif obs_name == "Delay_Geom_1.2mo":
                        y_sim = rng.binomial(vb_del12, p_thin)
                    elif obs_name == "Delay_Gamma_1.2mo":
                        y_sim = rng.binomial(vb_delg12, p_thin)
                    elif obs_name == "Ascertainment_Ramp_Plus50pct":
                        y_sim = rng.binomial(vb_int, p_ramp50)
                    elif obs_name == "Ascertainment_Ramp_Plus100pct":
                        y_sim = rng.binomial(vb_int, p_ramp100)
                    elif obs_name == "Combined_NegBin10_Delay0.5_Ramp100":
                        y_sim = draw_negbin_by_mean_k(p_ramp100 * vb_del05_f, 10.0, rng)
                    else:
                        raise ValueError(obs_name)

                    r_s = detrend_fn(y_sim.astype(float), mo_b, yr_b)
                    sim_ar1[s] = fast_spearman_ar1(r_s) if np.std(r_s) > 1e-9 else 0.0
                    sim_red[s] = spectral_reddening(r_s) if np.std(r_s) > 1e-9 else 0.0

                ok_a = np.isfinite(sim_ar1)
                ok_r = np.isfinite(sim_red)
                p_ar1_above = float((np.sum(sim_ar1[ok_a] >= targ_ar1) + 1.0) / (ok_a.sum() + 1.0))
                p_ar1_below = float((np.sum(sim_ar1[ok_a] <= targ_ar1) + 1.0) / (ok_a.sum() + 1.0))
                p_red_above = float((np.sum(sim_red[ok_r] >= targ_red) + 1.0) / (ok_r.sum() + 1.0))
                p_red_below = float((np.sum(sim_red[ok_r] <= targ_red) + 1.0) / (ok_r.sum() + 1.0))

                rows.append(
                    dict(
                        transition=tr_lbl,
                        disease=d,
                        base_era=f"{b0}-{b1}",
                        target_era=f"{t0_yr}-{t1_yr}",
                        detrender=det,
                        obs_model=obs_name,
                        obs_params=obs_param,
                        p_thin=round(p_thin, 4),
                        n_sim=n_sim,
                        base_ar1=round(base_ar1, 4),
                        obs_target_ar1=round(targ_ar1, 4),
                        null_ar1_med=round(float(np.nanmedian(sim_ar1)), 4),
                        null_ar1_ci_lo=round(float(np.nanpercentile(sim_ar1, 2.5)), 4),
                        null_ar1_ci_hi=round(float(np.nanpercentile(sim_ar1, 97.5)), 4),
                        p_ar1_above_null=round(p_ar1_above, 4),
                        p_ar1_below_null=round(p_ar1_below, 4),
                        base_red=round(base_red, 4),
                        obs_target_red=round(targ_red, 4),
                        null_red_med=round(float(np.nanmedian(sim_red)), 4),
                        null_red_ci_lo=round(float(np.nanpercentile(sim_red, 2.5)), 4),
                        null_red_ci_hi=round(float(np.nanpercentile(sim_red, 97.5)), 4),
                        p_red_above_null=round(p_red_above, 4),
                        p_red_below_null=round(p_red_below, 4),
                    )
                )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "ct8_observation_process_nulls.csv", index=False)
    print(f"  Completed Task 4 in {time.time() - t0:.1f}s -> ct8_observation_process_nulls.csv ({len(df_out)} rows)")
    return df_out


# ==============================================================================
# Main Driver
# ==============================================================================

def run_module8():
    t_start = time.time()
    print("=== Module 8: Temporal EWS Rigor Verification Suite ===")

    conn = sqlite3.connect(DB_PATH)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='national'
          AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, year, month
        """,
        conn,
    )
    conn.close()

    raw_store = {}
    for d in SIX_PATHOGENS:
        sub = df_nat[(df_nat.disease == d) & df_nat.cases_strict.notna()].sort_values(["year", "month"]).reset_index(drop=True)
        raw_store[d] = (
            sub["cases_strict"].values.astype(float),
            sub["year"].values.astype(int),
            sub["month"].values.astype(int),
        )

    df_ct2_ep = pd.read_csv(OUT_DIR / "ct2_episode_kendall_surrogate.csv")
    df_ct6 = pd.read_csv(OUT_DIR / "ct6_multimodel_surveillance_series.csv")

    # Automated zero-look-ahead mathematical proof
    print("\n[Verification] Running zero-look-ahead future-perturbation test (cutoff=2012)...")
    leak_report = verify_zero_lookahead(raw_store)
    for det, (da, dr) in leak_report.items():
        status = "PASS (ZERO LEAK)" if (da < 1e-14 and dr < 1e-14) else "HAS LOOK-AHEAD LEAK"
        print(f"  {det:26s}: max|dAR1|={da:.6f}, max|dRed|={dr:.6f} -> {status}")

    # Deterministic independent RNG streams per task
    rng1 = np.random.default_rng(20260801)
    rng2 = np.random.default_rng(20260802)
    rng3 = np.random.default_rng(20260803)
    rng4 = np.random.default_rng(20260804)

    # Task 1
    df_t1 = run_task1_iaaft(raw_store, df_ct2_ep, rng1, n_surr=500)

    # Build 5-year rolling series for all 4 detrenders
    series_5yr = build_detrender_series_dict(raw_store, df_ct6, window_years=5, min_months=48)

    # Task 2
    df_t2 = run_task2_causal_ews(series_5yr, leak_report, rng2)

    # Task 3
    df_t3 = run_task3_validation(raw_store, df_ct6, series_5yr, rng3, n_boot=2000)

    # Task 4
    df_t4 = run_task4_observation_nulls(raw_store, rng4, n_sim=1000)

    # Concise console summary
    print("\n" + "=" * 78)
    print("SUMMARY 1: IAAFT vs FT vs AR(1) Surrogates (n_surr=500)")
    print("=" * 78)
    print(
        df_t1[
            [
                "episode", "metric", "obs_tau", "p_ft_two_sided", "p_iaaft_two_sided",
                "p_ar1_two_sided", "iaaft_mean_iters", "iaaft_marginal_ks_mean", "ft_marginal_ks_mean", "iaaft_spec_l2_err_mean",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("SUMMARY 2: Truly Zero-Look-Ahead Detrending — Matched Volume & Pre-Surge ROC AUC")
    print("=" * 78)
    t2_roc = df_t2[(df_t2.analysis_type == "ROC_AUC") & (df_t2.stratum_or_episode.isin(["Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"]))]
    print(
        t2_roc[
            ["stratum_or_episode", "detrender", "metric", "estimate", "ci_lo", "ci_hi", "tpr_at_10fpr", "delta_vs_orig"]
        ].to_string(index=False)
    )

    print("\n" + "=" * 78)
    print("SUMMARY 3a/3b: Non-Overlapping & Block/Cluster Bootstrap (Matched_Volume_1k_10k)")
    print("=" * 78)
    key_m = [
        "Naive_Annual_Cases", "Cori_Renewal_Rt", "Farrington_Exceedance_Z", "TSIR_Susceptible_Drift",
        "Spearman_AR1_Orig", "Hybrid_EWS_Rt_Farr_Orig",
        "Spearman_AR1_CausalOneSided", "Hybrid_EWS_Rt_Farr_CausalOneSided",
        "Spearman_AR1_CausalWithinLin", "Hybrid_EWS_Rt_Farr_CausalWithinLin",
        "Spearman_AR1_CausalWithinGauss", "Hybrid_EWS_Rt_Farr_CausalWithinGauss",
    ]
    t3_m = df_t3[(df_t3.stratum == "Matched_Volume_1k_10k") & (df_t3.model.isin(key_m))]
    for vt in ["NonOverlap_5yr_All5Offsets", "NonOverlap_3yr_W36m_All3Offsets", "Circular_Block_Boot_L3", "Circular_Block_Boot_L5", "Episode_Cluster_Boot", "Pathogen_Cluster_Boot"]:
        print(f"\n--- {vt} ---")
        sub = t3_m[t3_m.validation_type == vt]
        if vt.startswith("NonOverlap"):
            print(sub[["model", "n_pos", "n_neg", "auc", "ci_lo_or_min", "ci_hi_or_max", "p_mw_or_hmp", "p_mw_median", "n_offsets_p05"]].to_string(index=False))
        else:
            print(sub[["model", "auc", "ci_lo_or_min", "ci_hi_or_max", "delta_vs_cases", "p_vs_cases", "delta_vs_cori_rt", "p_vs_cori_rt"]].to_string(index=False))

    print("\n" + "=" * 78)
    print("SUMMARY 3c: Strict Temporal-Split Prospective Validation (Pre-2004 -> Post-2004)")
    print("=" * 78)
    t3_p = df_t3[df_t3.validation_type == "Prospective_TemporalSplit_Pre04_to_Post04"]
    for st in ["Post2004_Matched_1k_10k", "Post2004_PreSurge_2004_2014_vs_MatchedECM", "Post2004_AllLow_<=15k"]:
        print(f"\n--- {st} ---")
        sub = t3_p[t3_p.stratum == st]
        print(sub[["model", "auc", "p_mw_or_hmp", "pre2004_th_10fpr", "oot_sensitivity", "oot_specificity", "first_alarm_yr", "first_sustained_2yr_alarm", "lead_time_sustained_yr"]].to_string(index=False))

    print("\n" + "=" * 78)
    print("SUMMARY 4: Extended Observation-Process Nulls (Pertussis wP94-03 -> aP08-14)")
    print("=" * 78)
    t4_p = df_t4[df_t4.transition == "Pertussis_wP94_03_to_aP08_14"]
    print(
        t4_p[
            ["detrender", "obs_model", "obs_target_ar1", "null_ar1_med", "null_ar1_ci_lo", "null_ar1_ci_hi", "p_ar1_above_null", "obs_target_red", "null_red_med", "p_red_above_null"]
        ].to_string(index=False)
    )

    print(f"\n=== Module 8 Complete in {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    run_module8()
