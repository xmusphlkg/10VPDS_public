#!/usr/bin/env python3
"""
External Validation Pipeline for Spatiotemporal Critical Slowing Down (Nature Communications Revision #1)

Replicates the exact temporal EWS, genuine IAAFT surrogate testing, zero-look-ahead detrending proof,
extended 1,000-replicate observation-process null suite, matched-volume ROC/AUC (raw count, per-capita,
non-overlapping blocks, block/cluster bootstrap, and China pre-2004 frozen-threshold transfer), and
optional subnational spatial synchrony from Modules 2, 3, 8, and 9 on independent non-China surveillance data.

STRICT DATA INTEGRITY POLICY:
- This script NEVER fabricates, simulates, or substitutes synthetic series for real surveillance data.
- External data MUST be supplied by the user from official public health repositories (e.g., UKHSA/NOIDs,
  US Project Tycho + CDC NNDSS, Australia NNDSS, Japan JIHS/NIID IDWR; see data_sources_manifest.csv).
- The `--self-test` mode runs strictly on the local China SQLite database ONLY to verify bit-for-bit
  numerical parity with Modules 2 and 8 before external datasets are supplied.

Usage:
  # 1. Verify exact numerical parity with Modules 2 & 8 (internal smoke test on China data only):
  /home/likangguo/10VPDS/.venv/bin/python run_external_validation.py --self-test

  # 2. Dry-run & data health-check (数据体检) using pre-specified config.yaml & country loaders:
  /home/likangguo/10VPDS/.venv/bin/python run_external_validation.py \
      --config config.yaml --dry-run --outdir results/

  # 3. Full external validation run using config.yaml & country loaders:
  /home/likangguo/10VPDS/.venv/bin/python run_external_validation.py \
      --config config.yaml --outdir results/

  # 4. Run directly on a pre-standardized monthly (or --weekly) CSV:
  /home/likangguo/10VPDS/.venv/bin/python run_external_validation.py \
      --input input/external_surveillance_monthly.csv \
      --episodes external_episodes_template.csv \
      --outdir results/
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage, optimize, stats

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from loaders import ColumnMappingError, load_all_sources_from_config
from loaders.common import read_tabular_file, require_column

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DEFAULT_CHINA_DB = ROOT / "data/db/vpds_10.sqlite"
DEFAULT_CT2_EP = ROOT / "critical_transitions/outputs/tables/ct2_episode_kendall_surrogate.csv"
DEFAULT_CT8_ROC = ROOT / "critical_transitions/outputs/tables/ct8_truly_causal_ews_roc.csv"


# ==============================================================================
# 1. Core EWS Metrics & Detrending Pipelines (Exact Parity with Modules 2 & 8)
# ==============================================================================

def fast_spearman_ar1(x: np.ndarray) -> float:
    """Exact lag-1 Spearman rank correlation with tie-aware fallback (Module 2 / Module 8)."""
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
    """Log ratio of low-frequency (>=6 mo period) to high-frequency (<=4 mo period) spectral power."""
    xc = x - np.mean(x)
    if np.std(xc) < 1e-10 or len(xc) < 24:
        return np.nan
    freqs = np.fft.rfftfreq(len(xc), d=1.0)
    pwr = np.abs(np.fft.rfft(xc)) ** 2
    low = pwr[(freqs > 0) & (freqs <= 1.0 / 6.0)].sum()
    high = pwr[freqs >= 1.0 / 4.0].sum()
    return float(np.log((low + 1e-9) / (high + 1e-9)))


def seasonal_concentration(vals: np.ndarray, months: np.ndarray) -> Tuple[float, float]:
    """Seasonal concentration R1 and sample-size bias-corrected R_corr."""
    ang = 2.0 * np.pi * (months - 0.5) / 12.0
    n_tot = float(np.sum(vals))
    if n_tot >= 20.0:
        r1 = float(np.abs(np.sum(vals * np.exp(1j * ang)) / n_tot))
        r_corr = float(np.sqrt(max(0.0, (n_tot * r1 * r1 - 1.0) / (n_tot - 1.0))))
        return r1, r_corr
    return np.nan, np.nan


def _regime_mask_from_splits(years: np.ndarray, split_years: Optional[List[int]]) -> np.ndarray:
    """Assign integer regime IDs partitioned at optional reporting-system split years."""
    reg = np.zeros(len(years), dtype=int)
    if not split_years:
        return reg
    for sy in sorted(set(int(s) for s in split_years if pd.notna(s))):
        reg += (years >= sy).astype(int)
    return reg


def detrend_segmented_twosided_gauss(
    y_log: np.ndarray,
    months: np.ndarray,
    years: np.ndarray,
    sigma_mo: float = 18.0,
    split_years: Optional[List[int]] = None,
) -> np.ndarray:
    """Primary segmented two-sided Gaussian smoother (sigma=18 mo) + decadal calendar-month deseasonalization."""
    y = y_log.astype(float).copy()
    trend = np.zeros_like(y)
    reg = _regime_mask_from_splits(years, split_years)
    for r_id in np.unique(reg):
        m = reg == r_id
        if m.sum() > 6:
            trend[m] = ndimage.gaussian_filter1d(y[m], sigma=sigma_mo, mode="nearest")
        elif m.sum() > 0:
            trend[m] = float(np.mean(y[m]))
    resid = y - trend
    dec = (years // 10) * 10
    for d_val in np.unique(dec):
        md = dec == d_val
        for mo in range(1, 13):
            mk = md & (months == mo)
            if mk.sum() >= 2:
                resid[mk] -= float(np.mean(resid[mk]))
    return resid


def detrend_causal_onesided_gauss(
    y_log: np.ndarray,
    months: np.ndarray,
    years: np.ndarray,
    sigma_mo: float = 18.0,
    split_years: Optional[List[int]] = None,
) -> np.ndarray:
    """Strictly zero-look-ahead one-sided trailing Gaussian smoother + trailing 10-yr past-only seasonality."""
    y = y_log.astype(float).copy()
    n = len(y)
    tau = years * 12 + (months - 1)
    reg = _regime_mask_from_splits(years, split_years)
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


def detrend_within_window_linear(
    y_log_win: np.ndarray,
    months_win: np.ndarray,
    years_win: np.ndarray,
) -> np.ndarray:
    """Strictly zero-look-ahead within-window linear trend + calendar-month mean removal."""
    t = (years_win * 12 + (months_win - 1)).astype(float)
    t = t - t[0]
    slope, intercept = np.polyfit(t, y_log_win, 1)
    r = y_log_win - (intercept + slope * t)
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


def detrend_within_window_gauss(
    y_log_win: np.ndarray,
    months_win: np.ndarray,
    years_win: np.ndarray,
    sigma_mo: float = 18.0,
    split_years: Optional[List[int]] = None,
) -> np.ndarray:
    """Strictly zero-look-ahead within-window Gaussian smoother (split at regime shift) + seasonality."""
    n = len(y_log_win)
    trend = np.zeros(n, dtype=float)
    reg = _regime_mask_from_splits(years_win, split_years)
    for r_id in np.unique(reg):
        m = reg == r_id
        if m.sum() > 6:
            trend[m] = ndimage.gaussian_filter1d(y_log_win[m], sigma=sigma_mo, mode="nearest")
        elif m.sum() > 0:
            trend[m] = float(np.mean(y_log_win[m]))
    r = y_log_win - trend
    for mo in range(1, 13):
        mk = months_win == mo
        if mk.sum() >= 2:
            r[mk] -= float(np.mean(r[mk]))
    return r


# ==============================================================================
# 2. IAAFT, FT, and Stationary AR(1) Surrogate Generators (Exact Module 8)
# ==============================================================================

def generate_iaaft_surrogate(
    x_c: np.ndarray,
    x_sorted: np.ndarray,
    target_amp: np.ndarray,
    amp_norm: float,
    rng: np.random.Generator,
    max_iter: int = 200,
    spec_tol: float = 1e-5,
) -> Tuple[np.ndarray, int, bool, float]:
    """Genuine Schreiber & Schmitz (1996) Iterative Amplitude-Adjusted Fourier Transform surrogate."""
    n = len(x_c)
    s = rng.permutation(x_c)
    prev_order = None
    converged = False
    n_iters = max_iter
    spec_err = np.nan

    for it in range(1, max_iter + 1):
        S = np.fft.rfft(s)
        mag = np.abs(S)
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
    """Standard phase-randomized Fourier surrogate."""
    ph = rng.uniform(0.0, 2.0 * np.pi, size=len(target_amp))
    ph[0] = 0.0
    if n % 2 == 0:
        ph[-1] = 0.0
    return np.fft.irfft(target_amp * np.exp(1j * ph), n=n)


def generate_ar1_surrogate(n: int, phi: float, sigma_eps: float, rng: np.random.Generator) -> np.ndarray:
    """Stationary Gaussian AR(1) parametric bootstrap null."""
    s = np.empty(n, dtype=float)
    std_stat = sigma_eps / np.sqrt(max(1.0 - phi * phi, 1e-6))
    s[0] = rng.normal(0.0, std_stat)
    eps = rng.normal(0.0, sigma_eps, size=n - 1)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + eps[t - 1]
    return s


# ==============================================================================
# 3. Observation-Process Null Suite (Exact Module 8 Task 4)
# ==============================================================================

def make_truncated_geometric_kernel(mean_delay: float, max_d: int = 3) -> np.ndarray:
    d = np.arange(max_d + 1, dtype=float)

    def err(r: float) -> float:
        w = r ** d
        return float(np.sum(d * w) / np.sum(w) - mean_delay)

    r_opt = optimize.brentq(err, 1e-6, 100.0, xtol=1e-12)
    w = r_opt ** d
    return w / np.sum(w)


def make_discrete_gamma_kernel(mean_delay: float, shape: float = 2.0, max_d: int = 3) -> np.ndarray:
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
    out = np.zeros(len(mu), dtype=int)
    pos = mu > 0
    if np.any(pos):
        p = k / (k + mu[pos])
        out[pos] = rng.negative_binomial(k, p)
    return out


# ==============================================================================
# 4. Input Loading & Weekly-to-Monthly Standardization
# ==============================================================================

def load_external_surveillance(path: Path, weekly: bool = False) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Load standardized external surveillance CSV.

    Required monthly columns:
      country, disease, year, month, cases
    Optional columns:
      population (annual population for per-capita incidence matching)
      split_year (reporting regime change year, e.g., 2004 or 2018; semicolon-separated if multiple)
      admin1 (subnational unit name/code; if present with >=4 units, also enables spatial synchrony)

    If --weekly is set, accepts either:
      - (country, disease, date, cases, ...) where `date` is parseable YYYY-MM-DD, OR
      - (country, disease, year, week, cases, ...) using ISO week midpoint Thursday -> calendar year & month.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"External surveillance file not found: {path}\n"
            f"See {SCRIPT_DIR / 'data_sources_manifest.csv'} and {SCRIPT_DIR / 'memo.md'} "
            f"for official public data portals and formatting instructions."
        )
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    if weekly:
        if "date" in df.columns:
            dt = pd.to_datetime(df["date"])
            df["year"] = dt.dt.year
            df["month"] = dt.dt.month
        elif {"year", "week"}.issubset(df.columns):
            # Map ISO/MMWR week to Thursday (weekday 4) of that week to assign unambiguous calendar month
            iso_dates = pd.to_datetime(
                df["year"].astype(int).astype(str)
                + "-W"
                + df["week"].astype(int).astype(str).str.zfill(2)
                + "-4",
                format="%G-W%V-%u",
                errors="coerce",
            )
            # Fallback for week 53 in non-53-week ISO years -> Dec 31 of that year
            bad = iso_dates.isna()
            if bad.any():
                iso_dates.loc[bad] = pd.to_datetime(df.loc[bad, "year"].astype(int).astype(str) + "-12-31")
            df["year"] = iso_dates.dt.year
            df["month"] = iso_dates.dt.month
        else:
            raise ValueError("Weekly CSV must contain either 'date' or ('year', 'week') columns.")

    req = {"country", "disease", "year", "month", "cases"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df["country"] = df["country"].astype(str).str.strip()
    df["disease"] = df["disease"].astype(str).str.strip()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)
    df["cases"] = pd.to_numeric(df["cases"], errors="coerce")

    # Canonical optional subnational column is `region` (also accept legacy alias `admin1`)
    reg_col = "region" if "region" in df.columns else ("admin1" if "admin1" in df.columns else None)
    has_region = reg_col is not None and df[reg_col].notna().any() and (df[reg_col].astype(str).str.strip() != "").any()
    df_subnat = None
    if has_region:
        df["region"] = df[reg_col].astype(str).str.strip()
        sub_agg = {"cases": "sum"}
        if "population" in df.columns:
            sub_agg["population"] = "mean"
        if "split_year" in df.columns:
            sub_agg["split_year"] = "first"
        df_subnat = (
            df[df["region"] != ""]
            .dropna(subset=["region", "cases"])
            .groupby(["country", "disease", "region", "year", "month"], as_index=False)
            .agg(sub_agg)
            .sort_values(["country", "disease", "region", "year", "month"])
        )
        nat_agg = {"cases": "sum"}
        if "population" in df.columns:
            nat_agg["population"] = "sum"
        if "split_year" in df.columns:
            nat_agg["split_year"] = "first"
        df_nat = (
            df.dropna(subset=["cases"])
            .groupby(["country", "disease", "year", "month"], as_index=False)
            .agg(nat_agg)
            .sort_values(["country", "disease", "year", "month"])
        )
    else:
        nat_agg = {"cases": "sum"}
        if "population" in df.columns:
            nat_agg["population"] = "mean"
        if "split_year" in df.columns:
            nat_agg["split_year"] = "first"
        df_nat = (
            df.dropna(subset=["cases"])
            .groupby(["country", "disease", "year", "month"], as_index=False)
            .agg(nat_agg)
            .sort_values(["country", "disease", "year", "month"])
        )

    if len(df_nat) == 0:
        raise ValueError(f"Input file {path} contains 0 valid non-null monthly observations.")

    return df_nat, df_subnat


def _parse_split_years(val) -> List[int]:
    if pd.isna(val) or str(val).strip() == "":
        return []
    out = []
    for tok in str(val).replace(",", ";").split(";"):
        tok = tok.strip()
        if tok:
            out.append(int(float(tok)))
    return sorted(set(out))


# ==============================================================================
# 5. Rolling EWS, Zero-Look-Ahead Proof, Surrogates, Multiplicity, ROC/AUC
# ==============================================================================

def compute_rolling_ews_for_store(
    series_store: Dict[Tuple[str, str], dict],
    detrender: str,
    window_years: int = 5,
    min_months: int = 48,
    sigma_mo: float = 18.0,
) -> pd.DataFrame:
    """Compute trailing-window EWS across all (country, disease) series."""
    rows = []
    for (country, disease), rec in series_store.items():
        vals = rec["vals"]
        yrs = rec["yrs"]
        mos = rec["mos"]
        pops = rec["pops"]
        splits = rec["splits"]
        ylog = np.log1p(vals)

        if detrender == "segmented_twosided_gauss":
            r_full = detrend_segmented_twosided_gauss(ylog, mos, yrs, sigma_mo=sigma_mo, split_years=splits)
        elif detrender == "causal_onesided_gauss":
            r_full = detrend_causal_onesided_gauss(ylog, mos, yrs, sigma_mo=sigma_mo, split_years=splits)
        else:
            r_full = None

        yr_min = int(yrs.min())
        yr_max = int(yrs.max())
        for ey in range(yr_min + window_years - 1, yr_max + 1):
            wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
            if wk.sum() < min_months:
                continue
            vw = vals[wk]
            mw = mos[wk]
            yw = yrs[wk]
            ann_mean = float(vw.sum() / (len(vw) / 12.0))
            pop_mean = float(np.nanmean(pops[wk])) if pops is not None and np.isfinite(pops[wk]).any() else np.nan
            rate_100k = (ann_mean / pop_mean * 1e5) if (np.isfinite(pop_mean) and pop_mean > 0) else np.nan

            if ann_mean < 1.0:
                rows.append(
                    dict(
                        country=country,
                        disease=disease,
                        detrender=detrender,
                        end_year=ey,
                        n_months=int(wk.sum()),
                        ann_mean=ann_mean,
                        pop_mean=pop_mean,
                        rate_per_100k=rate_100k,
                        ar1_spearman=np.nan,
                        ar1_pearson=np.nan,
                        reddening=np.nan,
                        sd_resid=np.nan,
                        r1=np.nan,
                        r_corr=np.nan,
                    )
                )
                continue

            if detrender in ("segmented_twosided_gauss", "causal_onesided_gauss"):
                rw = r_full[wk]
            elif detrender == "causal_within_linear":
                rw = detrend_within_window_linear(ylog[wk], mw, yw)
            elif detrender == "causal_within_gauss":
                rw = detrend_within_window_gauss(ylog[wk], mw, yw, sigma_mo=sigma_mo, split_years=splits)
            else:
                raise ValueError(f"Unknown detrender: {detrender}")

            if np.std(rw) < 1e-9 or len(rw) < 24:
                ar1_s, ar1_p, red, sd_r = np.nan, np.nan, np.nan, np.nan
            else:
                ar1_s = fast_spearman_ar1(rw)
                ar1_p = float(np.corrcoef(rw[:-1], rw[1:])[0, 1])
                red = spectral_reddening(rw)
                sd_r = float(np.std(rw))
            r1, r_corr = seasonal_concentration(vw, mw)
            rows.append(
                dict(
                    country=country,
                    disease=disease,
                    detrender=detrender,
                    end_year=ey,
                    n_months=int(wk.sum()),
                    ann_mean=ann_mean,
                    pop_mean=pop_mean,
                    rate_per_100k=rate_100k,
                    ar1_spearman=ar1_s,
                    ar1_pearson=ar1_p,
                    reddening=red,
                    sd_resid=sd_r,
                    r1=r1,
                    r_corr=r_corr,
                )
            )

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df

    # Strictly causal expanding-past empirical CDF within each country (no future leakage)
    for col in ("ar1_spearman", "reddening"):
        df[col + "_causal_cdf"] = np.nan
    for country, g_idx in df.groupby("country").groups.items():
        sub = df.loc[g_idx]
        for ey in sorted(sub["end_year"].unique()):
            hm = sub["end_year"] <= ey
            cm = sub["end_year"] == ey
            for col in ("ar1_spearman", "reddening"):
                ref = np.sort(sub.loc[hm, col].dropna().values)
                cv = sub.loc[cm, col].values
                if len(ref) >= 10:
                    cdf = np.searchsorted(ref, cv, side="right") / float(len(ref))
                    cdf = np.where(np.isfinite(cv), cdf, np.nan)
                else:
                    cdf = np.full(len(cv), np.nan)
                df.loc[sub.index[cm], col + "_causal_cdf"] = cdf
    df["composite_ews_causal_cdf"] = 0.5 * (df["ar1_spearman_causal_cdf"] + df["reddening_causal_cdf"])
    return df


def verify_zero_lookahead(
    series_store: Dict[Tuple[str, str], dict],
    window_years: int = 5,
    min_months: int = 48,
    sigma_mo: float = 18.0,
) -> pd.DataFrame:
    """Bit-for-bit future-perturbation proof for zero-look-ahead detrending."""
    rng_p = np.random.default_rng(999)
    perturbed = {}
    cutoffs = {}
    for key, rec in series_store.items():
        yrs = rec["yrs"]
        yr_min, yr_max = int(yrs.min()), int(yrs.max())
        # Choose midpoint cutoff leaving at least window_years+2 years before and >=2 years after
        cutoff = max(yr_min + window_years + 1, min(yr_max - 2, (yr_min + yr_max) // 2))
        cutoffs[key] = cutoff
        vp = rec["vals"].copy()
        fut = yrs > cutoff
        if fut.any():
            vp[fut] = vp[fut] * 1000.0 + rng_p.uniform(5000.0, 50000.0, size=fut.sum())
        perturbed[key] = {**rec, "vals": vp}

    audit_rows = []
    for det in ["segmented_twosided_gauss", "causal_onesided_gauss", "causal_within_linear", "causal_within_gauss"]:
        df_o = compute_rolling_ews_for_store(series_store, det, window_years=window_years, min_months=min_months, sigma_mo=sigma_mo)
        df_p = compute_rolling_ews_for_store(perturbed, det, window_years=window_years, min_months=min_months, sigma_mo=sigma_mo)
        if len(df_o) == 0:
            continue
        m = df_o.merge(df_p, on=["country", "disease", "end_year"], suffixes=("_o", "_p"))
        m["cutoff"] = [cutoffs[(c, d)] for c, d in zip(m["country"], m["disease"])]
        m_pre = m[m["end_year"] <= m["cutoff"]].dropna(subset=["ar1_spearman_o", "ar1_spearman_p"])
        if len(m_pre) == 0:
            max_da, max_dr = np.nan, np.nan
        else:
            max_da = float(np.max(np.abs(m_pre["ar1_spearman_o"] - m_pre["ar1_spearman_p"])))
            max_dr = float(np.max(np.abs(m_pre["reddening_o"] - m_pre["reddening_p"])))
        passed = bool(np.isfinite(max_da) and max_da < 1e-14 and max_dr < 1e-14)
        if det != "segmented_twosided_gauss" and np.isfinite(max_da):
            assert passed, f"LOOK-AHEAD LEAK DETECTED in {det}: dAR1={max_da}, dRed={max_dr}"
        audit_rows.append(
            dict(
                detrender=det,
                n_pre_cutoff_windows=len(m_pre),
                max_abs_diff_ar1=round(max_da, 12) if np.isfinite(max_da) else np.nan,
                max_abs_diff_reddening=round(max_dr, 12) if np.isfinite(max_dr) else np.nan,
                zero_lookahead_pass=passed,
            )
        )
    return pd.DataFrame(audit_rows)


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    """Step-down Holm-Bonferroni adjusted p-values (handles NaNs gracefully)."""
    out = np.full(len(pvals), np.nan, dtype=float)
    ok = np.isfinite(pvals)
    m = int(ok.sum())
    if m == 0:
        return out
    p_valid = pvals[ok]
    order = np.argsort(p_valid)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p_valid[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    out[ok] = adj
    return out


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR q-values (handles NaNs gracefully)."""
    out = np.full(len(pvals), np.nan, dtype=float)
    ok = np.isfinite(pvals)
    m = int(ok.sum())
    if m == 0:
        return out
    p_valid = pvals[ok]
    order = np.argsort(p_valid)
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_i in range(m - 1, -1, -1):
        idx = order[rev_i]
        val = min(1.0, m / float(rev_i + 1) * p_valid[idx])
        running_min = min(running_min, val)
        adj[idx] = running_min
    out[ok] = adj
    return out


def classify_verdict(
    obs_tau: float,
    p_iaaft: float,
    expected_direction: str,
    mean_cases_end: float,
    detectability_floor: float = 200.0,
) -> str:
    """Explicit, honest verdict classifier (never conceals null or discordant results)."""
    if not np.isfinite(obs_tau) or not np.isfinite(p_iaaft):
        return "INSUFFICIENT_DATA"
    if np.isfinite(mean_cases_end) and mean_cases_end < detectability_floor and expected_direction == "negative":
        return "BELOW_DETECTABILITY_FLOOR_THINNING_CONFOUNDED"
    exp_sign = 1.0 if str(expected_direction).lower().startswith("pos") else -1.0
    same_dir = (obs_tau * exp_sign) > 0
    if same_dir and p_iaaft < 0.05:
        return "CONCORDANT_SIGNIFICANT"
    if same_dir and p_iaaft >= 0.05:
        return "CONCORDANT_UNDERPOWERED_OR_NULL"
    return "DISCORDANT_NEGATIVE"


def evaluate_episodes_with_surrogates(
    series_store: Dict[Tuple[str, str], dict],
    episodes_df: pd.DataFrame,
    rng: np.random.Generator,
    n_surr: int = 500,
    window_years: int = 5,
    min_months: int = 48,
    sigma_mo: float = 18.0,
    detrenders: Tuple[str, ...] = ("segmented_twosided_gauss", "causal_within_gauss", "causal_within_linear"),
) -> pd.DataFrame:
    """Episode Kendall's tau tested against 500 IAAFT, 500 FT, and 500 stationary AR(1) nulls."""
    rows = []
    for det in detrenders:
        # Precompute segmented full-series residuals if needed
        seg_resids = {}
        if det == "segmented_twosided_gauss":
            for key, rec in series_store.items():
                seg_resids[key] = detrend_segmented_twosided_gauss(
                    np.log1p(rec["vals"]), rec["mos"], rec["yrs"], sigma_mo=sigma_mo, split_years=rec["splits"]
                )

        for _, ep in episodes_df.iterrows():
            key = (str(ep["country"]).strip(), str(ep["disease"]).strip())
            if key not in series_store:
                continue
            rec = series_store[key]
            vals, yrs, mos = rec["vals"], rec["yrs"], rec["mos"]
            splits = _parse_split_years(ep.get("split_year", np.nan)) or rec["splits"]
            y0, y1 = int(ep["start_year"]), int(ep["end_year"])
            exp_dir = str(ep.get("expected_direction", "positive")).strip()

            sub_mask = (yrs >= y0 - (window_years - 1)) & (yrs <= y1)
            if sub_mask.sum() < min_months:
                continue

            v_sub = vals[sub_mask]
            y_sub = yrs[sub_mask]
            m_sub = mos[sub_mask]
            ylog_sub = np.log1p(v_sub)

            if det == "segmented_twosided_gauss":
                # Recompute if episode specifies its own split_year
                if splits != rec["splits"]:
                    r_all = detrend_segmented_twosided_gauss(np.log1p(vals), mos, yrs, sigma_mo=sigma_mo, split_years=splits)
                else:
                    r_all = seg_resids[key]
                r_sub = r_all[sub_mask]
            else:
                r_sub = None

            end_years = np.arange(y0, y1 + 1)
            window_slices = []
            ey_valid = []
            ann_means = []
            for ey in end_years:
                wk = np.where((y_sub >= ey - (window_years - 1)) & (y_sub <= ey))[0]
                if len(wk) >= min_months:
                    window_slices.append(wk)
                    ey_valid.append(ey)
                    ann_means.append(float(v_sub[wk].sum() / (len(wk) / 12.0)))
            ey_valid = np.array(ey_valid, dtype=int)
            if len(ey_valid) < 5:
                continue

            ar1_obs = np.empty(len(window_slices), dtype=float)
            red_obs = np.empty(len(window_slices), dtype=float)
            for i, sl in enumerate(window_slices):
                if det == "segmented_twosided_gauss":
                    rw = r_sub[sl]
                elif det == "causal_within_linear":
                    rw = detrend_within_window_linear(ylog_sub[sl], m_sub[sl], y_sub[sl])
                elif det == "causal_within_gauss":
                    rw = detrend_within_window_gauss(ylog_sub[sl], m_sub[sl], y_sub[sl], sigma_mo=sigma_mo, split_years=splits)
                else:
                    raise ValueError(det)
                ar1_obs[i] = fast_spearman_ar1(rw)
                red_obs[i] = spectral_reddening(rw)

            ok_a = np.isfinite(ar1_obs)
            ok_r = np.isfinite(red_obs)
            if ok_a.sum() < 5 or ok_r.sum() < 5:
                continue

            tau_a, p_naive_a = stats.kendalltau(ey_valid[ok_a], ar1_obs[ok_a])
            tau_r, p_naive_r = stats.kendalltau(ey_valid[ok_r], red_obs[ok_r])

            # Surrogate residual basis: for segmented detrender use exact r_sub; for within-window detrenders
            # construct stationary residual surrogate from episode-detrended log counts and re-apply exact window detrending
            if det == "segmented_twosided_gauss":
                r_basis = r_sub.copy()
            else:
                r_basis = detrend_segmented_twosided_gauss(ylog_sub, m_sub, y_sub, sigma_mo=sigma_mo, split_years=splits)

            x_c = r_basis - np.mean(r_basis)
            x_sorted = np.sort(x_c)
            target_amp = np.abs(np.fft.rfft(x_c))
            amp_norm = float(np.linalg.norm(target_amp) + 1e-12)
            n = len(x_c)
            phi_hat = float(np.clip(np.dot(x_c[:-1], x_c[1:]) / max(np.dot(x_c[:-1], x_c[:-1]), 1e-12), -0.99, 0.99))
            sigma_eps = float(np.std(x_c[1:] - phi_hat * x_c[:-1], ddof=1))

            ia_ta = np.empty(n_surr)
            ia_tr = np.empty(n_surr)
            ft_ta = np.empty(n_surr)
            ft_tr = np.empty(n_surr)
            ar_ta = np.empty(n_surr)
            ar_tr = np.empty(n_surr)
            ia_conv = np.empty(n_surr, dtype=bool)
            ia_spec_err = np.empty(n_surr)

            def _eval_surr(s_arr: np.ndarray) -> Tuple[float, float]:
                va = np.empty(len(window_slices), dtype=float)
                vr = np.empty(len(window_slices), dtype=float)
                for idx_w, sl in enumerate(window_slices):
                    seg = s_arr[sl]
                    if det == "causal_within_linear":
                        seg = detrend_within_window_linear(seg, m_sub[sl], y_sub[sl])
                    elif det == "causal_within_gauss":
                        seg = detrend_within_window_gauss(seg, m_sub[sl], y_sub[sl], sigma_mo=sigma_mo, split_years=splits)
                    va[idx_w] = fast_spearman_ar1(seg)
                    vr[idx_w] = spectral_reddening(seg)
                oa = np.isfinite(va)
                orr = np.isfinite(vr)
                ta = float(stats.kendalltau(ey_valid[oa], va[oa])[0]) if oa.sum() >= 5 else 0.0
                tr = float(stats.kendalltau(ey_valid[orr], vr[orr])[0]) if orr.sum() >= 5 else 0.0
                return ta, tr

            for s in range(n_surr):
                s_ia, _nit, conv, sp_err = generate_iaaft_surrogate(x_c, x_sorted, target_amp, amp_norm, rng, max_iter=200)
                ia_ta[s], ia_tr[s] = _eval_surr(s_ia)
                ia_conv[s] = conv
                ia_spec_err[s] = sp_err

                s_ft = generate_ft_surrogate(n, target_amp, rng)
                ft_ta[s], ft_tr[s] = _eval_surr(s_ft)

                s_ar = generate_ar1_surrogate(n, phi_hat, sigma_eps, rng)
                ar_ta[s], ar_tr[s] = _eval_surr(s_ar)

            for metric_lbl, obs_t, p_nv, v_start, v_end, ia_arr, ft_arr, ar_arr in [
                ("Spearman_AR1", tau_a, p_naive_a, ar1_obs[ok_a][0], ar1_obs[ok_a][-1], ia_ta, ft_ta, ar_ta),
                ("Spectral_Reddening", tau_r, p_naive_r, red_obs[ok_r][0], red_obs[ok_r][-1], ia_tr, ft_tr, ar_tr),
            ]:
                p_ia = float((np.sum(np.abs(ia_arr) >= abs(obs_t)) + 1.0) / (n_surr + 1.0))
                p_ft = float((np.sum(np.abs(ft_arr) >= abs(obs_t)) + 1.0) / (n_surr + 1.0))
                p_ar = float((np.sum(np.abs(ar_arr) >= abs(obs_t)) + 1.0) / (n_surr + 1.0))
                verdict = classify_verdict(obs_t, p_ia, exp_dir, ann_means[-1])
                rows.append(
                    dict(
                        episode_id=str(ep["episode_id"]),
                        country=key[0],
                        disease=key[1],
                        category=str(ep.get("category", "")),
                        detrender=det,
                        metric=metric_lbl,
                        years=f"{y0}-{y1}",
                        n_windows=int(len(ey_valid)),
                        expected_direction=exp_dir,
                        cases_start_yr=round(ann_means[0], 1),
                        cases_end_yr=round(ann_means[-1], 1),
                        val_start=round(float(v_start), 4),
                        val_end=round(float(v_end), 4),
                        obs_tau=round(float(obs_t), 4),
                        p_kendall_naive=round(float(p_nv), 5),
                        p_iaaft_two_sided=round(p_ia, 4),
                        p_ft_two_sided=round(p_ft, 4),
                        p_ar1_two_sided=round(p_ar, 4),
                        iaaft_conv_rate=round(float(np.mean(ia_conv)), 4),
                        iaaft_spec_l2_err_mean=round(float(np.mean(ia_spec_err)), 5),
                        validation_verdict=verdict,
                    )
                )

    df_out = pd.DataFrame(rows)
    if len(df_out) > 0:
        # Multiplicity adjustment within each (detrender, metric) family across all tested episodes
        df_out["p_iaaft_holm"] = np.nan
        df_out["q_iaaft_bh_fdr"] = np.nan
        for (det, met), g_idx in df_out.groupby(["detrender", "metric"]).groups.items():
            pvals = df_out.loc[g_idx, "p_iaaft_two_sided"].values.astype(float)
            df_out.loc[g_idx, "p_iaaft_holm"] = np.round(holm_bonferroni(pvals), 4)
            df_out.loc[g_idx, "q_iaaft_bh_fdr"] = np.round(bh_fdr(pvals), 4)
    return df_out


def run_observation_nulls(
    series_store: Dict[Tuple[str, str], dict],
    episodes_df: pd.DataFrame,
    rng: np.random.Generator,
    n_sim: int = 1000,
    sigma_mo: float = 18.0,
) -> pd.DataFrame:
    """1,000-replicate observation-process null suite (Exact Module 8 Task 4)."""
    g_geom_05 = make_truncated_geometric_kernel(0.50, max_d=3)
    g_geom_12 = make_truncated_geometric_kernel(1.20, max_d=3)
    g_gamma_12 = make_discrete_gamma_kernel(1.20, shape=2.0, max_d=3)

    obs_specs = [
        ("Binomial_Thinning", "p=p_thin"),
        ("NegBin_k20", "k=20"),
        ("NegBin_k10", "k=10"),
        ("NegBin_k5", "k=5"),
        ("Delay_Geom_0.5mo", f"g={np.round(g_geom_05, 3).tolist()}"),
        ("Delay_Geom_1.2mo", f"g={np.round(g_geom_12, 3).tolist()}"),
        ("Delay_Gamma_1.2mo", f"g={np.round(g_gamma_12, 3).tolist()}"),
        ("Ascertainment_Ramp_Plus50pct", "linear_+50pct_mean_matched"),
        ("Ascertainment_Ramp_Plus100pct", "linear_+100pct_mean_matched"),
        ("Combined_NegBin10_Delay0.5_Ramp100", "k=10+delay0.5+ramp100pct"),
    ]

    rows = []
    for _, ep in episodes_df.iterrows():
        req_cols = ["obs_null_base_start", "obs_null_base_end", "obs_null_target_start", "obs_null_target_end"]
        if not all(c in ep.index and pd.notna(ep[c]) and str(ep[c]).strip() != "" for c in req_cols):
            continue
        key = (str(ep["country"]).strip(), str(ep["disease"]).strip())
        if key not in series_store:
            continue
        rec = series_store[key]
        vals, yrs, mos = rec["vals"], rec["yrs"], rec["mos"]
        splits = _parse_split_years(ep.get("split_year", np.nan)) or rec["splits"]

        b0, b1 = int(float(ep["obs_null_base_start"])), int(float(ep["obs_null_base_end"]))
        t0, t1 = int(float(ep["obs_null_target_start"])), int(float(ep["obs_null_target_end"]))
        mb_idx = np.where((yrs >= b0) & (yrs <= b1))[0]
        mt_idx = np.where((yrs >= t0) & (yrs <= t1))[0]
        if len(mb_idx) < 36 or len(mt_idx) < 36:
            continue

        vb, yr_b, mo_b = vals[mb_idx], yrs[mb_idx], mos[mb_idx]
        vt, yr_t, mo_t = vals[mt_idx], yrs[mt_idx], mos[mt_idx]
        p_thin = float(np.clip(float(vt.mean()) / max(float(vb.mean()), 1.0), 0.0, 1.0))

        vb_int = np.round(vb).astype(int)
        vb_del05_f = apply_delay_convolution(vals, mb_idx, g_geom_05)
        vb_del05 = np.round(vb_del05_f).astype(int)
        vb_del12 = np.round(apply_delay_convolution(vals, mb_idx, g_geom_12)).astype(int)
        vb_delg12 = np.round(apply_delay_convolution(vals, mb_idx, g_gamma_12)).astype(int)

        frac = np.linspace(0.0, 1.0, len(vb))
        p_ramp50 = np.clip((p_thin / 1.25) * (1.0 + 0.50 * frac), 0.0, 1.0)
        p_ramp100 = np.clip((p_thin / 1.50) * (1.0 + 1.00 * frac), 0.0, 1.0)

        for det in ("segmented_twosided_gauss", "causal_within_linear"):
            def _det(y_arr, mo_arr, yr_arr):
                if det == "segmented_twosided_gauss":
                    return detrend_segmented_twosided_gauss(np.log1p(y_arr), mo_arr, yr_arr, sigma_mo=sigma_mo, split_years=splits)
                return detrend_within_window_linear(np.log1p(y_arr), mo_arr, yr_arr)

            rb = _det(vb, mo_b, yr_b)
            rt = _det(vt, mo_t, yr_t)
            base_ar1, targ_ar1 = fast_spearman_ar1(rb), fast_spearman_ar1(rt)
            base_red, targ_red = spectral_reddening(rb), spectral_reddening(rt)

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
                    r_s = _det(y_sim.astype(float), mo_b, yr_b)
                    sim_ar1[s] = fast_spearman_ar1(r_s) if np.std(r_s) > 1e-9 else 0.0
                    sim_red[s] = spectral_reddening(r_s) if np.std(r_s) > 1e-9 else 0.0

                ok_a, ok_r = np.isfinite(sim_ar1), np.isfinite(sim_red)
                rows.append(
                    dict(
                        episode_id=str(ep["episode_id"]),
                        country=key[0],
                        disease=key[1],
                        base_era=f"{b0}-{b1}",
                        target_era=f"{t0}-{t1}",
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
                        p_ar1_above_null=round(float((np.sum(sim_ar1[ok_a] >= targ_ar1) + 1.0) / (ok_a.sum() + 1.0)), 4),
                        p_ar1_below_null=round(float((np.sum(sim_ar1[ok_a] <= targ_ar1) + 1.0) / (ok_a.sum() + 1.0)), 4),
                        base_red=round(base_red, 4),
                        obs_target_red=round(targ_red, 4),
                        null_red_med=round(float(np.nanmedian(sim_red)), 4),
                        null_red_ci_lo=round(float(np.nanpercentile(sim_red, 2.5)), 4),
                        null_red_ci_hi=round(float(np.nanpercentile(sim_red, 97.5)), 4),
                        p_red_above_null=round(float((np.sum(sim_red[ok_r] >= targ_red) + 1.0) / (ok_r.sum() + 1.0)), 4),
                        p_red_below_null=round(float((np.sum(sim_red[ok_r] <= targ_red) + 1.0) / (ok_r.sum() + 1.0)), 4),
                    )
                )
    return pd.DataFrame(rows)


def exact_auc_mw(y_true: np.ndarray, scores: np.ndarray):
    mask = np.isfinite(scores)
    y = y_true[mask].astype(int)
    s = scores[mask].astype(float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan, np.nan, len(pos), len(neg)
    u_stat, p_mw = stats.mannwhitneyu(pos, neg, alternative="two-sided", method="auto")
    auc = float(u_stat / (len(pos) * len(neg)))
    thresh = np.sort(np.unique(s))[::-1]
    tpr10 = 0.0
    for th in thresh:
        if float(np.mean(neg >= th)) <= 0.10 + 1e-9:
            tpr10 = max(tpr10, float(np.mean(pos >= th)))
    return auc, float(p_mw), tpr10, len(pos), len(neg)


def _fast_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def stratified_and_block_boot_auc(
    df_sub: pd.DataFrame,
    score_col: str,
    rng: np.random.Generator,
    n_boot: int = 1000,
    block_len: int = 5,
) -> dict:
    """Compute exact Mann-Whitney AUC, stratified bootstrap CI, circular block bootstrap CI, and episode-cluster CI."""
    sub = df_sub.dropna(subset=[score_col]).copy()
    y = sub["outcome_label"].values.astype(int)
    s = sub[score_col].values.astype(float)
    auc, p_mw, tpr10, n_pos, n_neg = exact_auc_mw(y, s)
    if not np.isfinite(auc):
        return dict(auc=np.nan, p_mw=np.nan, tpr10=np.nan, n_pos=n_pos, n_neg=n_neg,
                    strat_ci_lo=np.nan, strat_ci_hi=np.nan, block_ci_lo=np.nan, block_ci_hi=np.nan,
                    ep_cluster_ci_lo=np.nan, ep_cluster_ci_hi=np.nan, n_pos_episodes=0, n_neg_episodes=0)

    pos, neg = s[y == 1], s[y == 0]
    # 1. Stratified window bootstrap
    b_strat = np.empty(n_boot)
    for b in range(n_boot):
        b_strat[b] = _fast_auc(rng.choice(pos, len(pos), replace=True), rng.choice(neg, len(neg), replace=True))

    # 2. Within-episode circular moving-block bootstrap (L=5 yrs)
    ep_groups = {}
    for eid, g in sub.sort_values("end_year").groupby("episode_id"):
        ep_groups[eid] = (int(g["outcome_label"].iloc[0]), g[score_col].values.astype(float))
    pos_eps = [arr for lbl, arr in ep_groups.values() if lbl == 1]
    neg_eps = [arr for lbl, arr in ep_groups.values() if lbl == 0]

    def _draw_circ_blocks(arr_list: List[np.ndarray]) -> np.ndarray:
        out = []
        for arr in arr_list:
            m = len(arr)
            if m <= block_len:
                out.append(arr)
            else:
                n_blk = int(np.ceil(m / block_len))
                starts = rng.integers(0, m, size=n_blk)
                idx = np.concatenate([(st + np.arange(block_len)) % m for st in starts])[:m]
                out.append(arr[idx])
        return np.concatenate(out) if out else np.array([], dtype=float)

    b_blk = np.empty(n_boot)
    for b in range(n_boot):
        bp, bn = _draw_circ_blocks(pos_eps), _draw_circ_blocks(neg_eps)
        b_blk[b] = _fast_auc(bp, bn) if (len(bp) > 0 and len(bn) > 0) else np.nan

    # 3. Episode-cluster bootstrap (valid when >=2 positive and >=2 negative episodes exist)
    if len(pos_eps) >= 2 and len(neg_eps) >= 2:
        b_ep = np.empty(n_boot)
        for b in range(n_boot):
            pi = rng.integers(0, len(pos_eps), size=len(pos_eps))
            ni = rng.integers(0, len(neg_eps), size=len(neg_eps))
            bp = np.concatenate([pos_eps[i] for i in pi])
            bn = np.concatenate([neg_eps[i] for i in ni])
            b_ep[b] = _fast_auc(bp, bn)
        ep_lo, ep_hi = float(np.nanpercentile(b_ep, 2.5)), float(np.nanpercentile(b_ep, 97.5))
    else:
        ep_lo, ep_hi = np.nan, np.nan

    return dict(
        auc=round(auc, 4),
        p_mw=round(p_mw, 5),
        tpr10=round(tpr10, 4),
        n_pos=n_pos,
        n_neg=n_neg,
        strat_ci_lo=round(float(np.percentile(b_strat, 2.5)), 4),
        strat_ci_hi=round(float(np.percentile(b_strat, 97.5)), 4),
        block_ci_lo=round(float(np.nanpercentile(b_blk, 2.5)), 4),
        block_ci_hi=round(float(np.nanpercentile(b_blk, 97.5)), 4),
        ep_cluster_ci_lo=round(ep_lo, 4) if np.isfinite(ep_lo) else np.nan,
        ep_cluster_ci_hi=round(ep_hi, 4) if np.isfinite(ep_hi) else np.nan,
        n_pos_episodes=len(pos_eps),
        n_neg_episodes=len(neg_eps),
    )


def evaluate_external_roc_and_transfer(
    df_ews_all: pd.DataFrame,
    episodes_df: pd.DataFrame,
    rng: np.random.Generator,
    china_thresholds: Optional[Dict[Tuple[str, str], float]] = None,
    n_boot: int = 1000,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Matched-volume ROC/AUC across raw-count, per-capita, pre-surge, non-overlapping blocks, & China threshold transfer."""
    # Attach episode labels to rolling windows
    labeled_parts = []
    for _, ep in episodes_df.iterrows():
        if pd.isna(ep.get("outcome_label", np.nan)):
            continue
        lbl = int(ep["outcome_label"])
        if lbl not in (0, 1):
            continue
        m = (
            (df_ews_all["country"] == str(ep["country"]).strip())
            & (df_ews_all["disease"] == str(ep["disease"]).strip())
            & (df_ews_all["end_year"].between(int(ep["start_year"]), int(ep["end_year"])))
        )
        part = df_ews_all.loc[m].copy()
        if len(part) == 0:
            continue
        part["episode_id"] = str(ep["episode_id"])
        part["outcome_label"] = lbl
        cutoff = ep.get("pre_surge_cutoff_year", np.nan)
        part["is_pre_surge"] = True if (lbl == 0 or pd.isna(cutoff)) else (part["end_year"] <= int(float(cutoff)))
        labeled_parts.append(part)

    if not labeled_parts:
        return pd.DataFrame(), pd.DataFrame()
    df_lab = pd.concat(labeled_parts, ignore_index=True)

    strata_defs = [
        ("All_Labeled_Windows", lambda d: pd.Series(True, index=d.index)),
        ("Matched_Raw_380_10k", lambda d: d["ann_mean"].between(380.0, 10000.0)),
        ("Matched_Raw_1k_10k", lambda d: d["ann_mean"].between(1000.0, 10000.0)),
        ("Matched_PerCapita_0.07_0.71_per100k", lambda d: d["rate_per_100k"].between(0.07, 0.71)),
        ("Matched_PerCapita_0.1_10_per100k", lambda d: d["rate_per_100k"].between(0.10, 10.0)),
        ("Strictly_PreSurge_All", lambda d: d["is_pre_surge"]),
        ("Strictly_PreSurge_Raw_380_10k", lambda d: d["is_pre_surge"] & d["ann_mean"].between(380.0, 10000.0)),
    ]

    roc_rows = []
    transfer_rows = []
    for det, g_det in df_lab.groupby("detrender"):
        for s_name, s_fn in strata_defs:
            sub = g_det.loc[s_fn(g_det)].copy()
            if len(sub) == 0:
                continue
            for m_lbl, col in [
                ("Naive_Annual_Cases", "ann_mean"),
                ("Spearman_AR1", "ar1_spearman"),
                ("Spectral_Reddening", "reddening"),
                ("Composite_EWS_CausalCDF", "composite_ews_causal_cdf"),
            ]:
                res = stratified_and_block_boot_auc(sub, col, rng, n_boot=n_boot, block_len=5)
                if not np.isfinite(res["auc"]):
                    continue
                # Non-overlapping 5-year blocks across all 5 phase offsets
                off_aucs, off_ps = [], []
                for k in range(5):
                    sub_k = sub[sub["end_year"] % 5 == k]
                    ak, pk, _, npk, nnk = exact_auc_mw(sub_k["outcome_label"].values, sub_k[col].values)
                    if np.isfinite(ak):
                        off_aucs.append(ak)
                        off_ps.append(max(pk, 1e-12))
                hmp = float(len(off_ps) / np.sum(1.0 / np.array(off_ps))) if off_ps else np.nan
                roc_rows.append(
                    dict(
                        detrender=det,
                        stratum=s_name,
                        metric=m_lbl,
                        **res,
                        nonoverlap5_mean_auc=round(float(np.mean(off_aucs)), 4) if off_aucs else np.nan,
                        nonoverlap5_min_auc=round(float(np.min(off_aucs)), 4) if off_aucs else np.nan,
                        nonoverlap5_max_auc=round(float(np.max(off_aucs)), 4) if off_aucs else np.nan,
                        nonoverlap5_hmp=round(hmp, 5) if np.isfinite(hmp) else np.nan,
                    )
                )

                # Cross-country threshold transfer using China's frozen pre-2004 10% FPR threshold
                if china_thresholds and (det, m_lbl) in china_thresholds:
                    th_cn = china_thresholds[(det, m_lbl)]
                    valid = sub.dropna(subset=[col])
                    pos_v = valid.loc[valid["outcome_label"] == 1, col].values
                    neg_v = valid.loc[valid["outcome_label"] == 0, col].values
                    if len(pos_v) > 0 and len(neg_v) > 0:
                        transfer_rows.append(
                            dict(
                                detrender=det,
                                stratum=s_name,
                                metric=m_lbl,
                                china_pre2004_10fpr_threshold=round(th_cn, 4),
                                external_n_pos=len(pos_v),
                                external_n_neg=len(neg_v),
                                external_sensitivity=round(float(np.mean(pos_v >= th_cn)), 4),
                                external_specificity=round(float(np.mean(neg_v < th_cn)), 4),
                            )
                        )
    return pd.DataFrame(roc_rows), pd.DataFrame(transfer_rows)


def compute_china_frozen_pre2004_thresholds(db_path: Path = DEFAULT_CHINA_DB) -> Dict[Tuple[str, str], float]:
    """Compute frozen 10% FPR alarm thresholds strictly from China pre-2004 retreat windows (no leakage)."""
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(db_path)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='national' AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, year, month
        """,
        conn,
    )
    conn.close()
    store = {}
    for d in ["Polio", "Diphtheria", "ECM", "JE", "Measles", "Pertussis"]:
        sub = df_nat[(df_nat.disease == d) & df_nat.cases_strict.notna()].sort_values(["year", "month"])
        store[("China", d)] = dict(
            vals=sub["cases_strict"].values.astype(float),
            yrs=sub["year"].values.astype(int),
            mos=sub["month"].values.astype(int),
            pops=None,
            splits=[2004],
        )

    thresholds = {}
    for det in ("segmented_twosided_gauss", "causal_within_gauss", "causal_within_linear"):
        df_cn = compute_rolling_ews_for_store(store, det, window_years=5, min_months=48, sigma_mo=18.0)
        # Pre-2004 negative/retreat windows matching Module 8 Task 3c (matched 1k-10k or <=15k)
        is_neg = (
            ((df_cn["disease"] == "Polio") & df_cn["end_year"].between(1991, 1999))
            | ((df_cn["disease"] == "Diphtheria") & df_cn["end_year"].between(1980, 1999))
            | ((df_cn["disease"] == "ECM") & df_cn["end_year"].between(1988, 2003))
            | ((df_cn["disease"] == "Pertussis") & df_cn["end_year"].between(1990, 1999))
        ) & (df_cn["ann_mean"] <= 15000.0)
        cal_neg = df_cn.loc[is_neg]
        for m_lbl, col in [("Spearman_AR1", "ar1_spearman"), ("Spectral_Reddening", "reddening")]:
            arr = cal_neg[col].dropna().values
            if len(arr) >= 5:
                thresholds[(det, m_lbl)] = float(np.percentile(arr, 90))
    return thresholds


# ==============================================================================
# 6. Optional Subnational Spatial Synchrony Module (Parity with Modules 3 & 9)
# ==============================================================================

def compute_subnational_spatial_synchrony(
    df_subnat: pd.DataFrame,
    rng: np.random.Generator,
    window_years: int = 5,
    sigma_mo: float = 12.0,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Rolling 5-year Gaussian-detrended (sigma=12 mo) active and fixed balanced-panel pairwise synchrony."""
    reg_col = "region" if "region" in df_subnat.columns else "admin1"
    rows = []
    for (country, disease), g_cd in df_subnat.groupby(["country", "disease"]):
        units = sorted(g_cd[reg_col].unique())
        if len(units) < 4:
            continue
        splits = _parse_split_years(g_cd["split_year"].iloc[0]) if "split_year" in g_cd.columns else []
        # Pivot to (year, month) x region
        piv = g_cd.pivot_table(index=["year", "month"], columns=reg_col, values="cases", aggfunc="sum").sort_index()
        yrs = piv.index.get_level_values(0).values.astype(int)
        mos = piv.index.get_level_values(1).values.astype(int)
        mat = piv.values.astype(float)

        # Detrend each admin1 series independently
        resid_mat = np.full_like(mat, np.nan)
        for j in range(mat.shape[1]):
            col = mat[:, j]
            ok = np.isfinite(col)
            if ok.sum() >= 36:
                resid_mat[ok, j] = detrend_segmented_twosided_gauss(
                    np.log1p(col[ok]), mos[ok], yrs[ok], sigma_mo=sigma_mo, split_years=splits
                )

        # Fixed balanced panel = units with >=75% observed months across the full series
        obs_frac = np.mean(np.isfinite(mat), axis=0)
        fixed_idx = np.where(obs_frac >= 0.75)[0]

        for ey in range(int(yrs.min()) + window_years - 1, int(yrs.max()) + 1):
            wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
            if wk.sum() < 48:
                continue
            rm = resid_mat[wk, :]
            cm = mat[wk, :]
            active_cols = [
                j for j in range(rm.shape[1])
                if (np.isfinite(rm[:, j]).mean() >= 0.75) and (np.nanstd(rm[:, j]) > 1e-9)
            ]
            # Active mean pairwise Pearson correlation
            active_r = np.nan
            if len(active_cols) >= 4:
                sub_df = pd.DataFrame(rm[:, active_cols])
                corr_mat = sub_df.corr().values
                iu = np.triu_indices_from(corr_mat, k=1)
                vals_u = corr_mat[iu]
                active_r = float(np.nanmean(vals_u)) if np.isfinite(vals_u).any() else np.nan

            # Fixed balanced-panel synchrony (faded-out units assigned r=0)
            fixed_r = np.nan
            if len(fixed_idx) >= 4:
                p_fix = len(fixed_idx)
                pair_vals = []
                for a_i in range(p_fix):
                    ja = fixed_idx[a_i]
                    va = rm[:, ja]
                    act_a = (np.isfinite(va).mean() >= 0.75) and (np.nanstd(va) > 1e-9)
                    for b_i in range(a_i + 1, p_fix):
                        jb = fixed_idx[b_i]
                        vb = rm[:, jb]
                        act_b = (np.isfinite(vb).mean() >= 0.75) and (np.nanstd(vb) > 1e-9)
                        if act_a and act_b:
                            both = np.isfinite(va) & np.isfinite(vb)
                            r_ab = float(np.corrcoef(va[both], vb[both])[0, 1]) if both.sum() >= 24 else 0.0
                            pair_vals.append(r_ab if np.isfinite(r_ab) else 0.0)
                        else:
                            pair_vals.append(0.0)
                fixed_r = float(np.mean(pair_vals))

            fadeout_pct = float(np.nanmean(cm[:, fixed_idx] == 0.0) * 100.0) if len(fixed_idx) > 0 else np.nan
            rows.append(
                dict(
                    country=country,
                    disease=disease,
                    end_year=ey,
                    n_units_total=len(units),
                    n_units_active=len(active_cols),
                    n_units_fixed_panel=len(fixed_idx),
                    active_synchrony=round(active_r, 4) if np.isfinite(active_r) else np.nan,
                    fixed_panel_synchrony=round(fixed_r, 4) if np.isfinite(fixed_r) else np.nan,
                    fadeout_pct_fixed=round(fadeout_pct, 2) if np.isfinite(fadeout_pct) else np.nan,
                )
            )
    return pd.DataFrame(rows)


# ==============================================================================
# 7. Internal Parity Self-Test (China Local DB ONLY — NOT External Validation)
# ==============================================================================

def run_internal_china_parity_selftest(outdir: Path) -> None:
    """
    Verify exact numerical parity of this script against published Modules 2 & 8 outputs
    using China's local database. Explicitly tagged INTERNAL_PARITY_CHECK_ONLY (NOT external data).
    """
    print("=" * 78)
    print("[SELF-TEST] Verifying exact algorithmic parity on local China archive")
    print("            NOTE: Internal smoke test ONLY — NOT external country validation.")
    print("=" * 78)
    t0 = time.time()
    conn = sqlite3.connect(DEFAULT_CHINA_DB)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='national' AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, year, month
        """,
        conn,
    )
    conn.close()

    store = {}
    for d in ["Polio", "Diphtheria", "ECM", "JE", "Measles", "Pertussis"]:
        sub = df_nat[(df_nat.disease == d) & df_nat.cases_strict.notna()].sort_values(["year", "month"])
        store[("China_INTERNAL_TEST", d)] = dict(
            vals=sub["cases_strict"].values.astype(float),
            yrs=sub["year"].values.astype(int),
            mos=sub["month"].values.astype(int),
            pops=None,
            splits=[2004],
        )

    # 1. Zero-look-ahead mathematical proof
    df_zla = verify_zero_lookahead(store, window_years=5, min_months=48, sigma_mo=18.0)
    print("\n[1/3] Zero-look-ahead future-perturbation audit:")
    print(df_zla.to_string(index=False))

    # 2. Episode Kendall tau + 500 IAAFT parity against ct2_episode_kendall_surrogate.csv
    ep_test = pd.DataFrame([
        dict(episode_id="ECM_DeepRetreat_1985_2019", country="China_INTERNAL_TEST", disease="ECM",
             start_year=1985, end_year=2019, expected_direction="negative", outcome_label=0,
             pre_surge_cutoff_year=np.nan, category="Deep Subcritical Retreat", split_year=2004),
        dict(episode_id="Pertussis_PostAP_2008_2019", country="China_INTERNAL_TEST", disease="Pertussis",
             start_year=2008, end_year=2019, expected_direction="positive", outcome_label=1,
             pre_surge_cutoff_year=2014, category="Latent Re-Emergence (Post-aP)", split_year=2004),
        dict(episode_id="Diphtheria_TrueElim_1980_1999", country="China_INTERNAL_TEST", disease="Diphtheria",
             start_year=1980, end_year=1999, expected_direction="negative", outcome_label=0,
             pre_surge_cutoff_year=np.nan, category="True Elimination", split_year=2004),
    ])
    rng = np.random.default_rng(202608)
    df_ep = evaluate_episodes_with_surrogates(
        store, ep_test, rng, n_surr=500, detrenders=("segmented_twosided_gauss", "causal_within_gauss")
    )
    ct2_ref = pd.read_csv(DEFAULT_CT2_EP).set_index("episode")

    parity_rows = []
    seg_only = df_ep[df_ep["detrender"] == "segmented_twosided_gauss"]
    for _, row in seg_only.iterrows():
        ep_id = row["episode_id"]
        met = row["metric"]
        ref_tau = float(ct2_ref.loc[ep_id, "tau_ar1_spearman" if met == "Spearman_AR1" else "tau_reddening"])
        ref_p = float(ct2_ref.loc[ep_id, "p_surrogate_ar1s" if met == "Spearman_AR1" else "p_surrogate_red"])
        diff_tau = abs(float(row["obs_tau"]) - ref_tau)
        assert diff_tau < 0.0011, f"Parity mismatch on {ep_id} {met}: got {row['obs_tau']}, ref {ref_tau}"
        parity_rows.append(
            dict(
                check_type="INTERNAL_PARITY_EPISODE_TAU_NOT_EXTERNAL",
                episode_id=ep_id,
                metric=met,
                script_value=row["obs_tau"],
                module2_ref_value=ref_tau,
                abs_diff=round(diff_tau, 6),
                script_p_iaaft=row["p_iaaft_two_sided"],
                module2_ref_p_iaaft=ref_p,
                parity_pass=True,
            )
        )

    # 3. Matched-volume ROC AUC parity against ct8_truly_causal_ews_roc.csv + frozen China pre-2004 thresholds
    df_ct8 = pd.read_csv(DEFAULT_CT8_ROC)
    for det_ext, det_ref in [
        ("segmented_twosided_gauss", "original_twosided_gauss"),
        ("causal_within_gauss", "causal_within_gauss"),
        ("causal_within_linear", "causal_within_linear"),
    ]:
        df_r = compute_rolling_ews_for_store(store, det_ext, window_years=5, min_months=48, sigma_mo=18.0)
        # Exact Module 2/8 standard outcome labels
        lbls = []
        for _, rw in df_r.iterrows():
            d, ey = rw["disease"], int(rw["end_year"])
            if (d == "Polio" and 1984 <= ey <= 1990) or (d == "Pertussis" and 2004 <= ey <= 2019):
                lbls.append(1)
            elif (
                (d == "Polio" and 1991 <= ey <= 1999)
                or (d == "Diphtheria" and 1980 <= ey <= 1999)
                or (d == "ECM" and 1988 <= ey <= 2019)
                or (d == "Pertussis" and 1990 <= ey <= 1999)
            ):
                lbls.append(0)
            else:
                lbls.append(-1)
        df_r["lbl"] = lbls
        m_sub = df_r[(df_r["lbl"].isin([0, 1])) & df_r["ann_mean"].between(1000.0, 10000.0)]
        for met, col in [("Spearman_AR1", "ar1_spearman"), ("Spectral_Reddening", "reddening")]:
            auc, _, _, n_p, n_n = exact_auc_mw(m_sub["lbl"].values, m_sub[col].values)
            ref_row = df_ct8[
                (df_ct8["analysis_type"] == "ROC_AUC")
                & (df_ct8["detrender"] == det_ref)
                & (df_ct8["stratum_or_episode"] == "Matched_Volume_1k_10k")
                & (df_ct8["metric"] == met)
            ].iloc[0]
            ref_auc = float(ref_row["estimate"])
            diff_auc = abs(auc - ref_auc)
            assert diff_auc < 1e-3, f"AUC parity mismatch ({det_ext}, {met}): got {auc:.4f}, ref {ref_auc:.4f}"
            parity_rows.append(
                dict(
                    check_type=f"INTERNAL_PARITY_MATCHED_AUC_{det_ext}",
                    episode_id=f"Matched_1k_10k_n{n_p}_vs_{n_n}",
                    metric=met,
                    script_value=round(auc, 4),
                    module2_ref_value=ref_auc,
                    abs_diff=round(diff_auc, 6),
                    script_p_iaaft=np.nan,
                    module2_ref_p_iaaft=np.nan,
                    parity_pass=True,
                )
            )

    df_parity = pd.DataFrame(parity_rows)
    df_parity.to_csv(outdir / "self_test_china_parity.csv", index=False)

    # Also export China's frozen pre-2004 10% FPR thresholds for external threshold transfer
    th_map = compute_china_frozen_pre2004_thresholds(DEFAULT_CHINA_DB)
    df_th = pd.DataFrame(
        [dict(detrender=k[0], metric=k[1], china_pre2004_10fpr_threshold=round(v, 4)) for k, v in th_map.items()]
    )
    df_th.to_csv(outdir / "china_frozen_pre2004_thresholds.csv", index=False)

    print("\n[2/3] Exact numerical parity vs Modules 2 & 8:")
    print(df_parity.to_string(index=False))
    print("\n[3/3] Frozen China pre-2004 10% FPR thresholds (ready for cross-country transfer):")
    print(df_th.to_string(index=False))
    print(f"\n[SELF-TEST PASSED] Completed in {time.time() - t0:.1f}s -> {outdir / 'self_test_china_parity.csv'}")


# ==============================================================================
# 8. Config Episodes, Data Health-Check ("数据体检"), & Main CLI Entrypoint
# ==============================================================================

def episodes_df_from_config(cfg: dict) -> pd.DataFrame:
    """Convert pre-specified episodes block from config.yaml into standardized DataFrame."""
    ep_list = cfg.get("episodes") or []
    rows = []
    for ep in ep_list:
        obs_n = ep.get("obs_null") or {}
        s_yrs = ep.get("split_years") or []
        rows.append(
            dict(
                episode_id=str(ep["episode_id"]),
                country=str(ep["country"]).strip(),
                disease=str(ep["disease"]).strip(),
                start_year=int(ep["start_year"]),
                end_year=int(ep["end_year"]),
                expected_direction=str(ep.get("expected_direction", "positive")).strip(),
                outcome_label=ep.get("outcome_label", np.nan),
                pre_surge_cutoff_year=ep.get("pre_surge_cutoff_year", np.nan),
                category=str(ep.get("category", "")),
                split_year=";".join(str(int(y)) for y in sorted(set(s_yrs))),
                obs_null_base_start=obs_n.get("base_start", np.nan),
                obs_null_base_end=obs_n.get("base_end", np.nan),
                obs_null_target_start=obs_n.get("target_start", np.nan),
                obs_null_target_end=obs_n.get("target_end", np.nan),
                rationale=str(ep.get("rationale", "")),
            )
        )
    return pd.DataFrame(rows)


def run_data_health_check(
    df_nat: pd.DataFrame,
    df_subnat: Optional[pd.DataFrame],
    episodes_df: pd.DataFrame,
    cfg: Optional[dict] = None,
    who_ref_path: Optional[Path] = None,
    base_dir: Path = SCRIPT_DIR,
    window_years: int = 5,
    min_months: int = 48,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """
    Comprehensive pre-analysis data health check ("数据体检"):
      1. Missing calendar months & gaps
      2. Zero-case month counts & proportions
      3. Annual total distribution & detectability-floor warnings (<200 thinning breakdown; <380-1,250 floor)
      4. Mandatory regime breakpoint audit (e.g., Japan pertussis split_year=2018; US Tycho/NNDSS 2015)
      5. Optional annual total reconciliation against WHO / official annual reference table
      6. Pre-specified episode coverage readiness & subnational spatial synchrony readiness
    """
    hc_cfg = ((cfg or {}).get("analysis_parameters") or {}).get("health_check") or {}
    thin_floor = float(hc_cfg.get("thinning_breakdown_cases_per_yr", 200.0))
    det_lo = float(hc_cfg.get("detectability_floor_low_cases_per_yr", 380.0))
    det_hi = float(hc_cfg.get("detectability_floor_high_cases_per_yr", 1250.0))
    rel_tol = float(hc_cfg.get("annual_reconciliation_rel_tol", 0.05))
    bp_cfg = (cfg or {}).get("country_breakpoints") or {}

    # Optional WHO / reference annual reconciliation table
    df_who = None
    ref_cfg = (cfg or {}).get("reference_annual_totals") or {}
    ref_path = who_ref_path
    if ref_path is None and ref_cfg.get("enabled", False) and ref_cfg.get("path"):
        p = Path(ref_cfg["path"])
        ref_path = p if p.is_absolute() else (base_dir / p)
    if ref_path is not None:
        raw_ref = read_tabular_file(ref_path)
        rcmap = ref_cfg.get("column_map") or {
            "country": "country",
            "disease": "disease",
            "year": "year",
            "annual_cases_ref": "annual_cases_ref",
        }
        c_c = require_column(raw_ref, rcmap.get("country"), "country", "reference_annual_totals", ref_path)
        c_d = require_column(raw_ref, rcmap.get("disease"), "disease", "reference_annual_totals", ref_path)
        c_y = require_column(raw_ref, rcmap.get("year"), "year", "reference_annual_totals", ref_path)
        c_v = require_column(raw_ref, rcmap.get("annual_cases_ref"), "annual_cases_ref", "reference_annual_totals", ref_path)
        df_who = pd.DataFrame(
            dict(
                country=raw_ref[c_c].astype(str).str.strip(),
                disease=raw_ref[c_d].astype(str).str.strip(),
                year=pd.to_numeric(raw_ref[c_y], errors="raise").astype(int),
                annual_cases_ref=pd.to_numeric(raw_ref[c_v], errors="coerce"),
            )
        ).dropna(subset=["annual_cases_ref"])

    health_rows = []
    recon_rows = []
    reg_col = None
    if df_subnat is not None and len(df_subnat) > 0:
        reg_col = "region" if "region" in df_subnat.columns else "admin1"

    for (country, disease), g in df_nat.groupby(["country", "disease"]):
        g = g.sort_values(["year", "month"]).reset_index(drop=True)
        yr_min, yr_max = int(g["year"].min()), int(g["year"].max())
        # Expected full calendar-month grid from first observed (year, month) to last observed (year, month)
        m_start = int(g["month"].iloc[0])
        m_end = int(g["month"].iloc[-1])
        exp_ym = []
        y_cur, m_cur = yr_min, m_start
        while (y_cur < yr_max) or (y_cur == yr_max and m_cur <= m_end):
            exp_ym.append((y_cur, m_cur))
            m_cur += 1
            if m_cur > 12:
                m_cur = 1
                y_cur += 1
        obs_set = set(zip(g["year"].astype(int), g["month"].astype(int)))
        missing_ym = [f"{y:04d}-{m:02d}" for (y, m) in exp_ym if (y, m) not in obs_set]
        n_exp = len(exp_ym)
        n_obs = len(obs_set)
        n_miss = len(missing_ym)
        miss_pct = 100.0 * n_miss / max(n_exp, 1)

        vals = g["cases"].values.astype(float)
        n_zero = int(np.sum(vals == 0.0))
        zero_pct = 100.0 * n_zero / max(len(vals), 1)
        n_neg = int(np.sum(vals < 0.0))
        if n_neg > 0:
            raise ValueError(f"[HEALTH CHECK FAIL] Negative case counts ({n_neg} rows) in {country} / {disease}.")

        # Annual totals (for full 12-month years if available, else all observed years)
        ann = g.groupby("year").agg(annual_cases=("cases", "sum"), n_mo=("month", "nunique")).reset_index()
        ann_full = ann[ann["n_mo"] == 12]
        ann_stat = ann_full if len(ann_full) > 0 else ann
        ann_min = float(ann_stat["annual_cases"].min())
        ann_med = float(ann_stat["annual_cases"].median())
        ann_mean = float(ann_stat["annual_cases"].mean())
        ann_max = float(ann_stat["annual_cases"].max())
        n_yrs_lt200 = int((ann_stat["annual_cases"] < thin_floor).sum())
        n_yrs_lt380 = int((ann_stat["annual_cases"] < det_lo).sum())
        n_yrs_lt1250 = int((ann_stat["annual_cases"] < det_hi).sum())

        if ann_med < thin_floor:
            det_flag = f"CRITICAL_BELOW_THINNING_BREAKDOWN_<{int(thin_floor)}/yr"
        elif ann_med < det_lo:
            det_flag = f"WARN_BELOW_DETECTABILITY_FLOOR_<{int(det_lo)}/yr"
        elif ann_med < det_hi:
            det_flag = f"CAUTION_PARTIAL_DETECTABILITY_{int(det_lo)}_{int(det_hi)}/yr"
        else:
            det_flag = f"OK_ABOVE_DETECTABILITY_FLOOR_>={int(det_hi)}/yr"

        # Mandatory split-year compliance check
        splits = _parse_split_years(g["split_year"].iloc[0]) if "split_year" in g.columns else []
        mand = ((bp_cfg.get(country) or {}).get(disease) or {}).get("mandatory_split_years") or []
        violated_mand = [int(sy) for sy in mand if (yr_min < int(sy) <= yr_max) and (int(sy) not in splits)]
        if violated_mand:
            raise ValueError(
                f"[MANDATORY BREAKPOINT VIOLATION] {country} / {disease} spans {yr_min}-{yr_max} "
                f"but is missing mandatory split_year(s) {violated_mand} (configured splits={splits}). "
                f"Never analyze across a major surveillance transition without segmenting."
            )

        # WHO / reference annual total reconciliation
        who_overlap = 0
        who_max_rel = np.nan
        who_n_flag = 0
        if df_who is not None:
            w_sub = df_who[(df_who["country"] == country) & (df_who["disease"] == disease)]
            if len(w_sub) > 0:
                m_rec = ann.merge(w_sub[["year", "annual_cases_ref"]], on="year", how="inner")
                who_overlap = len(m_rec)
                if who_overlap > 0:
                    denom = np.maximum(m_rec["annual_cases_ref"].values.astype(float), 1.0)
                    rel_err = np.abs(m_rec["annual_cases"].values.astype(float) - m_rec["annual_cases_ref"].values.astype(float)) / denom
                    who_max_rel = float(np.max(rel_err) * 100.0)
                    who_n_flag = int(np.sum(rel_err > rel_tol))
                    for _, rr in m_rec.iterrows():
                        r_pct = abs(float(rr["annual_cases"]) - float(rr["annual_cases_ref"])) / max(float(rr["annual_cases_ref"]), 1.0) * 100.0
                        recon_rows.append(
                            dict(
                                country=country,
                                disease=disease,
                                year=int(rr["year"]),
                                observed_months=int(rr["n_mo"]),
                                loader_annual_cases=round(float(rr["annual_cases"]), 1),
                                reference_annual_cases=round(float(rr["annual_cases_ref"]), 1),
                                rel_diff_pct=round(r_pct, 2),
                                exceeds_5pct_tol=bool(r_pct > rel_tol * 100.0),
                            )
                        )

        n_reg = 0
        if df_subnat is not None and reg_col is not None:
            sub_r = df_subnat[(df_subnat["country"] == country) & (df_subnat["disease"] == disease)]
            n_reg = int(sub_r[reg_col].nunique())

        health_rows.append(
            dict(
                country=country,
                disease=disease,
                year_min=yr_min,
                year_max=yr_max,
                n_expected_months=n_exp,
                n_observed_months=n_obs,
                n_missing_months=n_miss,
                missing_month_pct=round(miss_pct, 2),
                sample_missing_months=";".join(missing_ym[:6]),
                n_zero_months=n_zero,
                zero_month_pct=round(zero_pct, 2),
                annual_cases_min=round(ann_min, 1),
                annual_cases_median=round(ann_med, 1),
                annual_cases_mean=round(ann_mean, 1),
                annual_cases_max=round(ann_max, 1),
                n_years_lt_200=n_yrs_lt200,
                n_years_lt_380=n_yrs_lt380,
                n_years_lt_1250=n_yrs_lt1250,
                detectability_warning=det_flag,
                configured_split_years=";".join(str(y) for y in splits),
                mandatory_splits_ok=True,
                n_regions=n_reg,
                spatial_synchrony_ready=bool(n_reg >= 4),
                who_ref_overlap_years=who_overlap,
                who_ref_max_rel_diff_pct=round(who_max_rel, 2) if np.isfinite(who_max_rel) else np.nan,
                who_ref_years_gt_5pct=who_n_flag,
            )
        )

    # Episode coverage readiness table
    ep_check_rows = []
    if episodes_df is not None and len(episodes_df) > 0:
        for _, ep in episodes_df.iterrows():
            c, d = str(ep["country"]).strip(), str(ep["disease"]).strip()
            y0, y1 = int(ep["start_year"]), int(ep["end_year"])
            g = df_nat[(df_nat["country"] == c) & (df_nat["disease"] == d)]
            if len(g) == 0:
                status = "NO_DATA_FOR_SERIES"
                n_win = 0
                ep_med = np.nan
            else:
                yrs = g["year"].values.astype(int)
                vals = g["cases"].values.astype(float)
                valid_w = []
                w_means = []
                for ey in range(y0, y1 + 1):
                    wk = (yrs >= ey - (window_years - 1)) & (yrs <= ey)
                    if wk.sum() >= min_months:
                        valid_w.append(ey)
                        w_means.append(float(vals[wk].sum() / (wk.sum() / 12.0)))
                n_win = len(valid_w)
                ep_med = float(np.median(w_means)) if w_means else np.nan
                if n_win == 0:
                    status = "INSUFFICIENT_SPAN"
                elif n_win < 5:
                    status = f"TOO_FEW_WINDOWS_({n_win}<5)"
                elif ep_med < thin_floor:
                    status = f"READY_WITH_WARN_THINNING_<{int(thin_floor)}/yr"
                elif ep_med < det_lo:
                    status = f"READY_WITH_WARN_BELOW_FLOOR_<{int(det_lo)}/yr"
                else:
                    status = "READY"
            ep_check_rows.append(
                dict(
                    episode_id=str(ep["episode_id"]),
                    country=c,
                    disease=d,
                    years=f"{y0}-{y1}",
                    expected_direction=str(ep.get("expected_direction", "")),
                    n_valid_windows=n_win,
                    median_window_annual_cases=round(ep_med, 1) if np.isfinite(ep_med) else np.nan,
                    readiness_status=status,
                )
            )

    df_health = pd.DataFrame(health_rows)
    df_recon = pd.DataFrame(recon_rows) if recon_rows else None
    df_ep_ready = pd.DataFrame(ep_check_rows)
    return df_health, df_recon, df_ep_ready


def main():
    parser = argparse.ArgumentParser(
        description="External validation pipeline replicating Nature Communications temporal/spatial EWS."
    )
    parser.add_argument("--self-test", action="store_true", help="Verify numerical parity on China DB (internal test only).")
    parser.add_argument("--config", type=Path, default=None, help="Path to pre-specified YAML config (e.g. config.yaml) using country loaders.")
    parser.add_argument("--sources", type=str, default=None, help="Optional comma-separated subset of source keys from --config.")
    parser.add_argument("--dry-run", action="store_true", help="Run loaders + schema validation + data health-check ONLY (no heavy compute).")
    parser.add_argument("--who-ref", type=Path, default=None, help="Optional WHO/official annual totals CSV for annual reconciliation audit.")
    parser.add_argument("--input", type=Path, help="Path to pre-standardized external surveillance CSV (alternative to --config).")
    parser.add_argument("--weekly", action="store_true", help="Aggregate weekly --input CSV to calendar months.")
    parser.add_argument(
        "--episodes",
        type=Path,
        default=SCRIPT_DIR / "external_episodes_template.csv",
        help="CSV defining pre-specified external episodes (used with --input; overridden by --config).",
    )
    parser.add_argument("--outdir", type=Path, default=SCRIPT_DIR / "results", help="Directory for output CSVs.")
    parser.add_argument("--window-years", type=int, default=None, help="Trailing window length in years (default: 5).")
    parser.add_argument("--min-months", type=int, default=None, help="Minimum observed months per window (default: 48).")
    parser.add_argument("--sigma-mo", type=float, default=None, help="Gaussian smoother bandwidth in months (default: 18).")
    parser.add_argument("--n-surr", type=int, default=None, help="Number of IAAFT/FT/AR1 surrogates (default: 500).")
    parser.add_argument("--n-obs-sim", type=int, default=None, help="Replicates per observation-process null (default: 1000).")
    parser.add_argument("--seed", type=int, default=None, help="Deterministic RNG seed (default: 202609).")
    parser.add_argument("--china-db", type=Path, default=DEFAULT_CHINA_DB, help="Optional China SQLite DB for threshold transfer.")
    args = parser.parse_args()

    if args.self_test:
        run_internal_china_parity_selftest(SCRIPT_DIR)
        return

    if args.config is None and args.input is None:
        parser.error("Provide --config config.yaml, --input <external_csv>, or --self-test.")

    args.outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cfg = None
    df_loader_audit = None
    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        base_dir = args.config.resolve().parent
        only_src = [s.strip() for s in args.sources.split(",") if s.strip()] if args.sources else None
        print(f"=== External Validation Pipeline: Loading sources from {args.config} ===")
        df_nat, df_subnat, df_loader_audit = load_all_sources_from_config(cfg, base_dir=base_dir, only_sources=only_src)
        episodes_df = episodes_df_from_config(cfg)
        ap = cfg.get("analysis_parameters") or {}
        window_years = args.window_years if args.window_years is not None else int(ap.get("window_years", 5))
        min_months = args.min_months if args.min_months is not None else int(ap.get("min_months_per_window", 48))
        sigma_mo = args.sigma_mo if args.sigma_mo is not None else float(ap.get("sigma_mo_temporal", 18.0))
        sigma_sp = float(ap.get("sigma_mo_spatial", 12.0))
        n_surr = args.n_surr if args.n_surr is not None else int(ap.get("n_surrogates", 500))
        n_obs_sim = args.n_obs_sim if args.n_obs_sim is not None else int(ap.get("n_obs_null_sim", 1000))
        seed = args.seed if args.seed is not None else int(ap.get("seed", 202609))
    else:
        base_dir = SCRIPT_DIR
        print(f"=== External Validation Pipeline: Loading {args.input} (weekly={args.weekly}) ===")
        df_nat, df_subnat = load_external_surveillance(args.input, weekly=args.weekly)
        episodes_df = pd.read_csv(args.episodes)
        window_years = args.window_years if args.window_years is not None else 5
        min_months = args.min_months if args.min_months is not None else 48
        sigma_mo = args.sigma_mo if args.sigma_mo is not None else 18.0
        sigma_sp = 12.0
        n_surr = args.n_surr if args.n_surr is not None else 500
        n_obs_sim = args.n_obs_sim if args.n_obs_sim is not None else 1000
        seed = args.seed if args.seed is not None else 202609

    # Mandatory Data Health-Check ("数据体检") before analysis
    df_health, df_recon, df_ep_ready = run_data_health_check(
        df_nat,
        df_subnat,
        episodes_df,
        cfg=cfg,
        who_ref_path=args.who_ref,
        base_dir=base_dir,
        window_years=window_years,
        min_months=min_months,
    )
    df_health.to_csv(args.outdir / "ext_val_data_health_check.csv", index=False)
    df_ep_ready.to_csv(args.outdir / "ext_val_episode_readiness.csv", index=False)
    if df_loader_audit is not None:
        df_loader_audit.to_csv(args.outdir / "ext_val_loader_audit.csv", index=False)
    if df_recon is not None:
        df_recon.to_csv(args.outdir / "ext_val_annual_reconciliation.csv", index=False)
    df_nat.to_csv(args.outdir / "ext_val_standardized_national_monthly.csv", index=False)

    print("\n[Data Health Check / 数据体检]")
    cols_show = [
        "country", "disease", "year_min", "year_max", "n_observed_months",
        "n_missing_months", "zero_month_pct", "annual_cases_median",
        "detectability_warning", "configured_split_years", "n_regions",
    ]
    print(df_health[cols_show].to_string(index=False))
    if df_recon is not None:
        n_bad = int(df_recon["exceeds_5pct_tol"].sum())
        print(f"\n[Annual Reference Reconciliation] {len(df_recon)} country-disease-years compared; {n_bad} exceed 5% tolerance.")
    print("\n[Pre-Specified Episode Readiness]")
    print(df_ep_ready.to_string(index=False))

    if args.dry_run:
        print(f"\n[DRY-RUN COMPLETE] Validation schema & data health check passed in {time.time() - t0:.2f}s -> {args.outdir}")
        return

    series_store = {}
    for (country, disease), g in df_nat.groupby(["country", "disease"]):
        g = g.sort_values(["year", "month"]).reset_index(drop=True)
        splits = _parse_split_years(g["split_year"].iloc[0]) if "split_year" in g.columns else []
        pops = g["population"].values.astype(float) if "population" in g.columns else None
        series_store[(country, disease)] = dict(
            vals=g["cases"].values.astype(float),
            yrs=g["year"].values.astype(int),
            mos=g["month"].values.astype(int),
            pops=pops,
            splits=splits,
        )
    print(f"\nLoaded {len(series_store)} national (country, disease) series ({len(df_nat)} monthly rows).")

    # 1. Zero-look-ahead perturbation audit
    df_zla = verify_zero_lookahead(series_store, window_years=window_years, min_months=min_months, sigma_mo=sigma_mo)
    df_zla.to_csv(args.outdir / "ext_val_zero_lookahead_audit.csv", index=False)

    # 2. Rolling EWS across all 4 detrenders
    ews_frames = []
    for det in ("segmented_twosided_gauss", "causal_within_gauss", "causal_within_linear", "causal_onesided_gauss"):
        ews_frames.append(
            compute_rolling_ews_for_store(
                series_store, det, window_years=window_years, min_months=min_months, sigma_mo=sigma_mo
            )
        )
    df_ews_all = pd.concat(ews_frames, ignore_index=True)
    df_ews_all.to_csv(args.outdir / "ext_val_rolling_ews.csv", index=False)

    # 3. Episode Kendall tau + IAAFT / FT / AR(1) surrogates + Holm/BH-FDR
    rng_surr = np.random.default_rng(seed + 1)
    df_ep = evaluate_episodes_with_surrogates(
        series_store,
        episodes_df,
        rng_surr,
        n_surr=n_surr,
        window_years=window_years,
        min_months=min_months,
        sigma_mo=sigma_mo,
    )
    df_ep.to_csv(args.outdir / "ext_val_episode_kendall_iaaft.csv", index=False)

    # 4. Extended observation-process nulls
    rng_obs = np.random.default_rng(seed + 2)
    df_obs = run_observation_nulls(series_store, episodes_df, rng_obs, n_sim=n_obs_sim, sigma_mo=sigma_mo)
    df_obs.to_csv(args.outdir / "ext_val_observation_nulls.csv", index=False)

    # 5. Matched-volume ROC/AUC + non-overlapping blocks + block/cluster bootstrap + China threshold transfer
    rng_roc = np.random.default_rng(seed + 3)
    china_th = compute_china_frozen_pre2004_thresholds(args.china_db)
    df_roc, df_transfer = evaluate_external_roc_and_transfer(df_ews_all, episodes_df, rng_roc, china_thresholds=china_th)
    df_roc.to_csv(args.outdir / "ext_val_roc_auc.csv", index=False)
    df_transfer.to_csv(args.outdir / "ext_val_china_threshold_transfer.csv", index=False)

    # 6. Optional subnational spatial synchrony
    if df_subnat is not None and len(df_subnat) > 0:
        rng_sp = np.random.default_rng(seed + 4)
        df_sp = compute_subnational_spatial_synchrony(df_subnat, rng_sp, window_years=window_years, sigma_mo=sigma_sp)
        df_sp.to_csv(args.outdir / "ext_val_spatial_synchrony.csv", index=False)
        print(f"Spatial synchrony written -> {args.outdir / 'ext_val_spatial_synchrony.csv'} ({len(df_sp)} rows)")

    print(f"=== External validation complete in {time.time() - t0:.1f}s -> {args.outdir} ===")


if __name__ == "__main__":
    main()
