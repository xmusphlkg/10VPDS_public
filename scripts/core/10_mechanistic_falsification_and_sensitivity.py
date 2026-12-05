"""
Module 10: Mechanistic Theory Verification, Non-Critical Falsification Stress Tests,
and 2025-2035 Policy Parameter & Demographic Sensitivity Suite

Implements three rigorous revision analyses for the Nature Communications manuscript:
  1. Subcritical Analytical Approximation Verification (ct10_subcritical_theory_accuracy.csv):
     - Audits 04_unified_bifurcation_theory.py (where R_eff >= 1 used an ad-hoc 0.25 factor
       and biweekly discrete-time p_rec = 1 - exp(-gamma*dt) inflated discrete-time R_eff
       by gamma*dt / (1 - exp(-gamma*dt)) = 1.421x in M1-M3).
     - Derives and numerically benchmarks three analytical subcritical (R_eff < 1) curves:
       (a) Point-sampled OU approximation: rho_point(Delta) = exp(-kappa * Delta), kappa = gamma*(1 - R_eff).
       (b) Exact time-aggregated (integrated) OU prevalence autocorrelation:
           rho_agg(Delta) = (1 - exp(-kappa*Delta))^2 / (2 * (kappa*Delta - 1 + exp(-kappa*Delta))).
       (c) Exact time-aggregated linear birth-death / Hawkes incidence autocorrelation (accounting for
           demographic Poisson shot noise in binned monthly new cases):
           rho_hawkes_inc(Delta) = [0.5 * w * (1 - exp(-kappa*Delta))^2] / [kappa*Delta - w * (1 - exp(-kappa*Delta))],
           where w = R_eff * (2 - R_eff), which vanishes at R_eff -> 0+ and converges to rho_agg -> 1 as R_eff -> 1-.
     - Benchmarks against existing ct7_multimodel_structural_invariance.csv (M1-M4), exact continuous-limit
       SIR vs Erlang-2 SEIR / 10-day-latent SEIR simulations, and discrete-step-calibrated M1-M4 models.

  2. Two Mechanistic Falsification / Specificity Stress Tests:
     - Test 1 (ct10_falsification_false_positive.csv): Non-critical false-positive confounders at
       strictly fixed subcritical R_eff = 0.50 in the 31-province M1 metapopulation (n_ens = 24),
       testing seasonal amplitude (static & 10-yr ramp), shared environmental red-noise persistence
       (phi in {0.0, 0.50, 0.75, 0.90}), reporting delay convolution (0, 0.5, 1.0, 2.0 months;
       both administrative backlog convolution and individual stochastic multinomial delay), and
       gradual reporting probability expansion (0.15 -> 0.30 and 0.15 -> 0.60 over 10 yrs).
     - Test 2 (ct10_falsification_detectability_floor.csv): False-negative / detectability floor
       stress test sweeping R_eff in {0.30, 0.50, 0.70, 0.85, 0.95, 0.98} across reporting
       probability p_rep in {0.01, 0.03, 0.10, 0.30, 1.00}, Binomial vs NegBin (k = 20, 5, 2)
       observation overdispersion, and exponential SIR vs Erlang-2 SEIR (gamma = 18/yr).

  3. 2025-2035 Policy Parameter & Demographic Sensitivity Analyses:
     - Pertussis (ct10_policy_sensitivity_pertussis.csv; M1, M2, M3 + LOP ensemble, n_ens = 32):
       UN WPP 2024 fertility variants (Low, Medium, High), aP immunity waning (-30%, Baseline, +30%),
       booster uptake/efficacy multiplier (0.75x, 1.0x, 1.15x capped <= 0.98), hypothetical next-gen
       target-product-profile (TPP) waning (Moderate 0.05/yr vs Baseline 0.015/yr), plus pessimistic
       and optimistic multi-way scenario bundles.
     - Measles & Rubella (ct10_policy_sensitivity_measles.csv; M1, M2, M4 + LOP ensemble, n_ens = 40):
       UN WPP 2024 fertility variants (Low, Medium, High), external importation (0.5x, 1.0x, 2.0x),
       routine MCV coverage shift (-1.5%, Baseline, +1.5%), catch-up budget (10%, 15%, 20%, 30%),
       plus adverse and favorable multi-way scenario bundles.
"""

from __future__ import annotations

import os
import sqlite3
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
CONTACT_CSV = ROOT / "data/external/contact_matrix/china_contact_matrix_prem2021.csv"
WPP_DEMO_CSV = ROOT / "data/external/wpp_age/china_wpp2024_demographic_1950_2050.csv"
WPP_AGE_CSV = ROOT / "data/external/wpp_age/china_wpp2024_pop_surveillance_age_1950_2050.csv"
OUT_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = min(16, max(1, os.cpu_count() or 4))


# =============================================================================
# SHARED UTILITIES & EMPIRICAL SUBSTRATE LOADER
# =============================================================================
def gaussian_detrend_1d(y_log: np.ndarray, mos: np.ndarray, sigma_mo: float = 18.0) -> np.ndarray:
    tr = ndimage.gaussian_filter1d(y_log, sigma=sigma_mo, mode="nearest")
    res = y_log - tr
    for mo in range(1, 13):
        mk = mos == mo
        if mk.sum() >= 2:
            res[mk] -= np.mean(res[mk])
    return res


def compute_ar1_metrics(mo_counts: np.ndarray, mos: np.ndarray, sigma_mo: float = 18.0) -> tuple[float, float, float, float]:
    """Return (pearson_raw, spearman_raw, pearson_det, spearman_det) for a monthly series."""
    y = mo_counts.astype(float)
    if np.sum(y) < 12 or np.std(y) < 1e-10:
        return np.nan, np.nan, np.nan, np.nan
    pr = float(np.corrcoef(y[:-1], y[1:])[0, 1])
    sr = float(stats.spearmanr(y[:-1], y[1:])[0])
    r = gaussian_detrend_1d(np.log1p(y), mos, sigma_mo=sigma_mo)
    if np.std(r) < 1e-10:
        return pr, sr, np.nan, np.nan
    pd_val = float(np.corrcoef(r[:-1], r[1:])[0, 1])
    sd_val = float(stats.spearmanr(r[:-1], r[1:])[0])
    return pr, sr, pd_val, sd_val


def analytical_subcritical_ar1(reff: np.ndarray | float, gamma: float = 18.0, delta: float = 1.0 / 12.0):
    """
    Analytical lag-1 autocorrelation formulas strictly for subcritical R_eff < 1:
      - rho_point:      exp(-kappa * delta), kappa = gamma * (1 - R_eff)
      - rho_agg:        (1 - exp(-u))^2 / (2 * (u - 1 + exp(-u))), u = kappa * delta
      - rho_hawkes_inc: [0.5 * w * (1 - exp(-u))^2] / [u - w * (1 - exp(-u))], w = R_eff * (2 - R_eff)
    """
    rf = np.asarray(reff, dtype=float)
    kappa = gamma * (1.0 - rf)
    u = kappa * delta
    exp_neg_u = np.exp(-u)
    one_minus = 1.0 - exp_neg_u

    rho_point = exp_neg_u
    rho_agg = np.where(u > 1e-9, (one_minus ** 2) / (2.0 * (u - one_minus)), 1.0)
    w = rf * (2.0 - rf)
    denom_h = u - w * one_minus
    rho_hawkes_inc = np.where(u > 1e-9, (0.5 * w * (one_minus ** 2)) / np.maximum(denom_h, 1e-15), 1.0)
    return kappa, rho_point, rho_agg, rho_hawkes_inc


def roc_auc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    p = np.asarray(pos, dtype=float)
    n = np.asarray(neg, dtype=float)
    p = p[np.isfinite(p)]
    n = n[np.isfinite(n)]
    if len(p) == 0 or len(n) == 0:
        return np.nan
    u, _ = stats.mannwhitneyu(p, n, alternative="greater")
    return float(u / (len(p) * len(n)))


def roc_auc_bootstrap_ci(pos: np.ndarray, neg: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float, float]:
    p = np.asarray(pos, dtype=float)
    n = np.asarray(neg, dtype=float)
    p = p[np.isfinite(p)]
    n = n[np.isfinite(n)]
    auc = roc_auc_mw(p, n)
    if not np.isfinite(auc):
        return np.nan, np.nan, np.nan
    # Fast vectorized rank-based bootstrap via pairwise comparison matrix
    # M[i, j] = 1.0 if p[i] > n[j], 0.5 if tie, 0.0 else
    M = (p[:, None] > n[None, :]).astype(float) + 0.5 * (p[:, None] == n[None, :]).astype(float)
    pi = rng.integers(0, len(p), size=(n_boot, len(p)))
    ni = rng.integers(0, len(n), size=(n_boot, len(n)))
    # Compute mean(M[pi[b]][:, ni[b]]) efficiently in chunks
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        boots[b] = M[np.ix_(pi[b], ni[b])].mean()
    return auc, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def load_empirical_substrates() -> dict:
    """Load 31-province OD network, Prem 2021 16-age contact matrix, and UN WPP 2024 (Low/Medium/High)."""
    conn = sqlite3.connect(DB_PATH)
    df_prov = pd.read_sql_query(
        "SELECT adcode, location, population_latitude_2010 AS lat, population_longitude_2010 AS lon "
        "FROM dim_province WHERE scope='province' ORDER BY adcode",
        conn,
    ).set_index("adcode")
    adcodes = list(df_prov.index)
    idx_map = {a: i for i, a in enumerate(adcodes)}
    n_p = len(adcodes)

    df_pop = pd.read_sql_query(
        "SELECT adcode, population_year_end_persons, urban_share_pct FROM cov_province_year WHERE year = 2020",
        conn,
    ).set_index("adcode").loc[adcodes]

    df_od = pd.read_sql_query(
        "SELECT hukou_adcode, residence_adcode, persons FROM mobility_census_od "
        "WHERE year = 2020 AND structural_diagonal = 0",
        conn,
    )
    M = np.zeros((n_p, n_p), dtype=float)
    for _, row in df_od.iterrows():
        if row["hukou_adcode"] in idx_map and row["residence_adcode"] in idx_map:
            i, j = idx_map[row["hukou_adcode"]], idx_map[row["residence_adcode"]]
            M[i, j] += float(row["persons"])
            M[j, i] += float(row["persons"])
    W = np.divide(M, np.maximum(M.sum(axis=1, keepdims=True), 1.0))
    inflow_share = M.sum(axis=0) / max(M.sum(), 1.0)

    df_ox = pd.read_sql_query(
        "SELECT adcode, year, month, stringency_mean FROM cov_province_month WHERE year BETWEEN 2020 AND 2022",
        conn,
    )
    df_ox["m_idx"] = (df_ox["year"] - 2020) * 12 + (df_ox["month"] - 1)
    u_monthly = (
        df_ox.pivot(index="m_idx", columns="adcode", values="stringency_mean")
        .reindex(columns=adcodes)
        .fillna(50.0)
        .values
        / 100.0
    )
    conn.close()

    # Prem et al. (2021) China 16x16 contact matrix
    df_c = pd.read_csv(CONTACT_CSV)
    df_c = df_c[(df_c["setting"] == "overall") & (df_c["location_contact"] == "all")].copy()
    C_raw = (
        df_c.pivot(index="age_contactor_order", columns="age_contactee_order", values="mean_contacts")
        .sort_index(axis=0)
        .sort_index(axis=1)
        .values
    )
    assert C_raw.shape == (16, 16)

    # UN WPP 2024 demographic CBR trajectories (1950-2035) across Low, Medium, High, Constant fertility
    # Historical estimates 1950-2023 come from Medium; 2024-2035 diverge by variant!
    df_demo = pd.read_csv(WPP_DEMO_CSV)
    med_hist = (
        df_demo[(df_demo["variant"] == "Medium") & (df_demo["year"].between(1950, 2023))]
        .sort_values("year")
        .set_index("year")["cbr_per_1000"]
        .values.astype(float)
        / 1000.0
    )
    cbr_variants = {}
    for var in ["Low", "Medium", "High", "Constant fertility"]:
        proj = (
            df_demo[(df_demo["variant"] == var) & (df_demo["year"].between(2024, 2035))]
            .sort_values("year")
            .set_index("year")["cbr_per_1000"]
            .values.astype(float)
            / 1000.0
        )
        full_cbr = np.concatenate([med_hist, proj])
        assert len(full_cbr) == 86, f"Expected 86 years (1950-2035) for {var}, got {len(full_cbr)}"
        cbr_variants[var] = full_cbr

    # Age population shares (2020, 2025) from UN WPP 2024
    df_age = pd.read_csv(WPP_AGE_CSV)
    df_age = df_age[(df_age["variant"] == "Medium") & (~df_age["is_age_total"]) & (df_age["year"].isin([2020, 2025]))].copy()

    def to_prem_band(ag):
        if ag in ["0", "1", "2", "3", "4"]:
            return 0
        if ag in ["5", "6", "7", "8", "9"]:
            return 1
        mapping = {
            "10-14": 2, "15-19": 3, "20-24": 4, "25-29": 5, "30-34": 6, "35-39": 7,
            "40-44": 8, "45-49": 9, "50-54": 10, "55-59": 11, "60-64": 12, "65-69": 13,
            "70-74": 14, "75-79": 15, "80-84": 15, "85+": 15, "75+": 15, "80+": 15,
        }
        return mapping.get(str(ag), 15)

    df_age["band"] = df_age["age_group"].apply(to_prem_band)
    age_pop_by_yr = {}
    for yr in [2020, 2025]:
        g = df_age[df_age["year"] == yr].groupby("band")["pop_total_persons"].sum().reindex(range(16)).values.astype(float)
        age_pop_by_yr[yr] = g / g.sum()

    w2020 = age_pop_by_yr[2020]
    C_bal = np.zeros_like(C_raw)
    for a in range(16):
        for b in range(16):
            C_bal[a, b] = 0.5 * (C_raw[a, b] + C_raw[b, a] * (w2020[b] / max(w2020[a], 1e-9)))
    eig_C = float(np.max(np.abs(np.linalg.eigvals(C_bal))))

    return dict(
        adcodes=adcodes,
        N_prov=df_pop["population_year_end_persons"].values.astype(float),
        urb_z=(df_pop["urban_share_pct"].values - df_pop["urban_share_pct"].mean()) / df_pop["urban_share_pct"].std(),
        W=W,
        inflow_share=inflow_share,
        u_monthly=u_monthly,
        C_prem=C_bal,
        eig_C=eig_C,
        cbr_variants=cbr_variants,
        age_shares=age_pop_by_yr,
    )


# =============================================================================
# TASK 1: RIGOROUS SUBCRITICAL ANALYTICAL APPROXIMATION VERIFICATION
# =============================================================================
def _task1_worker(args):
    """Simulate exact continuous-limit SIR/SEIR and discrete-step-calibrated M1-M4 at one R_eff."""
    sub, rf, idx = args
    rng = np.random.default_rng(101000 + idx * 17)
    gamma = 18.0
    mos_obs = np.tile(np.arange(1, 13), 8)  # 8-yr observation = 96 months after 4-yr burn-in
    out_rows = []

    def summarize(source, model, mat_obs):
        prs, srs, pds, sds = [], [], [], []
        for e in range(mat_obs.shape[0]):
            pr, sr, pd_v, sd_v = compute_ar1_metrics(mat_obs[e], mos_obs, sigma_mo=18.0)
            if np.isfinite(pr):
                prs.append(pr)
            if np.isfinite(sr):
                srs.append(sr)
            if np.isfinite(pd_v):
                pds.append(pd_v)
            if np.isfinite(sd_v):
                sds.append(sd_v)
        kap, r_pt, r_agg, r_hwk = analytical_subcritical_ar1(rf, gamma=gamma, delta=1.0 / 12.0)
        return dict(
            source=source,
            model=model,
            reff=round(float(rf), 3),
            kappa_yr=round(float(kap), 4),
            rho_point=round(float(r_pt), 4),
            rho_agg=round(float(r_agg), 4),
            rho_hawkes_inc=round(float(r_hwk), 4),
            ar1_pearson_raw_med=round(float(np.median(prs)), 4) if prs else np.nan,
            ar1_spearman_raw_med=round(float(np.median(srs)), 4) if srs else np.nan,
            ar1_pearson_det_med=round(float(np.median(pds)), 4) if pds else np.nan,
            ar1_spearman_det_med=round(float(np.median(sds)), 4) if sds else np.nan,
            ar1_spearman_det_lo=round(float(np.percentile(sds, 10)), 4) if sds else np.nan,
            ar1_spearman_det_hi=round(float(np.percentile(sds, 90)), 4) if sds else np.nan,
        )

    # -------------------------------------------------------------------------
    # A. Exact continuous-limit (dt = 1/360 yr, 30 substeps/mo) benchmarks
    # -------------------------------------------------------------------------
    n_ens_ex = 48
    dt_ex = 1.0 / 360.0
    n_steps_ex = 12 * 360
    p_rec_ex = 1.0 - np.exp(-gamma * dt_ex)
    g_disc_ex = p_rec_ex / dt_ex
    iota_ex = 600.0  # immigration sparks/yr

    # A1 & A2: Linear birth-death SIR -> integrated prevalence AND binned monthly incidence
    I = np.full(n_ens_ex, max(5, int(iota_ex / (gamma * max(1.0 - rf, 0.02)))), dtype=np.int64)
    mo_sir_inc = np.zeros((n_ens_ex, 12 * 12), dtype=np.int64)
    mo_sir_prev = np.zeros((n_ens_ex, 12 * 12), dtype=float)
    for step in range(n_steps_ex):
        lam = rf * g_disc_ex * I + iota_ex
        new_i = rng.poisson(np.maximum(lam * dt_ex, 0.0))
        rec = rng.binomial(I, p_rec_ex)
        I = I + new_i - rec
        mo_idx = step // 30
        mo_sir_inc[:, mo_idx] += new_i
        mo_sir_prev[:, mo_idx] += I * dt_ex
    out_rows.append(summarize("exact_continuous_benchmark", "SIR_Prevalence_Integrated", mo_sir_prev[:, 48:]))
    out_rows.append(summarize("exact_continuous_benchmark", "SIR_Incidence_Exp", mo_sir_inc[:, 48:]))

    # A3: Erlang-2 SEIR with matched mean generation time 1/gamma (E rate = 2*gamma, I rate = 2*gamma)
    rate_e2 = 2.0 * gamma
    p_e2 = 1.0 - np.exp(-rate_e2 * dt_ex)
    r_disc_e2 = p_e2 / dt_ex
    E2 = np.full(n_ens_ex, max(5, int(iota_ex / (rate_e2 * max(1.0 - rf, 0.02)))), dtype=np.int64)
    I2 = np.full(n_ens_ex, max(5, int(iota_ex / (rate_e2 * max(1.0 - rf, 0.02)))), dtype=np.int64)
    mo_seir_e2 = np.zeros((n_ens_ex, 12 * 12), dtype=np.int64)
    for step in range(n_steps_ex):
        lam = rf * r_disc_e2 * I2 + iota_ex
        new_e = rng.poisson(np.maximum(lam * dt_ex, 0.0))
        new_i = rng.binomial(E2, p_e2)
        rec = rng.binomial(I2, p_e2)
        E2 = E2 + new_e - new_i
        I2 = I2 + new_i - rec
        mo_seir_e2[:, step // 30] += new_i
    out_rows.append(summarize("exact_continuous_benchmark", "SEIR_Incidence_Erlang2_MatchedMean", mo_seir_e2[:, 48:]))

    # A4: SEIR with 10-day latent period (sigma = 36/yr) + 20-day infectious period (gamma = 18/yr), matching M2
    p_lat = 1.0 - np.exp(-36.0 * dt_ex)
    E3 = np.full(n_ens_ex, max(5, int(iota_ex / (36.0 * max(1.0 - rf, 0.02)))), dtype=np.int64)
    I3 = np.full(n_ens_ex, max(5, int(iota_ex / (gamma * max(1.0 - rf, 0.02)))), dtype=np.int64)
    mo_seir_10d = np.zeros((n_ens_ex, 12 * 12), dtype=np.int64)
    for step in range(n_steps_ex):
        lam = rf * g_disc_ex * I3 + iota_ex
        new_e = rng.poisson(np.maximum(lam * dt_ex, 0.0))
        new_i = rng.binomial(E3, p_lat)
        rec = rng.binomial(I3, p_rec_ex)
        E3 = E3 + new_e - new_i
        I3 = I3 + new_i - rec
        mo_seir_10d[:, step // 30] += new_i
    out_rows.append(summarize("exact_continuous_benchmark", "SEIR_Incidence_Latent10d", mo_seir_10d[:, 48:]))

    # -------------------------------------------------------------------------
    # B. Discrete-step-calibrated M1-M4 (fixing gamma_disc = p_rec / dt on biweekly step!)
    # -------------------------------------------------------------------------
    dt = 1.0 / 24.0
    p_rec = 1.0 - np.exp(-gamma * dt)
    gamma_disc = p_rec / dt
    n_ens_m = 32

    # M1: 31-Province Spatial Metapopulation (exact discrete-time R_eff = rf!)
    W = sub["W"]
    N_p = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    n_p = 31
    R0_int = 4.0
    s_cap = min(0.95, rf / R0_int)
    S1 = np.tile(np.round(N_p * s_cap).astype(np.int64), (n_ens_m, 1))
    I1 = np.full((n_ens_m, n_p), 15, dtype=np.int64)
    eps_sh = np.zeros((n_ens_m, 1))
    eps_loc = np.zeros((n_ens_m, n_p))
    mo_m1 = np.zeros((n_ens_m, 12 * 12), dtype=np.int64)
    for step in range(12 * 24):
        yr_f = step * dt
        eps_sh = 0.35 * eps_sh + np.sqrt(1.0 - 0.35 ** 2) * 0.10 * rng.standard_normal((n_ens_m, 1))
        eps_loc = 0.35 * eps_loc + np.sqrt(1.0 - 0.35 ** 2) * 0.12 * rng.standard_normal((n_ens_m, n_p))
        seas = 1.0 + 0.15 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        prev_loc = I1 / N_p[None, :]
        prev_eff = 0.97 * prev_loc + 0.03 * (prev_loc @ W.T)
        beta_eff = R0_int * gamma_disc * seas * np.exp(np.clip(eps_sh + eps_loc, -0.6, 0.6))
        lam = beta_eff * prev_eff + (150.0 / N_p[None, :])
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
        new_inf = rng.binomial(S1, np.clip(p_inf, 0.0, 1.0))
        I1 = np.maximum(0, I1 + new_inf - rng.binomial(I1, p_rec))
        mo_m1[:, step // 2] += new_inf.sum(axis=1)
    out_rows.append(summarize("calibrated_multimodel", "M1_Spatial_Metapop", mo_m1[:, 48:]))

    # M2: 16-Age-Group Contact SEIRV (Prem 2021, calibrated gamma_disc)
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    N_age = np.maximum(np.round(sub["age_shares"][2020] * 4.0e7), 100000.0)
    p_e2i = 1.0 - np.exp(-36.0 * dt)
    s_cap2 = 0.25
    beta_scale = (rf * gamma_disc) / (s_cap2 * eig_C)
    S2 = np.tile(np.round(N_age * s_cap2).astype(np.int64), (n_ens_m, 1))
    E_m2 = np.full((n_ens_m, 16), 8, dtype=np.int64)
    I_m2 = np.full((n_ens_m, 16), 12, dtype=np.int64)
    eps2 = np.zeros((n_ens_m, 1))
    mo_m2 = np.zeros((n_ens_m, 12 * 12), dtype=np.int64)
    for step in range(12 * 24):
        yr_f = step * dt
        eps2 = 0.35 * eps2 + np.sqrt(1.0 - 0.35 ** 2) * 0.12 * rng.standard_normal((n_ens_m, 1))
        seas = 1.0 + 0.14 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        prev_b = I_m2 / N_age[None, :]
        foi = beta_scale * seas * np.exp(np.clip(eps2, -0.5, 0.5)) * (prev_b @ C_prem.T) + 60.0 / N_age[None, :]
        p_inf = 1.0 - np.exp(-np.maximum(foi, 0.0) * dt)
        new_e = rng.binomial(S2, np.clip(p_inf, 0.0, 1.0))
        new_i = rng.binomial(E_m2, p_e2i)
        rec = rng.binomial(I_m2, p_rec)
        E_m2 = np.maximum(0, E_m2 + new_e - new_i)
        I_m2 = np.maximum(0, I_m2 + new_i - rec)
        mo_m2[:, step // 2] += new_i.sum(axis=1)
    out_rows.append(summarize("calibrated_multimodel", "M2_AgeContact_SEIRV", mo_m2[:, 48:]))

    # M3: Leaky-aP / Asymptomatic Carriage (clinical observations only, calibrated gamma_disc)
    N_tot = 4.0e7
    theta_A = 0.65
    rho_S = 0.25
    rho_A = 0.03
    s_frac = 0.08
    vl_frac = 0.28
    beta_m3 = (rf * gamma_disc) / (s_frac + theta_A * vl_frac)
    S3 = np.full(n_ens_m, int(N_tot * s_frac), dtype=np.int64)
    VL3 = np.full(n_ens_m, int(N_tot * vl_frac), dtype=np.int64)
    IS3 = np.full(n_ens_m, 40, dtype=np.int64)
    IA3 = np.full(n_ens_m, 100, dtype=np.int64)
    eps3 = np.zeros(n_ens_m)
    mo_m3 = np.zeros((n_ens_m, 12 * 12), dtype=np.int64)
    for step in range(12 * 24):
        yr_f = step * dt
        eps3 = 0.35 * eps3 + np.sqrt(1.0 - 0.35 ** 2) * 0.12 * rng.standard_normal(n_ens_m)
        seas = 1.0 + 0.14 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        lam = beta_m3 * seas * np.exp(np.clip(eps3, -0.5, 0.5)) * ((IS3 + theta_A * IA3) / N_tot) + 600.0 / N_tot
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
        new_is = rng.binomial(S3, np.clip(p_inf, 0.0, 1.0))
        new_ia = rng.binomial(VL3, np.clip(p_inf, 0.0, 1.0))
        IS3 = np.maximum(0, IS3 + new_is - rng.binomial(IS3, p_rec))
        IA3 = np.maximum(0, IA3 + new_ia - rng.binomial(IA3, p_rec))
        mo_m3[:, step // 2] += rng.binomial(new_is, rho_S) + rng.binomial(new_ia, rho_A)
    out_rows.append(summarize("calibrated_multimodel", "M3_LeakyAP_Asymptomatic", mo_m3[:, 48:]))

    # M4: NegBin Stochastic Renewal / Branching Process (k = 0.25 superspreading)
    k_disp = 0.25
    n_ens_m4 = 40
    inc_bw = np.zeros((n_ens_m4, 12 * 24), dtype=np.int64)
    inc_bw[:, 0] = 35
    inc_bw[:, 1] = 35
    eps4 = np.zeros(n_ens_m4)
    for step in range(2, 12 * 24):
        yr_f = step * dt
        eps4 = 0.35 * eps4 + np.sqrt(1.0 - 0.35 ** 2) * 0.10 * rng.standard_normal(n_ens_m4)
        seas = 1.0 + 0.12 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        parents = np.round(0.75 * inc_bw[:, step - 1] + 0.25 * inc_bw[:, step - 2]).astype(np.int64)
        r_step = np.clip(rf * seas * np.exp(np.clip(eps4, -0.4, 0.4)), 0.01, 1.03)
        sec = np.zeros(n_ens_m4, dtype=np.int64)
        nz = parents > 0
        if np.any(nz):
            lam_g = rng.gamma(parents[nz] * k_disp, r_step[nz] / k_disp)
            sec[nz] = rng.poisson(np.minimum(lam_g, 1e6))
        inc_bw[:, step] = sec + rng.poisson(18.0, size=n_ens_m4)
    mo_m4 = inc_bw.reshape(n_ens_m4, 12 * 12, 2).sum(axis=2)
    out_rows.append(summarize("calibrated_multimodel", "M4_NegBin_Branching", mo_m4[:, 48:]))

    return out_rows


def run_task1_subcritical_theory(sub: dict) -> pd.DataFrame:
    gamma = 18.0
    delta = 1.0 / 12.0

    # Verify analytical monotonicity & boundary properties strictly for R_eff < 1
    test_grid = np.linspace(0.01, 0.999, 200)
    _, pt_g, agg_g, hwk_g = analytical_subcritical_ar1(test_grid, gamma=gamma, delta=delta)
    assert np.all(np.diff(pt_g) > 0) and np.all(np.diff(agg_g) > 0) and np.all(np.diff(hwk_g) > 0)
    assert np.all((pt_g > 0) & (pt_g < agg_g) & (agg_g < 1.0))
    assert hwk_g[0] < 0.01 and hwk_g[-1] > 0.99 and agg_g[-1] > 0.99

    # 1. Pull existing ct7_multimodel_structural_invariance.csv strictly for R_eff in [0.10, 0.99]
    df_ct7 = pd.read_csv(OUT_DIR / "ct7_multimodel_structural_invariance.csv")
    df_ct7 = df_ct7[(df_ct7["reff"] >= 0.10 - 1e-6) & (df_ct7["reff"] <= 0.99 + 1e-6)].copy()
    reff_grid = np.sort(df_ct7["reff"].unique().astype(float))

    rows = []
    for _, r in df_ct7.iterrows():
        rf = float(r["reff"])
        kap, r_pt, r_agg, r_hwk = analytical_subcritical_ar1(rf, gamma=gamma, delta=delta)
        rows.append(
            dict(
                source="ct7_existing_table",
                model=str(r["model"]),
                reff=round(rf, 3),
                kappa_yr=round(float(kap), 4),
                rho_point=round(float(r_pt), 4),
                rho_agg=round(float(r_agg), 4),
                rho_hawkes_inc=round(float(r_hwk), 4),
                ar1_pearson_raw_med=np.nan,
                ar1_spearman_raw_med=np.nan,
                ar1_pearson_det_med=np.nan,
                ar1_spearman_det_med=round(float(r["ar1_med"]), 4),
                ar1_spearman_det_lo=round(float(r["ar1_lo"]), 4),
                ar1_spearman_det_hi=round(float(r["ar1_hi"]), 4),
            )
        )

    # 2. Run parallel exact continuous-limit & discrete-calibrated M1-M4 checks
    tasks = [(sub, float(rf), idx) for idx, rf in enumerate(reff_grid)]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for res_list in ex.map(_task1_worker, tasks):
            rows.extend(res_list)

    df = pd.DataFrame(rows).sort_values(["source", "model", "reff"]).reset_index(drop=True)

    # Attach exact per-(source, model) RMSE and Spearman rank correlation summaries
    summary_cols = [
        "model_rmse_det_vs_point",
        "model_rmse_det_vs_agg",
        "model_rmse_det_vs_hawkes",
        "model_rmse_raw_vs_point",
        "model_rmse_raw_vs_agg",
        "model_rmse_raw_vs_hawkes",
        "model_spearman_det_vs_theory",
        "model_spearman_raw_vs_theory",
    ]
    for c in summary_cols:
        df[c] = np.nan

    for (src, mdl), idx_g in df.groupby(["source", "model"]).groups.items():
        g = df.loc[idx_g]
        det = g["ar1_spearman_det_med"].values
        raw = g["ar1_pearson_raw_med"].values
        pt = g["rho_point"].values
        ag = g["rho_agg"].values
        hk = g["rho_hawkes_inc"].values

        df.loc[idx_g, "model_rmse_det_vs_point"] = round(float(np.sqrt(np.mean((det - pt) ** 2))), 4)
        df.loc[idx_g, "model_rmse_det_vs_agg"] = round(float(np.sqrt(np.mean((det - ag) ** 2))), 4)
        df.loc[idx_g, "model_rmse_det_vs_hawkes"] = round(float(np.sqrt(np.mean((det - hk) ** 2))), 4)
        df.loc[idx_g, "model_spearman_det_vs_theory"] = round(float(stats.spearmanr(det, pt)[0]), 4)

        if np.all(np.isfinite(raw)):
            df.loc[idx_g, "model_rmse_raw_vs_point"] = round(float(np.sqrt(np.mean((raw - pt) ** 2))), 4)
            df.loc[idx_g, "model_rmse_raw_vs_agg"] = round(float(np.sqrt(np.mean((raw - ag) ** 2))), 4)
            df.loc[idx_g, "model_rmse_raw_vs_hawkes"] = round(float(np.sqrt(np.mean((raw - hk) ** 2))), 4)
            df.loc[idx_g, "model_spearman_raw_vs_theory"] = round(float(stats.spearmanr(raw, pt)[0]), 4)

    df.to_csv(OUT_DIR / "ct10_subcritical_theory_accuracy.csv", index=False)
    return df


# =============================================================================
# TASK 2A: FALSIFICATION TEST 1 — NON-CRITICAL FALSE-POSITIVE CONFOUNDERS
# =============================================================================
def _task2a_worker(args):
    sub, cfg, seed = args
    rng = np.random.default_rng(seed)

    reff = cfg["reff"]
    alpha_start = cfg["alpha_start"]
    alpha_end = cfg["alpha_end"]
    phi_sh_mo = cfg["phi_sh_mo"]
    sig_sh = cfg["sig_sh"]
    delay_mo = cfg["delay_mo"]
    delay_mode = cfg["delay_mode"]
    prep_start = cfg["prep_start"]
    prep_end = cfg["prep_end"]
    n_ens = 24

    W = sub["W"]
    N = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    n_p = 31
    dt = 1.0 / 24.0
    gamma = 18.0
    p_rec = 1.0 - np.exp(-gamma * dt)
    gamma_disc = p_rec / dt
    m_couple = 0.03
    burn_yrs = 4
    obs_yrs = 10
    n_steps = (burn_yrs + obs_yrs) * 24

    R0_int = 4.0
    s_cap = min(0.95, reff / R0_int)
    S = np.tile(np.round(N * s_cap).astype(np.int64), (n_ens, 1))
    # Matched-volume importation: 10,000 sparks/yr -> ~20,000 true infections/yr at R_eff=0.50 -> ~3,000 reported/yr at p_rep=0.15
    imp_prov = 10000.0 * (N / N.sum())
    I = np.tile(np.maximum(1, np.round(imp_prov / (gamma * max(1.0 - reff, 0.05)))).astype(np.int64), (n_ens, 1))

    eps_sh = np.zeros((n_ens, 1))
    eps_loc = np.zeros((n_ens, n_p))
    phi_sh_step = float(np.sqrt(phi_sh_mo)) if phi_sh_mo > 0.0 else 0.0
    bw_inc = np.zeros((n_ens, n_steps, n_p), dtype=np.int64)

    for step in range(n_steps):
        yr_f = step * dt
        frac_obs = float(np.clip((step - burn_yrs * 24) / (obs_yrs * 24 - 1), 0.0, 1.0))
        alpha_t = alpha_start + (alpha_end - alpha_start) * frac_obs
        eps_sh = phi_sh_step * eps_sh + np.sqrt(1.0 - phi_sh_step ** 2) * sig_sh * rng.standard_normal((n_ens, 1))
        eps_loc = 0.25 * eps_loc + np.sqrt(1.0 - 0.25 ** 2) * 0.14 * rng.standard_normal((n_ens, n_p))
        seas = 1.0 + alpha_t * np.cos(2.0 * np.pi * (yr_f - 0.25))
        prev_loc = I / N[None, :]
        prev_eff = (1.0 - m_couple) * prev_loc + m_couple * (prev_loc @ W.T)
        beta_eff = R0_int * gamma_disc * seas * np.exp(np.clip(eps_sh + eps_loc, -0.85, 0.85))
        lam = beta_eff * prev_eff + imp_prov[None, :] / S
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
        new_inf = rng.binomial(S, np.clip(p_inf, 0.0, 1.0))
        I = np.maximum(0, I + new_inf - rng.binomial(I, p_rec))
        bw_inc[:, step, :] = new_inf

    # Reporting probability (constant or linear 10-yr ramp)
    frac_arr = np.clip((np.arange(n_steps) - burn_yrs * 24) / (obs_yrs * 24 - 1), 0.0, 1.0)
    prep_arr = prep_start + (prep_end - prep_start) * frac_arr
    if np.allclose(prep_arr, 1.0):
        rep_bw = bw_inc.astype(float)
    else:
        rep_bw = rng.binomial(bw_inc, prep_arr[None, :, None]).astype(float)

    # Reporting delay convolution
    if delay_mo > 0.0:
        max_lag = 36
        edges = np.arange(max_lag + 1) * 0.5  # biweekly bins (0.5 month each)
        ker = np.diff(1.0 - np.exp(-edges / delay_mo))
        ker[-1] += 1.0 - ker.sum()
        if delay_mode == "individual_multinomial":
            del_bw = np.zeros_like(rep_bw, dtype=np.int64)
            rem = rep_bw.astype(np.int64).copy()
            rem_p = 1.0
            for k in range(max_lag):
                if rem_p <= 1e-12:
                    break
                alloc = rng.binomial(rem, min(1.0, ker[k] / rem_p))
                if k == 0:
                    del_bw += alloc
                else:
                    del_bw[:, k:, :] += alloc[:, :-k, :]
                rem -= alloc
                rem_p -= ker[k]
            rep_bw = del_bw.astype(float)
        else:
            # System-level reporting backlog convolution kernel
            del_bw = np.zeros_like(rep_bw, dtype=float)
            for k in range(max_lag):
                if k == 0:
                    del_bw += ker[k] * rep_bw
                else:
                    del_bw[:, k:, :] += ker[k] * rep_bw[:, :-k, :]
            rep_bw = del_bw

    # Aggregate final 10 observation years (120 months)
    mo_obs = rep_bw[:, burn_yrs * 24 :, :].reshape(n_ens, obs_yrs * 12, 2, n_p).sum(axis=2)
    mos = np.tile(np.arange(1, 13), obs_yrs)

    ar1s, ar1_deltas, ar1_taus = [], [], []
    syncs, sync_deltas, sync_taus = [], [], []
    ann_cs = []

    for e in range(n_ens):
        nat = mo_obs[e].sum(axis=1)
        ann_cs.append(float(nat.sum() / obs_yrs))
        res = gaussian_detrend_1d(np.log1p(nat), mos, sigma_mo=18.0)
        ar1s.append(float(stats.spearmanr(res[:-1], res[1:])[0]))

        # Rolling 60-month windows across years 5..10 (6 annual endpoints)
        r_ar1 = [float(stats.spearmanr(res[k * 12 : (k + 5) * 12 - 1], res[k * 12 + 1 : (k + 5) * 12])[0]) for k in range(6)]
        ar1_deltas.append(r_ar1[-1] - r_ar1[0])
        ar1_taus.append(float(stats.kendalltau(np.arange(6), r_ar1)[0]))

        # 31-province spatial synchrony (and rolling 60-month trend)
        p_res = np.column_stack([gaussian_detrend_1d(np.log1p(mo_obs[e, :, j]), mos, sigma_mo=12.0) for j in range(n_p)])
        ok = p_res.std(axis=0) > 1e-8
        cm = np.corrcoef(p_res[:, ok].T)
        syncs.append(float(np.mean(cm[np.triu_indices_from(cm, k=1)])))
        r_sync = []
        for k in range(6):
            blk = p_res[k * 12 : (k + 5) * 12, :]
            ok2 = blk.std(axis=0) > 1e-8
            cm2 = np.corrcoef(blk[:, ok2].T)
            r_sync.append(float(np.mean(cm2[np.triu_indices_from(cm2, k=1)])))
        sync_deltas.append(r_sync[-1] - r_sync[0])
        sync_taus.append(float(stats.kendalltau(np.arange(6), r_sync)[0]))

    ar1_arr = np.array(ar1s)
    tau_arr = np.array(ar1_taus)
    sync_arr = np.array(syncs)

    return dict(
        confounder_group=cfg["group"],
        setting=cfg["setting"],
        reff_true=reff,
        alpha_seas_spec=f"{alpha_start:.2f}" if alpha_start == alpha_end else f"{alpha_start:.2f}->{alpha_end:.2f}",
        phi_shared_mo=phi_sh_mo,
        sig_shared=sig_sh,
        delay_mo=delay_mo,
        delay_mechanism=delay_mode,
        p_rep_spec=(f"{prep_start:.4f}" if prep_start < 0.05 else f"{prep_start:.2f}") if prep_start == prep_end else f"{prep_start:.2f}->{prep_end:.2f}",
        ann_cases_med=round(float(np.median(ann_cs)), 1),
        ar1_med=round(float(np.median(ar1_arr)), 4),
        ar1_lo=round(float(np.percentile(ar1_arr, 10)), 4),
        ar1_hi=round(float(np.percentile(ar1_arr, 90)), 4),
        ar1_delta_10yr_med=round(float(np.median(ar1_deltas)), 4),
        ar1_trend_tau_med=round(float(np.median(tau_arr)), 4),
        ar1_trend_tau_lo=round(float(np.percentile(tau_arr, 10)), 4),
        ar1_trend_tau_hi=round(float(np.percentile(tau_arr, 90)), 4),
        fp_rate_ar1_ge_055_pct=round(float(np.mean(ar1_arr >= 0.55) * 100.0), 1),
        fp_rate_ar1_ge_065_pct=round(float(np.mean(ar1_arr >= 0.65) * 100.0), 1),
        fp_rate_tau_ge_060_pct=round(float(np.mean(tau_arr >= 0.60) * 100.0), 1),
        sync_med=round(float(np.median(sync_arr)), 4),
        sync_lo=round(float(np.percentile(sync_arr, 10)), 4),
        sync_hi=round(float(np.percentile(sync_arr, 90)), 4),
        sync_delta_10yr_med=round(float(np.median(sync_deltas)), 4),
        sync_trend_tau_med=round(float(np.median(sync_taus)), 4),
    )


def run_task2a_falsification_false_positive(sub: dict) -> pd.DataFrame:
    base = dict(
        reff=0.50,
        alpha_start=0.15,
        alpha_end=0.15,
        phi_sh_mo=0.0,
        sig_sh=0.18,
        delay_mo=0.0,
        delay_mode="none",
        prep_start=0.15,
        prep_end=0.15,
    )

    configs = [
        # References
        {**base, "group": "Reference", "setting": "Ref_Subcritical_Baseline_R0.50_prep0.15"},
        {**base, "group": "Reference", "setting": "Ref_Subcritical_FullRep_R0.50_prep1.00", "prep_start": 1.0, "prep_end": 1.0},
        {**base, "group": "Reference", "setting": "Ref_TrueCritical_R0.95_prep0.15", "reff": 0.95},
        {**base, "group": "Reference", "setting": "Ref_TrueCritical_R0.95_VolMatched", "reff": 0.95, "prep_start": 0.15 * (3117.4 / 51416.1), "prep_end": 0.15 * (3117.4 / 51416.1)},
        # (a) Seasonal forcing amplitude (static + 10-yr ramp)
        {**base, "group": "Seasonality", "setting": "Seas_Static_0.10", "alpha_start": 0.10, "alpha_end": 0.10},
        {**base, "group": "Seasonality", "setting": "Seas_Static_0.25", "alpha_start": 0.25, "alpha_end": 0.25},
        {**base, "group": "Seasonality", "setting": "Seas_Static_0.45", "alpha_start": 0.45, "alpha_end": 0.45},
        {**base, "group": "Seasonality", "setting": "Seas_Ramp_0.10_to_0.45", "alpha_start": 0.10, "alpha_end": 0.45},
        # (b) Shared environmental red-noise persistence
        {**base, "group": "SharedRedNoise", "setting": "RedNoise_phi_0.00", "phi_sh_mo": 0.00},
        {**base, "group": "SharedRedNoise", "setting": "RedNoise_phi_0.50", "phi_sh_mo": 0.50},
        {**base, "group": "SharedRedNoise", "setting": "RedNoise_phi_0.75", "phi_sh_mo": 0.75},
        {**base, "group": "SharedRedNoise", "setting": "RedNoise_phi_0.90", "phi_sh_mo": 0.90},
        # (c) Reporting delay convolution (backlog convolution AND individual stochastic multinomial)
        {**base, "group": "ReportingDelay_BacklogConv", "setting": "DelayConv_0.0mo", "delay_mo": 0.0, "delay_mode": "backlog_convolution"},
        {**base, "group": "ReportingDelay_BacklogConv", "setting": "DelayConv_0.5mo", "delay_mo": 0.5, "delay_mode": "backlog_convolution"},
        {**base, "group": "ReportingDelay_BacklogConv", "setting": "DelayConv_1.0mo", "delay_mo": 1.0, "delay_mode": "backlog_convolution"},
        {**base, "group": "ReportingDelay_BacklogConv", "setting": "DelayConv_2.0mo", "delay_mo": 2.0, "delay_mode": "backlog_convolution"},
        {**base, "group": "ReportingDelay_IndivStoch", "setting": "DelayStoch_0.5mo_prep0.15", "delay_mo": 0.5, "delay_mode": "individual_multinomial"},
        {**base, "group": "ReportingDelay_IndivStoch", "setting": "DelayStoch_1.0mo_prep0.15", "delay_mo": 1.0, "delay_mode": "individual_multinomial"},
        {**base, "group": "ReportingDelay_IndivStoch", "setting": "DelayStoch_2.0mo_prep0.15", "delay_mo": 2.0, "delay_mode": "individual_multinomial"},
        {**base, "group": "ReportingDelay_IndivStoch", "setting": "DelayStoch_1.0mo_prep1.00", "delay_mo": 1.0, "delay_mode": "individual_multinomial", "prep_start": 1.0, "prep_end": 1.0},
        {**base, "group": "ReportingDelay_IndivStoch", "setting": "DelayStoch_2.0mo_prep1.00", "delay_mo": 2.0, "delay_mode": "individual_multinomial", "prep_start": 1.0, "prep_end": 1.0},
        # (d) Gradual reporting probability ramp (mimicking 10-yr PCR expansion)
        {**base, "group": "ReportingProbRamp", "setting": "RepRamp_0.15_to_0.30", "prep_start": 0.15, "prep_end": 0.30},
        {**base, "group": "ReportingProbRamp", "setting": "RepRamp_0.15_to_0.60", "prep_start": 0.15, "prep_end": 0.60},
    ]

    # Use common random seed across paired confounder stress tests for clean variance-reduced contrasts
    tasks = [(sub, cfg, 202000) for cfg in configs]
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows = list(ex.map(_task2a_worker, tasks))

    df = pd.DataFrame(rows)
    base_sync_15 = float(df.loc[df["setting"] == "Ref_Subcritical_Baseline_R0.50_prep0.15", "sync_med"].iloc[0])
    base_sync_100 = float(df.loc[df["setting"] == "Ref_Subcritical_FullRep_R0.50_prep1.00", "sync_med"].iloc[0])
    verdicts = []
    for _, r in df.iterrows():
        if r["confounder_group"] == "Reference":
            if "VolMatched" in r["setting"]:
                verdicts.append("True_Positive_Critical_VolMatched")
            else:
                verdicts.append("True_Positive_Critical" if r["reff_true"] >= 0.90 else "Baseline_Subcritical")
        else:
            ref_s = base_sync_100 if r["p_rep_spec"] == "1.00" else base_sync_15
            if r["ar1_med"] >= 0.55:
                if r["sync_med"] > ref_s * 1.5:
                    verdicts.append("FalsePositive_AR1_and_Sync_Elevated_ZeroTrend")
                else:
                    verdicts.append("FalsePositive_AR1_Only_SyncUninflatedOrDropped")
            else:
                verdicts.append("Robust_NoFalsePositive_Inflation")
    df["diagnostic_verdict"] = verdicts
    df.to_csv(OUT_DIR / "ct10_falsification_false_positive.csv", index=False)
    return df


# =============================================================================
# TASK 2B: FALSIFICATION TEST 2 — DETECTABILITY FLOOR / FALSE-NEGATIVE STRESS
# =============================================================================
def _task2b_sim_worker(args):
    """Simulate volume-matched (12,000 true infections/yr) SIR or Erlang-2 SEIR at one R_eff."""
    gen_type, rf, seed = args
    rng = np.random.default_rng(seed)
    gamma = 18.0
    dt = 1.0 / 360.0  # daily-scale continuous limit (30 substeps/mo)
    burn_yrs = 4
    obs_yrs = 5  # 60-month window matching empirical surveillance EWS window
    n_steps = (burn_yrs + obs_yrs) * 360
    n_ens = 60
    lam_true_yr = 12000.0
    sig_white = 0.12  # pure white biweekly transmission noise (phi = 0, zero exogenous red noise!)
    iota = lam_true_yr * (1.0 - rf)
    mo_inc = np.zeros((n_ens, (burn_yrs + obs_yrs) * 12), dtype=np.int64)

    if gen_type == "SIR_Exponential_gamma18":
        p_rec = 1.0 - np.exp(-gamma * dt)
        g_disc = p_rec / dt
        I = np.full(n_ens, max(1, int(lam_true_yr / gamma)), dtype=np.int64)
        env = np.ones(n_ens)
        for step in range(n_steps):
            if step % 15 == 0:
                env = np.exp(np.clip(sig_white * rng.standard_normal(n_ens) - 0.5 * sig_white ** 2, -0.7, 0.7))
            new_i = rng.poisson(np.maximum((rf * g_disc * env * I + iota) * dt, 0.0))
            I = I + new_i - rng.binomial(I, p_rec)
            mo_inc[:, step // 30] += new_i
    else:
        # Erlang-2 SEIR with matched mean generation time 1/gamma (E rate = 2*gamma, I rate = 2*gamma)
        rate = 2.0 * gamma
        p_tr = 1.0 - np.exp(-rate * dt)
        r_disc = p_tr / dt
        E = np.full(n_ens, max(1, int(lam_true_yr / rate)), dtype=np.int64)
        I = np.full(n_ens, max(1, int(lam_true_yr / rate)), dtype=np.int64)
        env = np.ones(n_ens)
        for step in range(n_steps):
            if step % 15 == 0:
                env = np.exp(np.clip(sig_white * rng.standard_normal(n_ens) - 0.5 * sig_white ** 2, -0.7, 0.7))
            new_e = rng.poisson(np.maximum((rf * r_disc * env * I + iota) * dt, 0.0))
            new_i = rng.binomial(E, p_tr)
            rec = rng.binomial(I, p_tr)
            E = E + new_e - new_i
            I = I + new_i - rec
            mo_inc[:, step // 30] += new_i

    return gen_type, rf, mo_inc[:, burn_yrs * 12 :]


def run_task2b_detectability_floor() -> pd.DataFrame:
    reffs = [0.30, 0.50, 0.70, 0.85, 0.95, 0.98]
    gen_types = ["SIR_Exponential_gamma18", "SEIR_Erlang2_gamma18"]
    tasks = []
    idx = 0
    for gen in gen_types:
        for rf in reffs:
            tasks.append((gen, rf, 250000 + idx * 47))
            idx += 1

    true_store = {g: {} for g in gen_types}
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for gen, rf, mat in ex.map(_task2b_sim_worker, tasks):
            true_store[gen][rf] = mat

    mos = np.tile(np.arange(1, 13), 5)
    rng_obs = np.random.default_rng(259999)
    disp_levels = [("Binomial", np.inf), ("NegBin", 20.0), ("NegBin", 5.0), ("NegBin", 2.0)]
    preps = [0.01, 0.03, 0.10, 0.30, 1.00]
    rows = []

    for gen in gen_types:
        for obs_model, k_disp in disp_levels:
            for prep in preps:
                ar1_by_r = {}
                ann_means = []
                for rf in reffs:
                    Y = true_store[gen][rf]
                    if np.isinf(k_disp):
                        O = rng_obs.binomial(Y, prep) if prep < 1.0 else Y.copy()
                    else:
                        mu = np.maximum(Y.astype(float) * prep, 1e-9)
                        O = rng_obs.poisson(rng_obs.gamma(k_disp, mu / k_disp))
                    ann_means.append(float(O.sum(axis=1).mean() / 5.0))
                    vals = []
                    for e in range(O.shape[0]):
                        r = gaussian_detrend_1d(np.log1p(O[e].astype(float)), mos, sigma_mo=18.0)
                        vals.append(float(stats.spearmanr(r[:-1], r[1:])[0]) if np.std(r) > 1e-9 else 0.0)
                    ar1_by_r[rf] = np.array(vals)

                pos = np.concatenate([ar1_by_r[0.85], ar1_by_r[0.95], ar1_by_r[0.98]])
                neg = np.concatenate([ar1_by_r[0.30], ar1_by_r[0.50]])
                auc, auc_lo, auc_hi = roc_auc_bootstrap_ci(pos, neg, rng_obs, n_boot=1000)
                auc_95_30 = roc_auc_mw(ar1_by_r[0.95], ar1_by_r[0.30])
                mean_c = float(np.mean(ann_means))

                rows.append(
                    dict(
                        gen_structure=gen,
                        obs_model=obs_model,
                        k_disp="inf" if np.isinf(k_disp) else int(k_disp),
                        p_rep=prep,
                        mean_annual_cases=round(mean_c, 1),
                        mean_monthly_cases=round(mean_c / 12.0, 1),
                        ar1_r030_med=round(float(np.median(ar1_by_r[0.30])), 4),
                        ar1_r050_med=round(float(np.median(ar1_by_r[0.50])), 4),
                        ar1_r070_med=round(float(np.median(ar1_by_r[0.70])), 4),
                        ar1_r085_med=round(float(np.median(ar1_by_r[0.85])), 4),
                        ar1_r095_med=round(float(np.median(ar1_by_r[0.95])), 4),
                        ar1_r095_lo=round(float(np.percentile(ar1_by_r[0.95], 10)), 4),
                        ar1_r095_hi=round(float(np.percentile(ar1_by_r[0.95], 90)), 4),
                        ar1_r098_med=round(float(np.median(ar1_by_r[0.98])), 4),
                        ar1_gap_095_vs_030=round(float(np.median(ar1_by_r[0.95]) - np.median(ar1_by_r[0.30])), 4),
                        sep_auc_ge85_vs_le50=round(auc, 4),
                        sep_auc_ci95_lo=round(auc_lo, 4),
                        sep_auc_ci95_hi=round(auc_hi, 4),
                        sep_auc_095_vs_030=round(auc_95_30, 4),
                        above_auc80_floor=bool(auc >= 0.80),
                        above_auc90_floor=bool(auc >= 0.90),
                        above_auc95_floor=bool(auc >= 0.95),
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ct10_falsification_detectability_floor.csv", index=False)
    return df


# =============================================================================
# TASK 3A: 2025-2035 PERTUSSIS POLICY PARAMETER & DEMOGRAPHIC SENSITIVITY
# =============================================================================
PERT_SCENARIOS = [
    "P0_Pre2025_Baseline",
    "P1_China2025_6yr_DTaP",
    "P2_6yr_Plus_12yr_Adol",
    "P3_6yr_Plus_Maternal_Tdap",
    "P4_NextGen_TransBlocking_HypotheticalTPP",
]


def _sim_m1_pertussis(sub: dict, scen: str, seed: int, cfg: dict, n_ens: int = 32) -> np.ndarray:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    gamma = 17.5
    p_rec = 1.0 - np.exp(-gamma * dt)
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    u_ox = sub["u_monthly"]
    W = sub["W"]
    N_prov = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    urb_z = sub["urb_z"]
    n_p = 31
    n_yrs = 36  # 2000-2035

    wane_mult = cfg["omega_ap_mult"]
    boost_mult = cfg["booster_mult"]
    ng_wane = cfg["nextgen_tpp_wane_yr"]

    S = np.tile(np.round(N_prov * 0.080).astype(np.int64), (n_ens, 1))
    V_ap = np.zeros((n_ens, n_p), dtype=np.int64)
    V_ng = np.zeros((n_ens, n_p), dtype=np.int64)
    I = np.full((n_ens, n_p), 12, dtype=np.int64)
    R = np.maximum(0, np.tile(np.round(N_prov).astype(np.int64), (n_ens, 1)) - S - V_ap - V_ng - I)
    eps = np.zeros((n_ens, n_p))
    ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
    R0_p = 11.5 * np.exp(0.10 * urb_z)

    for step in range(n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2000 + yr_i
        mo_i = (step % 24) // 2
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

        omega_ap = 0.160 * wane_mult
        boost_to_ap = 0.0
        boost_to_ng = 0.0
        is_p4_active = (yr_abs >= 2025) and scen.startswith("P4_")

        if yr_abs >= 2025:
            if scen == "P1_China2025_6yr_DTaP":
                boost_to_ap = 0.075 * boost_mult
                omega_ap = max(0.04, (0.160 - 0.025 * boost_mult) * wane_mult)
            elif scen == "P2_6yr_Plus_12yr_Adol":
                boost_to_ap = 0.135 * boost_mult
                omega_ap = max(0.04, (0.160 - 0.050 * boost_mult) * wane_mult)
            elif scen == "P3_6yr_Plus_Maternal_Tdap":
                boost_to_ap = 0.105 * boost_mult
                omega_ap = max(0.04, (0.160 - 0.040 * boost_mult) * wane_mult)
            elif is_p4_active:
                boost_to_ng = 0.130 * boost_mult
                omega_ap = 0.160 * wane_mult

        npi_mult = np.ones((1, n_p))
        if 2020 <= yr_abs <= 2022:
            m_ox = (yr_abs - 2020) * 12 + mo_i
            npi_mult = np.clip(1.0 - 0.62 * u_ox[m_ox][None, :], 0.28, 1.0)

        eps = 0.62 * eps + np.sqrt(1.0 - 0.62 ** 2) * 0.12 * r_loc.standard_normal((n_ens, n_p))
        seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
        prev_loc = I / N_prov[None, :]
        prev_eff = 0.96 * prev_loc + 0.04 * (prev_loc @ W.T)
        lam = (R0_p[None, :] * gamma * seas * npi_mult * np.exp(np.clip(eps, -0.5, 0.5))) * prev_eff + 5.0 / N_prov[None, :]
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)

        new_i = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
        rec = r_loc.binomial(I, p_rec)
        wane_ap = r_loc.binomial(V_ap, 1.0 - np.exp(-omega_ap * dt))
        wane_ng = r_loc.binomial(V_ng, 1.0 - np.exp(-ng_wane * dt)) if np.any(V_ng) else 0
        wane_r = r_loc.binomial(R, 1.0 - np.exp(-0.015 * dt))

        births = r_loc.poisson(N_prov[None, :] * mu_b * dt)
        if yr_abs < 2008:
            b_dur = r_loc.binomial(births, 0.91)
            b_ng = np.zeros_like(births)
            b_ap = np.zeros_like(births)
            b_sus = births - b_dur
        elif is_p4_active:
            b_dur = np.zeros_like(births)
            b_ng = r_loc.binomial(births, 0.91)
            b_ap = np.zeros_like(births)
            b_sus = births - b_ng
        else:
            b_dur = np.zeros_like(births)
            b_ng = np.zeros_like(births)
            b_ap = r_loc.binomial(births, 0.92)
            b_sus = births - b_ap

        rem_s = np.maximum(0, S - new_i)
        bst_ap = r_loc.binomial(rem_s, 1.0 - np.exp(-boost_to_ap * dt)) if boost_to_ap > 0 else 0
        bst_ng = r_loc.binomial(np.maximum(0, rem_s - bst_ap), 1.0 - np.exp(-boost_to_ng * dt)) if boost_to_ng > 0 else 0
        upg_ap = (
            r_loc.binomial(np.maximum(0, V_ap - wane_ap), 1.0 - np.exp(-0.14 * boost_mult * dt))
            if is_p4_active
            else 0
        )

        p_d = 1.0 - np.exp(-mu_b * dt)
        d_s = r_loc.binomial(np.maximum(0, rem_s - bst_ap - bst_ng), p_d)
        d_v = r_loc.binomial(np.maximum(0, V_ap - wane_ap - upg_ap), p_d)
        d_ng = r_loc.binomial(np.maximum(0, V_ng - wane_ng), p_d) if np.any(V_ng) else 0
        d_r = r_loc.binomial(np.maximum(0, R - wane_r), p_d)

        S = np.maximum(0, rem_s - bst_ap - bst_ng - d_s + wane_ap + wane_ng + wane_r + b_sus)
        V_ap = np.maximum(0, V_ap - wane_ap - upg_ap - d_v + bst_ap + b_ap)
        V_ng = np.maximum(0, V_ng - wane_ng - d_ng + bst_ng + upg_ap + b_ng)
        I = np.maximum(0, I + new_i - rec)
        R = np.maximum(0, R - wane_r - d_r + rec + b_dur)
        ann_cases[:, yr_i] += new_i.sum(axis=1)

    return ann_cases[:, 25:]  # 2025-2035


def _sim_m2_pertussis(sub: dict, scen: str, seed: int, cfg: dict, n_ens: int = 32) -> np.ndarray:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    gamma = 17.5
    p_rec = 1.0 - np.exp(-gamma * dt)
    p_e2i = 1.0 - np.exp(-36.0 * dt)
    p_age_step = 1.0 - np.exp(-0.20 * dt)
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    u_nat_mo = sub["u_monthly"].mean(axis=1)
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    N_age = np.maximum(np.round(sub["age_shares"][2025] * 5.0e7), 150000.0)
    rep_w = np.array([1.00, 0.55, 0.30, 0.06, 0.008, 0.006, 0.006, 0.005, 0.005, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004])

    wane_mult = cfg["omega_ap_mult"]
    boost_mult = cfg["booster_mult"]
    ng_wane = cfg["nextgen_tpp_wane_yr"]
    n_yrs = 36

    s0_vec = np.array([0.14, 0.04, 0.02, 0.015, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012])
    S = np.tile(np.round(N_age * s0_vec).astype(np.int64), (n_ens, 1))
    V_ap = np.zeros((n_ens, 16), dtype=np.int64)
    V_ng = np.zeros((n_ens, 16), dtype=np.int64)
    E = np.full((n_ens, 16), 3, dtype=np.int64)
    I = np.full((n_ens, 16), 4, dtype=np.int64)
    R = np.maximum(0, np.tile(np.round(N_age).astype(np.int64), (n_ens, 1)) - S - V_ap - V_ng - E - I)
    eps = np.zeros((n_ens, 1))
    ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
    beta_m2 = (14.0 * gamma) / eig_C

    p_wane_ap = 1.0 - np.exp(-0.18 * wane_mult * dt)
    p_wane_ng = 1.0 - np.exp(-ng_wane * dt)
    p_wane_r = 1.0 - np.exp(-0.015 * dt)

    p6_ap = float(min(0.98, 0.90 * 0.85 * boost_mult))
    p6_ng = float(min(0.98, 0.90 * 0.92 * boost_mult))
    p12_ap = float(min(0.98, 0.85 * 0.85 * boost_mult))
    p_mat = float(min(0.98, 0.38 * 0.82 * boost_mult))
    mat_foi_mult = float(max(0.02, 1.0 - 0.35 * boost_mult))

    for step in range(n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2000 + yr_i
        mo_i = (step % 24) // 2
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]
        is_p4_active = (yr_abs >= 2025) and scen.startswith("P4_")

        npi_vec = np.ones((1, 16))
        if 2020 <= yr_abs <= 2022:
            m_ox = (yr_abs - 2020) * 12 + mo_i
            s_val = u_nat_mo[m_ox]
            npi_vec[0, :] = np.clip(1.0 - 0.55 * s_val, 0.32, 1.0)
            npi_vec[0, 1:4] = np.clip(1.0 - 0.74 * s_val, 0.20, 1.0)

        eps = 0.62 * eps + np.sqrt(1.0 - 0.62 ** 2) * 0.11 * r_loc.standard_normal((n_ens, 1))
        seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
        prev_b = I / N_age[None, :]
        foi = (beta_m2 * seas * np.exp(np.clip(eps, -0.5, 0.5)) * npi_vec) * (prev_b @ C_prem.T) + 4.0 / N_age[None, :]
        if yr_abs >= 2025 and scen == "P3_6yr_Plus_Maternal_Tdap":
            foi[:, 0] *= mat_foi_mult

        p_inf = 1.0 - np.exp(-np.maximum(foi, 0.0) * dt)
        new_e = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
        new_i = r_loc.binomial(E, p_e2i)
        rec = r_loc.binomial(I, p_rec)
        wane_ap = r_loc.binomial(V_ap, p_wane_ap)
        wane_ng = r_loc.binomial(V_ng, p_wane_ng) if np.any(V_ng) else 0
        wane_r = r_loc.binomial(R, p_wane_r)

        S = np.maximum(0, S - new_e + wane_ap + wane_ng + wane_r)
        V_ap = np.maximum(0, V_ap - wane_ap)
        V_ng = np.maximum(0, V_ng - wane_ng)
        E = np.maximum(0, E + new_e - new_i)
        I = np.maximum(0, I + new_i - rec)
        R = np.maximum(0, R - wane_r + rec)

        ag_S = r_loc.binomial(S, p_age_step)
        ag_V = r_loc.binomial(V_ap, p_age_step)
        ag_NG = r_loc.binomial(V_ng, p_age_step) if np.any(V_ng) else np.zeros_like(S)
        ag_R = r_loc.binomial(R, p_age_step)
        S -= ag_S
        V_ap -= ag_V
        V_ng -= ag_NG
        R -= ag_R

        births_tot = r_loc.poisson(N_age.sum() * mu_b * dt, size=n_ens)
        if yr_abs < 2008:
            b_dur = r_loc.binomial(births_tot, 0.90)
            S[:, 0] += births_tot - b_dur
            R[:, 0] += b_dur
        elif is_p4_active:
            b_ng = r_loc.binomial(births_tot, 0.90)
            S[:, 0] += births_tot - b_ng
            V_ng[:, 0] += b_ng
        else:
            b_ap = r_loc.binomial(births_tot, 0.92)
            S[:, 0] += births_tot - b_ap
            V_ap[:, 0] += b_ap

        for a in range(15):
            in_s = ag_S[:, a].copy()
            in_v = ag_V[:, a].copy()
            in_ng = ag_NG[:, a].copy()
            in_r = ag_R[:, a].copy()
            if yr_abs >= 2025:
                if a == 0 and scen != "P0_Pre2025_Baseline":
                    if is_p4_active:
                        b_s = r_loc.binomial(in_s, p6_ng)
                        b_v = r_loc.binomial(in_v, p6_ng)
                        in_s -= b_s
                        in_v -= b_v
                        in_ng += b_s + b_v
                    else:
                        b_s = r_loc.binomial(in_s, p6_ap)
                        in_s -= b_s
                        in_v += b_s
                if a == 1 and scen == "P2_6yr_Plus_12yr_Adol":
                    b12 = r_loc.binomial(in_s, p12_ap)
                    in_s -= b12
                    in_v += b12
                if a in [3, 4] and scen == "P3_6yr_Plus_Maternal_Tdap":
                    bm = r_loc.binomial(in_s, p_mat)
                    in_s -= bm
                    in_v += bm
            S[:, a + 1] += in_s
            V_ap[:, a + 1] += in_v
            V_ng[:, a + 1] += in_ng
            R[:, a + 1] += in_r

        if 2025 <= yr_abs <= 2026 and scen != "P0_Pre2025_Baseline":
            c_rate = (0.35 if is_p4_active else 0.25) * boost_mult
            cu = r_loc.binomial(S[:, 1], 1.0 - np.exp(-c_rate * dt))
            S[:, 1] -= cu
            if is_p4_active:
                V_ng[:, 1] += cu
            else:
                V_ap[:, 1] += cu
        if 2025 <= yr_abs <= 2026 and scen == "P2_6yr_Plus_12yr_Adol":
            cu12 = r_loc.binomial(S[:, 2], 1.0 - np.exp(-0.22 * boost_mult * dt))
            S[:, 2] -= cu12
            V_ap[:, 2] += cu12

        rep_i = new_i * rep_w[None, :]
        ann_cases[:, yr_i] += rep_i.sum(axis=1)

    return ann_cases[:, 25:]


def _sim_m3_pertussis(sub: dict, scen: str, seed: int, cfg: dict, n_ens: int = 32) -> np.ndarray:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    gamma = 17.5
    p_rec = 1.0 - np.exp(-gamma * dt)
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    u_nat_mo = sub["u_monthly"].mean(axis=1)
    N_m3 = 5.0e7
    n_yrs = 36

    wane_mult = cfg["omega_ap_mult"]
    boost_mult = cfg["booster_mult"]
    ng_wane = cfg["nextgen_tpp_wane_yr"]

    S = np.full(n_ens, int(N_m3 * 0.080), dtype=np.int64)
    V_leak = np.zeros(n_ens, dtype=np.int64)
    V_ng = np.zeros(n_ens, dtype=np.int64)
    IS = np.full(n_ens, 80, dtype=np.int64)
    IA = np.full(n_ens, 30, dtype=np.int64)
    R = np.maximum(0, int(N_m3) - S - V_leak - V_ng - IS - IA)
    eps = np.zeros(n_ens)
    ann_clin_cases = np.zeros((n_ens, n_yrs), dtype=float)
    R0_m3 = 11.8

    for step in range(n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2000 + yr_i
        mo_i = (step % 24) // 2
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]
        is_p4_active = (yr_abs >= 2025) and scen.startswith("P4_")

        theta_A = 0.62
        leak_sus = 0.62
        omega_leak = 0.165 * wane_mult
        boost_to_leak = 0.0
        boost_to_ster = 0.0
        boost_to_ng = 0.0

        if yr_abs >= 2025:
            if scen == "P1_China2025_6yr_DTaP":
                boost_to_leak = 0.065 * boost_mult
                boost_to_ster = 0.015 * boost_mult
            elif scen == "P2_6yr_Plus_12yr_Adol":
                boost_to_leak = 0.115 * boost_mult
                boost_to_ster = 0.025 * boost_mult
            elif scen == "P3_6yr_Plus_Maternal_Tdap":
                boost_to_leak = 0.095 * boost_mult
                boost_to_ster = 0.020 * boost_mult
            elif is_p4_active:
                boost_to_ng = 0.135 * boost_mult

        npi_m = 1.0
        if 2020 <= yr_abs <= 2022:
            m_ox = (yr_abs - 2020) * 12 + mo_i
            npi_m = float(np.clip(1.0 - 0.62 * u_nat_mo[m_ox], 0.28, 1.0))

        eps = 0.62 * eps + np.sqrt(1.0 - 0.62 ** 2) * 0.12 * r_loc.standard_normal(n_ens)
        seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
        lam = R0_m3 * gamma * seas * npi_m * np.exp(np.clip(eps, -0.5, 0.5)) * ((IS + theta_A * IA) / N_m3) + 80.0 / N_m3
        p_inf_s = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
        p_inf_l = 1.0 - np.exp(-np.maximum(leak_sus * lam, 0.0) * dt)

        new_is = r_loc.binomial(S, np.clip(p_inf_s, 0.0, 1.0))
        new_ia = r_loc.binomial(V_leak, np.clip(p_inf_l, 0.0, 1.0))
        rec_s = r_loc.binomial(IS, p_rec)
        rec_a = r_loc.binomial(IA, p_rec)

        wane_leak = r_loc.binomial(V_leak, 1.0 - np.exp(-omega_leak * dt))
        wane_ng = r_loc.binomial(V_ng, 1.0 - np.exp(-ng_wane * dt)) if np.any(V_ng) else 0
        wane_r = r_loc.binomial(R, 1.0 - np.exp(-0.015 * dt))

        births = r_loc.poisson(N_m3 * mu_b * dt, size=n_ens)
        if yr_abs < 2008:
            b_ster = r_loc.binomial(births, 0.90)
            b_ng = np.zeros_like(births)
            b_leak = np.zeros_like(births)
        elif is_p4_active:
            b_ster = np.zeros_like(births)
            b_ng = r_loc.binomial(births, 0.90)
            b_leak = np.zeros_like(births)
        else:
            b_ster = r_loc.binomial(births, 0.22)
            b_ng = np.zeros_like(births)
            b_leak = r_loc.binomial(births - b_ster, 0.88)
        b_sus = births - b_ster - b_ng - b_leak

        rem_s = np.maximum(0, S - new_is)
        bst_ster = r_loc.binomial(rem_s, 1.0 - np.exp(-boost_to_ster * dt)) if boost_to_ster > 0 else 0
        bst_ng = r_loc.binomial(np.maximum(0, rem_s - bst_ster), 1.0 - np.exp(-boost_to_ng * dt)) if boost_to_ng > 0 else 0
        bst_leak = r_loc.binomial(np.maximum(0, rem_s - bst_ster - bst_ng), 1.0 - np.exp(-boost_to_leak * dt)) if boost_to_leak > 0 else 0
        upg_leak = (
            r_loc.binomial(np.maximum(0, V_leak - new_ia - wane_leak), 1.0 - np.exp(-0.14 * boost_mult * dt))
            if is_p4_active
            else 0
        )

        p_d = 1.0 - np.exp(-mu_b * dt)
        d_s = r_loc.binomial(np.maximum(0, rem_s - bst_ster - bst_ng - bst_leak), p_d)
        d_vl = r_loc.binomial(np.maximum(0, V_leak - new_ia - wane_leak - upg_leak), p_d)
        d_ng = r_loc.binomial(np.maximum(0, V_ng - wane_ng), p_d) if np.any(V_ng) else 0
        d_r = r_loc.binomial(np.maximum(0, R - wane_r), p_d)

        S = np.maximum(0, rem_s - bst_ster - bst_ng - bst_leak - d_s + wane_leak + wane_ng + wane_r + b_sus)
        V_leak = np.maximum(0, V_leak - new_ia - wane_leak - upg_leak - d_vl + bst_leak + b_leak)
        V_ng = np.maximum(0, V_ng - wane_ng - d_ng + bst_ng + upg_leak + b_ng)
        IS = np.maximum(0, IS + new_is - rec_s)
        IA = np.maximum(0, IA + new_ia - rec_a)
        R = np.maximum(0, R - wane_r - d_r + rec_s + rec_a + bst_ster + b_ster)
        ann_clin_cases[:, yr_i] += 0.30 * new_is + 0.02 * new_ia

    return ann_clin_cases[:, 25:]


def _task3a_regime_worker(args):
    sub, cfg, reg_idx = args
    n_ens = 32
    # Common random numbers across regimes & paired across scenarios for clean counterfactual sensitivity
    model_fns = [
        ("M1_Spatial_Metapop", _sim_m1_pertussis, 41000),
        ("M2_AgeContact_SEIRV", _sim_m2_pertussis, 42000),
        ("M3_LeakyAP_Asymptomatic", _sim_m3_pertussis, 43000),
    ]
    model_averted = {sc: {} for sc in PERT_SCENARIOS[1:]}
    rows = []

    def add_rank_info(sub_rows):
        # Compute ranking string P1..P4 based on cases_averted_med
        short = {
            "P1_China2025_6yr_DTaP": "P1",
            "P2_6yr_Plus_12yr_Adol": "P2",
            "P3_6yr_Plus_Maternal_Tdap": "P3",
            "P4_NextGen_TransBlocking_HypotheticalTPP": "P4",
        }
        ordered = sorted(sub_rows, key=lambda d: d["cases_averted_med"])
        rank_map = {d["scenario"]: i + 1 for i, d in enumerate(ordered)}
        order_str = " < ".join(short[d["scenario"]] for d in ordered)
        inv_ok = (ordered[0]["scenario"] == "P1_China2025_6yr_DTaP") and (
            ordered[-1]["scenario"] == "P4_NextGen_TransBlocking_HypotheticalTPP"
        )
        for d in sub_rows:
            d["policy_rank_within_model"] = rank_map[d["scenario"]]
            d["ranking_order_str"] = order_str
            d["p1_lowest_and_p4_highest"] = bool(inv_ok)

    for m_name, fn, base_seed in model_fns:
        base_cum = fn(sub, "P0_Pre2025_Baseline", base_seed, cfg, n_ens=n_ens).sum(axis=1)
        m_rows = []
        for sc in PERT_SCENARIOS[1:]:
            sc_cum = fn(sub, sc, base_seed, cfg, n_ens=n_ens).sum(axis=1)  # paired common seed!
            av = 100.0 * (1.0 - sc_cum / np.maximum(base_cum, 1.0))
            model_averted[sc][m_name] = av
            m_rows.append(
                dict(
                    sensitivity_axis=cfg["axis"],
                    regime=cfg["regime"],
                    wpp_variant=cfg["wpp_variant"],
                    omega_ap_mult=cfg["omega_ap_mult"],
                    booster_mult=cfg["booster_mult"],
                    nextgen_tpp_wane_yr=cfg["nextgen_tpp_wane_yr"],
                    model=m_name,
                    scenario=sc,
                    is_hypothetical_tpp=sc.startswith("P4_"),
                    cases_averted_med=round(float(np.median(av)), 2),
                    cases_averted_mean=round(float(np.mean(av)), 2),
                    ci90_lo=round(float(np.percentile(av, 5)), 2),
                    ci90_hi=round(float(np.percentile(av, 95)), 2),
                    between_model_var_share=np.nan,
                )
            )
        add_rank_info(m_rows)
        rows.extend(m_rows)

    # Multi-Model Equal-Weighted Linear Opinion Pool (LOP) Consensus
    lop_rows = []
    for sc in PERT_SCENARIOS[1:]:
        d_list = [model_averted[sc][m] for m, _, _ in model_fns]
        pooled = np.concatenate(d_list)
        var_between = float(np.var([np.mean(d) for d in d_list]))
        var_within = float(np.mean([np.var(d) for d in d_list]))
        struct_share = 100.0 * var_between / max(var_between + var_within, 1e-9)
        lop_rows.append(
            dict(
                sensitivity_axis=cfg["axis"],
                regime=cfg["regime"],
                wpp_variant=cfg["wpp_variant"],
                omega_ap_mult=cfg["omega_ap_mult"],
                booster_mult=cfg["booster_mult"],
                nextgen_tpp_wane_yr=cfg["nextgen_tpp_wane_yr"],
                model="MultiModel_LOP_Ensemble",
                scenario=sc,
                is_hypothetical_tpp=sc.startswith("P4_"),
                cases_averted_med=round(float(np.median(pooled)), 2),
                cases_averted_mean=round(float(np.mean(pooled)), 2),
                ci90_lo=round(float(np.percentile(pooled, 5)), 2),
                ci90_hi=round(float(np.percentile(pooled, 95)), 2),
                between_model_var_share=round(struct_share, 1),
            )
        )
    add_rank_info(lop_rows)
    rows.extend(lop_rows)
    return rows


def run_task3a_pertussis_sensitivity(sub: dict) -> pd.DataFrame:
    base = dict(wpp_variant="Medium", omega_ap_mult=1.0, booster_mult=1.0, nextgen_tpp_wane_yr=0.015)
    regimes = [
        {**base, "axis": "Baseline", "regime": "Baseline"},
        {**base, "axis": "WPP_Fertility", "regime": "WPP_Low", "wpp_variant": "Low"},
        {**base, "axis": "WPP_Fertility", "regime": "WPP_High", "wpp_variant": "High"},
        {**base, "axis": "aP_Waning", "regime": "Omega_aP_Slow_-30pct", "omega_ap_mult": 0.70},
        {**base, "axis": "aP_Waning", "regime": "Omega_aP_Fast_+30pct", "omega_ap_mult": 1.30},
        {**base, "axis": "Booster_UptakeEfficacy", "regime": "Booster_Low_0.75x", "booster_mult": 0.75},
        {**base, "axis": "Booster_UptakeEfficacy", "regime": "Booster_High_1.15x", "booster_mult": 1.15},
        {**base, "axis": "NextGen_TPP_Durability", "regime": "NextGen_TPP_Moderate_0.05yr", "nextgen_tpp_wane_yr": 0.050},
        {
            "axis": "MultiWay_Scenario",
            "regime": "Scenario_Pessimistic_Combo",
            "wpp_variant": "High",
            "omega_ap_mult": 1.30,
            "booster_mult": 0.75,
            "nextgen_tpp_wane_yr": 0.050,
        },
        {
            "axis": "MultiWay_Scenario",
            "regime": "Scenario_Optimistic_Combo",
            "wpp_variant": "Low",
            "omega_ap_mult": 0.70,
            "booster_mult": 1.15,
            "nextgen_tpp_wane_yr": 0.015,
        },
    ]

    tasks = [(sub, cfg, i) for i, cfg in enumerate(regimes)]
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for res in ex.map(_task3a_regime_worker, tasks):
            rows.extend(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ct10_policy_sensitivity_pertussis.csv", index=False)
    return df


# =============================================================================
# TASK 3B: 2025-2035 MEASLES & RUBELLA POLICY PARAMETER & DEMOGRAPHIC SENSITIVITY
# =============================================================================
MR_STRATEGIES = [
    "MR0_StatusQuo",
    "MR1_Delayed_Endemic_2028",
    "MR2_PostDesync_Uniform_2025",
    "MR3_PostDesync_Targeted_2025",
]


def _sim_m1_measles(sub: dict, strat: str, seed: int, cfg: dict, n_ens: int = 40) -> tuple[np.ndarray, np.ndarray]:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    gamma = 24.0
    p_rec = 1.0 - np.exp(-gamma * dt)
    gamma_disc = p_rec / dt
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    W = sub["W"]
    N_prov = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    inflow = sub["inflow_share"]
    top_hubs = np.argsort(inflow)[-8:]
    n_p = 31
    n_yrs = 11  # 2025..2035

    imp_mult = cfg["importation_mult"]
    cov_shift = cfg["coverage_shift_pct"] / 100.0
    budget = cfg["catchup_budget_pct"] / 100.0

    R0_m = 14.8 * np.exp(0.10 * sub["urb_z"])
    s0 = np.clip(0.071 * np.exp(-0.04 * sub["urb_z"]), 0.052, 0.090)
    S = np.tile(np.round(N_prov * s0).astype(np.int64), (n_ens, 1))
    I = r_loc.binomial(1, 0.58, size=(n_ens, n_p)) * r_loc.poisson(2.0, size=(n_ens, n_p))
    R = np.maximum(0, np.tile(np.round(N_prov).astype(np.int64), (n_ens, 1)) - S - I)
    eps = np.zeros((n_ens, n_p))
    ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
    elim_thresh = N_prov.sum() * 1e-6
    resurg_thresh = N_prov.sum() * 5e-6
    cov_prov = np.clip(np.clip(0.925 - 0.012 * sub["urb_z"], 0.895, 0.945) + cov_shift, 0.85, 0.99)

    for step in range(n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2025 + yr_i
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

        if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
            d_s = np.round(budget * S).astype(np.int64)
            S -= d_s
            R += d_s
        elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
            tot_doses = budget * S.sum(axis=1)
            hub_s = np.maximum(S[:, top_hubs].sum(axis=1), 1.0)
            frac_h = np.minimum(0.65, tot_doses / hub_s)
            d_h = np.round(S[:, top_hubs] * frac_h[:, None]).astype(np.int64)
            S[:, top_hubs] -= d_h
            R[:, top_hubs] += d_h
        elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
            d_s = np.round(budget * S).astype(np.int64)
            S -= d_s
            R += d_s

        eps = 0.58 * eps + np.sqrt(1.0 - 0.58 ** 2) * 0.14 * r_loc.standard_normal((n_ens, n_p))
        seas = 1.0 + 0.22 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        prev_loc = I / N_prov[None, :]
        prev_eff = 0.95 * prev_loc + 0.05 * (prev_loc @ W.T)
        imp_rate = (7.5 * imp_mult * inflow[None, :]) / N_prov[None, :]
        lam = (R0_m[None, :] * gamma_disc * seas * np.exp(np.clip(eps, -0.5, 0.5))) * prev_eff + imp_rate
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)

        new_i = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
        rec = r_loc.binomial(I, p_rec)
        births = r_loc.poisson(N_prov[None, :] * mu_b * dt)
        b_vac = r_loc.binomial(births, cov_prov[None, :])
        p_d = 1.0 - np.exp(-mu_b * dt)
        d_s = r_loc.binomial(np.maximum(0, S - new_i), p_d)
        d_r = r_loc.binomial(R, p_d)

        S = np.maximum(0, S - new_i - d_s + (births - b_vac))
        I = np.maximum(0, I + new_i - rec)
        R = np.maximum(0, R - d_r + rec + b_vac)
        ann_cases[:, yr_i] += new_i.sum(axis=1)

    no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
    end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
    sustained_elim = (no_resurg & end_elim).astype(float)
    return ann_cases.sum(axis=1), sustained_elim


def _sim_m2_measles(sub: dict, strat: str, seed: int, cfg: dict, n_ens: int = 40) -> tuple[np.ndarray, np.ndarray]:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    gamma = 24.0
    p_rec = 1.0 - np.exp(-gamma * dt)
    p_e2i = 1.0 - np.exp(-36.0 * dt)
    p_age = 1.0 - np.exp(-0.20 * dt)
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    N_age = np.maximum(np.round(sub["age_shares"][2025] * 5.0e7), 150000.0)
    n_yrs = 11

    imp_mult = cfg["importation_mult"]
    cov_shift = cfg["coverage_shift_pct"] / 100.0
    budget = cfg["catchup_budget_pct"] / 100.0
    cov_m2 = float(np.clip(0.925 + cov_shift, 0.85, 0.99))

    s0_age = np.array([0.095, 0.050, 0.045, 0.055, 0.088, 0.085, 0.072, 0.045, 0.035, 0.030, 0.025, 0.020, 0.020, 0.020, 0.020, 0.020])
    S = np.tile(np.round(N_age * s0_age).astype(np.int64), (n_ens, 1))
    E = np.zeros((n_ens, 16), dtype=np.int64)
    I = r_loc.poisson(0.8, size=(n_ens, 16))
    R = np.maximum(0, np.tile(np.round(N_age).astype(np.int64), (n_ens, 1)) - S - E - I)
    eps = np.zeros((n_ens, 1))
    beta_m2 = (14.4 * gamma) / eig_C
    ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
    elim_thresh = N_age.sum() * 1e-6
    resurg_thresh = N_age.sum() * 5e-6
    pocket_bands = [0, 1, 4, 5]

    for step in range(n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2025 + yr_i
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

        if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
            d_s = np.round(budget * S).astype(np.int64)
            S -= d_s
            R += d_s
        elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
            tot_d = budget * S.sum(axis=1)
            p_s = np.maximum(S[:, pocket_bands].sum(axis=1), 1.0)
            fr = np.minimum(0.65, tot_d / p_s)
            d_p = np.round(S[:, pocket_bands] * fr[:, None]).astype(np.int64)
            S[:, pocket_bands] -= d_p
            R[:, pocket_bands] += d_p
        elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
            d_s = np.round(budget * S).astype(np.int64)
            S -= d_s
            R += d_s

        eps = 0.58 * eps + np.sqrt(1.0 - 0.58 ** 2) * 0.14 * r_loc.standard_normal((n_ens, 1))
        seas = 1.0 + 0.22 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        prev_b = I / N_age[None, :]
        foi = (beta_m2 * seas * np.exp(np.clip(eps, -0.5, 0.5))) * (prev_b @ C_prem.T) + (0.12 * imp_mult) / N_age[None, :]
        p_inf = 1.0 - np.exp(-np.maximum(foi, 0.0) * dt)
        new_e = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
        new_i = r_loc.binomial(E, p_e2i)
        rec = r_loc.binomial(I, p_rec)
        S = np.maximum(0, S - new_e)
        E = np.maximum(0, E + new_e - new_i)
        I = np.maximum(0, I + new_i - rec)
        R = R + rec

        ag_S = r_loc.binomial(S, p_age)
        ag_R = r_loc.binomial(R, p_age)
        S -= ag_S
        R -= ag_R
        births = r_loc.poisson(N_age.sum() * mu_b * dt, size=n_ens)
        b_vac = r_loc.binomial(births, cov_m2)
        S[:, 0] += births - b_vac
        R[:, 0] += b_vac
        S[:, 1:] += ag_S[:, :-1]
        R[:, 1:] += ag_R[:, :-1]
        ann_cases[:, yr_i] += new_i.sum(axis=1)

    no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
    end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
    sustained_elim = (no_resurg & end_elim).astype(float)
    return ann_cases.sum(axis=1), sustained_elim


def _sim_m4_measles(sub: dict, strat: str, seed: int, cfg: dict, n_ens: int = 40) -> tuple[np.ndarray, np.ndarray]:
    r_loc = np.random.default_rng(seed)
    dt = 1.0 / 24.0
    cbr = sub["cbr_variants"][cfg["wpp_variant"]]
    n_yrs = 11
    k_disp = 0.25
    scale_pop = 5.0e7
    elim_thresh = scale_pop * 1e-6
    resurg_thresh = scale_pop * 5e-6

    imp_mult = cfg["importation_mult"]
    cov_shift = cfg["coverage_shift_pct"] / 100.0
    budget = cfg["catchup_budget_pct"] / 100.0
    unvac_frac = float(np.clip(1.0 - (0.925 + cov_shift), 0.01, 0.20))

    s_rel = np.full(n_ens, 1.00, dtype=float)
    inc_bw = np.zeros((n_ens, n_yrs * 24), dtype=np.int64)
    inc_bw[:, 0] = 6
    inc_bw[:, 1] = 6
    eps = np.zeros(n_ens)

    for step in range(2, n_yrs * 24):
        yr_i = step // 24
        yr_abs = 2025 + yr_i
        yr_f = step * dt
        mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

        if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
            s_rel *= 1.0 - budget
        elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
            s_rel *= max(0.35, 1.0 - 1.40 * budget)
        elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
            s_rel *= 1.0 - budget

        eps = 0.58 * eps + np.sqrt(1.0 - 0.58 ** 2) * 0.14 * r_loc.standard_normal(n_ens)
        seas = 1.0 + 0.20 * np.cos(2.0 * np.pi * (yr_f - 0.25))
        r_step = np.clip(s_rel * seas * np.exp(np.clip(eps, -0.4, 0.4)), 0.05, 1.85)
        parents = np.round(0.80 * inc_bw[:, step - 1] + 0.20 * inc_bw[:, step - 2]).astype(np.int64)
        sec = np.zeros(n_ens, dtype=np.int64)
        nz = parents > 0
        if np.any(nz):
            lam_g = r_loc.gamma(parents[nz] * k_disp, r_step[nz] / k_disp)
            sec[nz] = r_loc.poisson(np.minimum(lam_g, 2e5))
        imp = r_loc.poisson(0.22 * imp_mult, size=n_ens)
        new_c = sec + imp
        inc_bw[:, step] = new_c
        s_rel = np.clip(s_rel + (unvac_frac * mu_b * 14.5 - new_c / (scale_pop * 0.068)) * dt, 0.20, 1.35)

    ann_cases = inc_bw.reshape(n_ens, n_yrs, 24).sum(axis=2).astype(float)
    no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
    end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
    sustained_elim = (no_resurg & end_elim).astype(float)
    return ann_cases.sum(axis=1), sustained_elim


def _task3b_regime_worker(args):
    sub, cfg, reg_idx = args
    n_ens = 40
    rng_boot = np.random.default_rng(590000 + reg_idx * 97)
    # Common random numbers across regimes & paired across strategies for clean counterfactual sensitivity
    m_specs = [
        ("M1_Spatial_Metapop", _sim_m1_measles, 51000),
        ("M2_AgeContact_SEIRV", _sim_m2_measles, 52000),
        ("M4_NegBin_Branching", _sim_m4_measles, 54000),
    ]
    elim_draws = {st: {} for st in MR_STRATEGIES}
    avert_draws = {st: {} for st in MR_STRATEGIES[1:]}
    rows = []

    def attach_dominance(m_rows):
        by_s = {d["strategy"]: d for d in m_rows}
        diff_pp = round(by_s["MR2_PostDesync_Uniform_2025"]["elim_prob_pct"] - by_s["MR1_Delayed_Endemic_2028"]["elim_prob_pct"], 1)
        dom = (by_s["MR2_PostDesync_Uniform_2025"]["elim_prob_pct"] > by_s["MR1_Delayed_Endemic_2028"]["elim_prob_pct"]) and (
            by_s["MR2_PostDesync_Uniform_2025"]["cases_averted_med"] >= by_s["MR1_Delayed_Endemic_2028"]["cases_averted_med"]
        )
        for d in m_rows:
            d["mr2_minus_mr1_elim_pp"] = diff_pp
            d["mr2_dominates_mr1"] = bool(dom)

    for m_name, fn, b_seed in m_specs:
        base_cum, base_elim = fn(sub, "MR0_StatusQuo", b_seed, cfg, n_ens=n_ens)
        elim_draws["MR0_StatusQuo"][m_name] = base_elim
        b_p = rng_boot.choice(base_elim, size=(1000, n_ens), replace=True).mean(axis=1) * 100.0
        m_rows = [
            dict(
                sensitivity_axis=cfg["axis"],
                regime=cfg["regime"],
                wpp_variant=cfg["wpp_variant"],
                importation_mult=cfg["importation_mult"],
                coverage_shift_pct=cfg["coverage_shift_pct"],
                catchup_budget_pct=cfg["catchup_budget_pct"],
                model=m_name,
                strategy="MR0_StatusQuo",
                elim_prob_pct=round(float(np.mean(base_elim) * 100.0), 1),
                elim_ci90_lo=round(float(np.percentile(b_p, 5)), 1),
                elim_ci90_hi=round(float(np.percentile(b_p, 95)), 1),
                cases_averted_med=0.0,
                avert_ci90_lo=0.0,
                avert_ci90_hi=0.0,
            )
        ]
        for st in MR_STRATEGIES[1:]:
            sc_cum, sc_elim = fn(sub, st, b_seed, cfg, n_ens=n_ens)
            elim_draws[st][m_name] = sc_elim
            av = 100.0 * (1.0 - sc_cum / np.maximum(base_cum, 1.0))
            avert_draws[st][m_name] = av
            b_p = rng_boot.choice(sc_elim, size=(1000, n_ens), replace=True).mean(axis=1) * 100.0
            m_rows.append(
                dict(
                    sensitivity_axis=cfg["axis"],
                    regime=cfg["regime"],
                    wpp_variant=cfg["wpp_variant"],
                    importation_mult=cfg["importation_mult"],
                    coverage_shift_pct=cfg["coverage_shift_pct"],
                    catchup_budget_pct=cfg["catchup_budget_pct"],
                    model=m_name,
                    strategy=st,
                    elim_prob_pct=round(float(np.mean(sc_elim) * 100.0), 1),
                    elim_ci90_lo=round(float(np.percentile(b_p, 5)), 1),
                    elim_ci90_hi=round(float(np.percentile(b_p, 95)), 1),
                    cases_averted_med=round(float(np.median(av)), 1),
                    avert_ci90_lo=round(float(np.percentile(av, 5)), 1),
                    avert_ci90_hi=round(float(np.percentile(av, 95)), 1),
                )
            )
        attach_dominance(m_rows)
        rows.extend(m_rows)

    # Multi-Model LOP Consensus
    lop_rows = []
    for st in MR_STRATEGIES:
        e_list = [elim_draws[st][m] for m, _, _ in m_specs]
        pooled_e = np.concatenate(e_list)
        b_p = rng_boot.choice(pooled_e, size=(1000, len(pooled_e)), replace=True).mean(axis=1) * 100.0
        m_probs = [float(np.mean(x) * 100.0) for x in e_list]
        lo_e = min(float(np.percentile(b_p, 5)), min(m_probs))
        hi_e = max(float(np.percentile(b_p, 95)), max(m_probs))
        if st == "MR0_StatusQuo":
            av_med, av_lo, av_hi = 0.0, 0.0, 0.0
        else:
            pooled_av = np.concatenate([avert_draws[st][m] for m, _, _ in m_specs])
            av_med = float(np.median(pooled_av))
            av_lo = float(np.percentile(pooled_av, 5))
            av_hi = float(np.percentile(pooled_av, 95))
        lop_rows.append(
            dict(
                sensitivity_axis=cfg["axis"],
                regime=cfg["regime"],
                wpp_variant=cfg["wpp_variant"],
                importation_mult=cfg["importation_mult"],
                coverage_shift_pct=cfg["coverage_shift_pct"],
                catchup_budget_pct=cfg["catchup_budget_pct"],
                model="MultiModel_LOP_Ensemble",
                strategy=st,
                elim_prob_pct=round(float(np.mean(pooled_e) * 100.0), 1),
                elim_ci90_lo=round(lo_e, 1),
                elim_ci90_hi=round(hi_e, 1),
                cases_averted_med=round(av_med, 1),
                avert_ci90_lo=round(av_lo, 1),
                avert_ci90_hi=round(av_hi, 1),
            )
        )
    attach_dominance(lop_rows)
    rows.extend(lop_rows)
    return rows


def run_task3b_measles_sensitivity(sub: dict) -> pd.DataFrame:
    base = dict(wpp_variant="Medium", importation_mult=1.0, coverage_shift_pct=0.0, catchup_budget_pct=20.0)
    regimes = [
        {**base, "axis": "Baseline", "regime": "Baseline"},
        {**base, "axis": "WPP_Fertility", "regime": "WPP_Low", "wpp_variant": "Low"},
        {**base, "axis": "WPP_Fertility", "regime": "WPP_High", "wpp_variant": "High"},
        {**base, "axis": "External_Importation", "regime": "Importation_0.5x", "importation_mult": 0.5},
        {**base, "axis": "External_Importation", "regime": "Importation_2.0x", "importation_mult": 2.0},
        {**base, "axis": "Routine_MCV_Coverage", "regime": "Coverage_-1.5pct", "coverage_shift_pct": -1.5},
        {**base, "axis": "Routine_MCV_Coverage", "regime": "Coverage_+1.5pct", "coverage_shift_pct": +1.5},
        {**base, "axis": "Catchup_Budget", "regime": "Budget_10pct", "catchup_budget_pct": 10.0},
        {**base, "axis": "Catchup_Budget", "regime": "Budget_15pct", "catchup_budget_pct": 15.0},
        {**base, "axis": "Catchup_Budget", "regime": "Budget_30pct", "catchup_budget_pct": 30.0},
        {
            "axis": "MultiWay_Scenario",
            "regime": "Scenario_Adverse_Combo",
            "wpp_variant": "High",
            "importation_mult": 2.0,
            "coverage_shift_pct": -1.5,
            "catchup_budget_pct": 15.0,
        },
        {
            "axis": "MultiWay_Scenario",
            "regime": "Scenario_Favorable_Combo",
            "wpp_variant": "Low",
            "importation_mult": 0.5,
            "coverage_shift_pct": +1.5,
            "catchup_budget_pct": 30.0,
        },
    ]

    tasks = [(sub, cfg, i) for i, cfg in enumerate(regimes)]
    rows = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for res in ex.map(_task3b_regime_worker, tasks):
            rows.extend(res)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ct10_policy_sensitivity_measles.csv", index=False)
    return df


# =============================================================================
# MAIN EXECUTION & REPORTING
# =============================================================================
def main():
    t0 = time.perf_counter()
    print(f"Loading empirical substrates (workers={MAX_WORKERS})...")
    sub = load_empirical_substrates()

    # Task 1
    t1 = time.perf_counter()
    print("\n[1/4] Running Task 1: Subcritical Analytical Approximation Verification...")
    df_t1 = run_task1_subcritical_theory(sub)
    print(f"  Completed Task 1 in {time.perf_counter() - t1:.1f}s -> ct10_subcritical_theory_accuracy.csv ({len(df_t1)} rows)")
    sum1 = (
        df_t1.groupby(["source", "model"], as_index=False)
        .first()[
            [
                "source",
                "model",
                "model_rmse_det_vs_point",
                "model_rmse_det_vs_agg",
                "model_rmse_det_vs_hawkes",
                "model_rmse_raw_vs_agg",
                "model_rmse_raw_vs_hawkes",
                "model_spearman_det_vs_theory",
                "model_spearman_raw_vs_theory",
            ]
        ]
    )
    print(sum1.to_string(index=False))

    # Task 2A
    t2a = time.perf_counter()
    print("\n[2/4] Running Task 2A: Falsification Test 1 (Non-Critical False-Positive Confounders)...")
    df_t2a = run_task2a_falsification_false_positive(sub)
    print(f"  Completed Task 2A in {time.perf_counter() - t2a:.1f}s -> ct10_falsification_false_positive.csv ({len(df_t2a)} rows)")
    print(
        df_t2a[
            [
                "setting",
                "reff_true",
                "ann_cases_med",
                "ar1_med",
                "ar1_trend_tau_med",
                "fp_rate_ar1_ge_055_pct",
                "fp_rate_ar1_ge_065_pct",
                "sync_med",
                "sync_trend_tau_med",
            ]
        ].to_string(index=False)
    )

    # Task 2B
    t2b = time.perf_counter()
    print("\n[3/4] Running Task 2B: Falsification Test 2 (Detectability Floor / False-Negative Stress)...")
    df_t2b = run_task2b_detectability_floor()
    print(f"  Completed Task 2B in {time.perf_counter() - t2b:.1f}s -> ct10_falsification_detectability_floor.csv ({len(df_t2b)} rows)")
    print(
        df_t2b[
            [
                "gen_structure",
                "obs_model",
                "k_disp",
                "p_rep",
                "mean_annual_cases",
                "ar1_r030_med",
                "ar1_r095_med",
                "sep_auc_ge85_vs_le50",
                "sep_auc_ci95_lo",
                "sep_auc_ci95_hi",
            ]
        ].to_string(index=False)
    )

    # Task 3A
    t3a = time.perf_counter()
    print("\n[4/4] Running Task 3A & 3B: 2025-2035 Policy Sensitivity (Pertussis & Measles/Rubella)...")
    df_p = run_task3a_pertussis_sensitivity(sub)
    print(f"  Completed Task 3A in {time.perf_counter() - t3a:.1f}s -> ct10_policy_sensitivity_pertussis.csv ({len(df_p)} rows)")
    lop_p = df_p[df_p["model"] == "MultiModel_LOP_Ensemble"]
    piv_p = lop_p.pivot(index="regime", columns="scenario", values="cases_averted_med")
    ord_p = lop_p.groupby("regime")["ranking_order_str"].first()
    piv_p["ranking"] = ord_p
    print("\n  -- Pertussis LOP Ensemble Median % Cases Averted --")
    print(piv_p.to_string())

    # Task 3B
    t3b = time.perf_counter()
    df_m = run_task3b_measles_sensitivity(sub)
    print(f"\n  Completed Task 3B in {time.perf_counter() - t3b:.1f}s -> ct10_policy_sensitivity_measles.csv ({len(df_m)} rows)")
    lop_m = df_m[df_m["model"] == "MultiModel_LOP_Ensemble"]
    piv_m = lop_m.pivot(index="regime", columns="strategy", values="elim_prob_pct")
    piv_m["MR2_minus_MR1_pp"] = lop_m.groupby("regime")["mr2_minus_mr1_elim_pp"].first()
    piv_m["MR2_dom"] = lop_m.groupby("regime")["mr2_dominates_mr1"].first()
    print("\n  -- Measles/Rubella LOP Ensemble 10-Yr Elimination Probability (%) --")
    print(piv_m.to_string())

    print(f"\nALL 5 TABLES COMPLETED CLEANLY IN {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
