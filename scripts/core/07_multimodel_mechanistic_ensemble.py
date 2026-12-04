"""
Module 7: Four-Model Structural Ensemble (M1-M4) & 2025-2035 Real-World Immunization Decision Hub

Implements a Scenario Modeling Hub-style multi-model framework across four structurally distinct
mechanistic epidemiological model families anchored directly to China's empirical covariates:
  - M1 (31-Province Spatial Metapopulation SIRSV): 2020 Census OD migration network, provincial
       populations/urbanization, UN WPP 2024 Medium birth trajectory (1950-2035), 2020-2022 OxCGRT.
  - M2 (16-Age-Group Contact-Structured Stochastic SEIRV): Prem et al. (2021) China 16x16 contact
       matrix reciprocally balanced with UN WPP 2024 age-group populations (1950-2035), continuous
       cohort aging, capturing Pertussis +6-yr upward age shift and exact age-targeted boosters.
  - M3 (Leaky-aP / Asymptomatic-Carriage Transmission Model; Warfel 2014 / Althouse & Scarpino 2015):
       Explicitly distinguishes clinical disease protection (eps_D) from colonization/transmission
       blocking (eps_T < eps_D), tracking silent asymptomatic carriage (I_A) alongside clinical (I_S).
  - M4 (Stochastic Subcritical Renewal / Negative-Binomial Branching Process; Lloyd-Smith 2005):
       Discrete-time branching dynamics with individual superspreading (dispersion k = 0.25) and
       Poisson external importation sparks near elimination.

Three scientific deliverables:
  Part A: Universal Structural Invariance of the Asymmetric Transcritical Law across M1-M4
          (sweeping R_eff in [0.10, 1.00] -> proves causal AR(1) collapse/slowing is invariant across
          spatial, age-contact, asymptomatic-carriage, and superspreading model structures).
  Part B: Multi-Model Policy Hub 1 — China Pertussis 2025-2035 (M1, M2, M3 + Linear Opinion Pool
          Ensemble Consensus & Variance Decomposition) evaluating China's Jan 2025 6-yr DTaP booster,
          6+12-yr adolescent boosters, 6-yr + maternal Tdap, and next-gen transmission-blocking vaccines.
  Part C: Multi-Model Policy Hub 2 — Post-Desynchronization Measles & Rubella Elimination 2025-2035
          (M1, M2, M4 + Linear Opinion Pool Consensus) quantifying 10-year sustained elimination
          probability and cumulative cases averted under status quo, delayed endemic catch-up,
          immediate uniform catch-up, and targeted hub/pocket catch-up.
"""

import sqlite3
import warnings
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


def gaussian_detrend_1d(y_log: np.ndarray, mos: np.ndarray, sigma_mo: float = 18.0) -> np.ndarray:
    tr = ndimage.gaussian_filter1d(y_log, sigma=sigma_mo, mode="nearest")
    res = y_log - tr
    for mo in range(1, 13):
        mk = mos == mo
        if mk.sum() >= 2:
            res[mk] -= np.mean(res[mk])
    return res


def compute_ar1_spearman(mo_counts: np.ndarray, mos: np.ndarray) -> float:
    if np.sum(mo_counts) < 12:
        return np.nan
    r = gaussian_detrend_1d(np.log1p(mo_counts.astype(float)), mos, sigma_mo=18.0)
    if np.std(r) < 1e-9:
        return np.nan
    return float(stats.spearmanr(r[:-1], r[1:])[0])


def load_empirical_substrates():
    """Load real 31-province OD network, Prem 2021 16-age contact matrix, and UN WPP 2024 (1950-2035)."""
    # 1. 31-province substrate from SQLite
    conn = sqlite3.connect(DB_PATH)
    df_prov = pd.read_sql_query(
        "SELECT adcode, location, population_latitude_2010 AS lat, population_longitude_2010 AS lon FROM dim_province WHERE scope='province' ORDER BY adcode",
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
        "SELECT hukou_adcode, residence_adcode, persons FROM mobility_census_od WHERE year = 2020 AND structural_diagonal = 0",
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
    u_monthly = df_ox.pivot(index="m_idx", columns="adcode", values="stringency_mean").reindex(columns=adcodes).fillna(50.0).values / 100.0
    conn.close()

    # 2. Prem et al. (2021) China 16x16 contact matrix (0-4, 5-9, ..., 75+)
    df_c = pd.read_csv(CONTACT_CSV)
    df_c = df_c[(df_c["setting"] == "overall") & (df_c["location_contact"] == "all")].copy()
    C_raw = df_c.pivot(index="age_contactor_order", columns="age_contactee_order", values="mean_contacts").sort_index(axis=0).sort_index(axis=1).values
    assert C_raw.shape == (16, 16)

    # 3. UN WPP 2024 Medium demographic & 16-age-band population (1950-2035)
    df_demo = pd.read_csv(WPP_DEMO_CSV)
    df_demo = df_demo[(df_demo["variant"] == "Medium") & (df_demo["year"].between(1950, 2035))].sort_values("year").set_index("year")
    cbr_1950_2035 = df_demo["cbr_per_1000"].values.astype(float) / 1000.0
    pop_1950_2035 = df_demo["pop_july1_persons"].values.astype(float)

    df_age = pd.read_csv(WPP_AGE_CSV)
    df_age = df_age[(df_age["variant"] == "Medium") & (~df_age["is_age_total"]) & (df_age["year"].isin([2020, 2025, 2030, 2035]))].copy()

    # Map surveillance age groups into 16 standard 5-year Prem bands: 0-4, 5-9, 10-14, ..., 75+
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
    for yr in [2020, 2025, 2030, 2035]:
        g = df_age[df_age["year"] == yr].groupby("band")["pop_total_persons"].sum().reindex(range(16)).values.astype(float)
        age_pop_by_yr[yr] = g / g.sum()

    # Reciprocally balance Prem contact matrix C_ab using 2020 China age shares so N_a * C_ab = N_b * C_ba
    w2020 = age_pop_by_yr[2020]
    C_bal = np.zeros_like(C_raw)
    for a in range(16):
        for b in range(16):
            C_bal[a, b] = 0.5 * (C_raw[a, b] + C_raw[b, a] * (w2020[b] / max(w2020[a], 1e-9)))
    # Spectral radius of C_bal (dominant eigenvalue) for exact R_eff scaling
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
        cbr_1950_2035=cbr_1950_2035,
        pop_1950_2035=pop_1950_2035,
        age_shares=age_pop_by_yr,
    )


# =============================================================================
# PART A: STRUCTURAL INVARIANCE OF THE ASYMMETRIC TRANSCRITICAL LAW (M1-M4)
# =============================================================================
def _hawkes_inc_ar1(rf: float, gamma: float = 18.0) -> float:
    """Exact strictly subcritical (R_eff < 1) binned-incidence linear birth-death / Hawkes lag-1 autocorrelation."""
    if rf >= 1.0:
        return np.nan
    u = gamma * (1.0 - rf) * (1.0 / 12.0)
    w = rf * (2.0 - rf)
    return float((0.5 * w * (1.0 - np.exp(-u)) ** 2) / (u - w * (1.0 - np.exp(-u))))


def run_part_a_structural_invariance(sub, rng):
    """
    Sweep R_eff across [0.10, 1.00] in four structurally distinct mechanistic models:
      M1: 31-Province Spatial Metapopulation (from ct4_asymmetric_transcritical_law.csv)
      M2: 16-Age-Group Contact-Structured Stochastic SEIRV (Prem 2021 matrix)
      M3: Leaky-aP / Asymptomatic-Carriage Transmission Model (observed clinical cases only!)
      M4: Negative-Binomial Stochastic Renewal / Branching Process (superspreading k = 0.25)
    """
    df_m1 = pd.read_csv(OUT_DIR / "ct4_asymmetric_transcritical_law.csv")
    reff_grid = np.sort(df_m1[df_m1["reff"] <= 1.0]["reff"].values.astype(float))
    rows = []

    # Pull M1 points cleanly from ct4 table
    for rf in reff_grid:
        m = df_m1[np.isclose(df_m1["reff"], rf, atol=0.005)]
        if len(m) > 0:
            r = m.iloc[0]
            rows.append(dict(
                model="M1_Spatial_Metapop", reff=rf,
                ar1_theory=float(r["ar1_theory"]) if pd.notna(r["ar1_theory"]) else np.nan,
                ar1_med=float(r["ar1_sim_med"]),
                ar1_lo=float(r["ar1_sim_lo"]),
                ar1_hi=float(r["ar1_sim_hi"]),
            ))

    gamma = 18.0  # 1/20 days = 18/yr
    dt = 1.0 / 24.0
    mos_obs = np.tile(np.arange(1, 13), 8)  # 8-yr observation = 96 months after 4-yr burn-in
    n_ens = 24
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    w_age = sub["age_shares"][2020]
    N_age = np.maximum(np.round(w_age * 4.0e7), 100000.0)

    # --- M2: 16-Age-Group Contact-Structured Stochastic SEIRV ---
    p_e2i = 1.0 - np.exp(-36.0 * dt)   # ~10-day latent period
    p_rec = 1.0 - np.exp(-gamma * dt)
    gamma_disc = p_rec / dt  # exact discrete-time recovery rate calibration matching binomial p_rec
    for rf in reff_grid:
        ar1_list = []
        # Exact discrete-time NGM calibration: beta0 * C_ab / gamma_disc has spectral radius = rf when S_a/N_a = s_cap
        s_cap = 0.25
        beta_scale = (rf * gamma_disc) / (s_cap * eig_C)
        S = np.tile(np.round(N_age * s_cap).astype(np.int64), (n_ens, 1))
        E = np.full((n_ens, 16), 8, dtype=np.int64)
        I = np.full((n_ens, 16), 12, dtype=np.int64)
        eps = np.zeros((n_ens, 1))
        mo_inc = np.zeros((n_ens, 12 * 12), dtype=np.int64)

        for step in range(12 * 24):
            yr_f = step * dt
            eps = 0.65 * eps + np.sqrt(1 - 0.65 ** 2) * 0.14 * rng.standard_normal((n_ens, 1))
            seas = 1.0 + 0.14 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            # Force of infection via Prem 16x16 contact matrix
            prev_b = I / N_age[None, :]
            foi = beta_scale * seas * np.exp(np.clip(eps, -0.5, 0.5)) * (prev_b @ C_prem.T) + 12.0 / N_age[None, :]
            p_inf = 1.0 - np.exp(-np.maximum(foi, 0.0) * dt)
            new_e = rng.binomial(S, np.clip(p_inf, 0.0, 1.0))
            new_i = rng.binomial(E, p_e2i)
            rec = rng.binomial(I, p_rec)
            E = np.maximum(0, E + new_e - new_i)
            I = np.maximum(0, I + new_i - rec)
            # Quasi-stationary susceptible pool anchored at s_cap
            S = np.maximum(0, np.round(S - new_e + 0.22 * (N_age[None, :] * s_cap - S)).astype(np.int64))
            mo_inc[:, step // 2] += new_i.sum(axis=1)

        for e_i in range(n_ens):
            ar1_list.append(compute_ar1_spearman(mo_inc[e_i, 48:], mos_obs))
        ar1_arr = np.array([v for v in ar1_list if np.isfinite(v)])
        rows.append(dict(
            model="M2_AgeContact_SEIRV", reff=rf,
            ar1_theory=_hawkes_inc_ar1(rf, gamma),
            ar1_med=float(np.median(ar1_arr)),
            ar1_lo=float(np.percentile(ar1_arr, 10)),
            ar1_hi=float(np.percentile(ar1_arr, 90)),
        ))

    # --- M3: Leaky-aP / Asymptomatic-Carriage Model (AR1 observed ONLY on noisy clinical cases!) ---
    # 70% of effective susceptibility resides in leaky-vaccinated V_L that yields asymptomatic carriage I_A
    # (clinical reporting rho_S = 0.25, asymptomatic reporting rho_A = 0.03, rel transmissibility theta_A = 0.65)
    N_tot = 4.0e7
    theta_A = 0.65
    rho_S = 0.25
    rho_A = 0.03
    for rf in reff_grid:
        ar1_list = []
        s_frac = 0.08
        vl_frac = 0.28
        # Exact discrete-time R_eff = (beta/gamma_disc) * (s_frac + theta_A * vl_frac)
        beta_m3 = (rf * gamma_disc) / (s_frac + theta_A * vl_frac)
        S = np.full(n_ens, int(N_tot * s_frac), dtype=np.int64)
        VL = np.full(n_ens, int(N_tot * vl_frac), dtype=np.int64)
        IS = np.full(n_ens, 40, dtype=np.int64)
        IA = np.full(n_ens, 100, dtype=np.int64)
        eps = np.zeros(n_ens)
        mo_obs_clin = np.zeros((n_ens, 12 * 12), dtype=np.int64)

        for step in range(12 * 24):
            yr_f = step * dt
            eps = 0.65 * eps + np.sqrt(1 - 0.65 ** 2) * 0.14 * rng.standard_normal(n_ens)
            seas = 1.0 + 0.14 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            lam = beta_m3 * seas * np.exp(np.clip(eps, -0.5, 0.5)) * ((IS + theta_A * IA) / N_tot) + 180.0 / N_tot
            p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
            new_is = rng.binomial(S, np.clip(p_inf, 0.0, 1.0))
            new_ia = rng.binomial(VL, np.clip(p_inf, 0.0, 1.0))
            rec_s = rng.binomial(IS, p_rec)
            rec_a = rng.binomial(IA, p_rec)
            IS = np.maximum(0, IS + new_is - rec_s)
            IA = np.maximum(0, IA + new_ia - rec_a)
            S = np.maximum(0, np.round(S - new_is + 0.22 * (N_tot * s_frac - S)).astype(np.int64))
            VL = np.maximum(0, np.round(VL - new_ia + 0.22 * (N_tot * vl_frac - VL)).astype(np.int64))
            # Observe ONLY reported clinical notifications (heavily filtered!)
            obs_clin = rng.binomial(new_is, rho_S) + rng.binomial(new_ia, rho_A)
            mo_obs_clin[:, step // 2] += obs_clin

        for e_i in range(n_ens):
            ar1_list.append(compute_ar1_spearman(mo_obs_clin[e_i, 48:], mos_obs))
        ar1_arr = np.array([v for v in ar1_list if np.isfinite(v)])
        rows.append(dict(
            model="M3_LeakyAP_Asymptomatic", reff=rf,
            ar1_theory=_hawkes_inc_ar1(rf, gamma),
            ar1_med=float(np.median(ar1_arr)),
            ar1_lo=float(np.percentile(ar1_arr, 10)),
            ar1_hi=float(np.percentile(ar1_arr, 90)),
        ))

    # --- M4: Stochastic Subcritical Renewal / Negative-Binomial Branching Process (k = 0.25 superspreading) ---
    # Biweekly generation steps (approx mean serial interval ~15-20d) aggregated monthly!
    k_disp = 0.25
    n_ens_m4 = 40
    for rf in reff_grid:
        ar1_list = []
        # Generation step = biweekly (dt = 1/24 yr); total steps = 12 * 24
        inc_bw = np.zeros((n_ens_m4, 12 * 24), dtype=np.int64)
        inc_bw[:, 0] = 35
        inc_bw[:, 1] = 35
        eps = np.zeros(n_ens_m4)
        for step in range(2, 12 * 24):
            yr_f = step * dt
            eps = 0.60 * eps + np.sqrt(1 - 0.60 ** 2) * 0.12 * rng.standard_normal(n_ens_m4)
            seas = 1.0 + 0.12 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            # Effective infectious parents from lag 1 (0.75) and lag 2 (0.25) biweekly steps
            parents = np.round(0.75 * inc_bw[:, step - 1] + 0.25 * inc_bw[:, step - 2]).astype(np.int64)
            r_step = np.clip(rf * seas * np.exp(np.clip(eps, -0.4, 0.4)), 0.01, 1.03)
            # Exact sum of `parents` i.i.d. NegBin(mean=r_step, disp=k_disp) is NegBin(mean=parents*r_step, disp=parents*k_disp)
            # Sample via Gamma-Poisson mixture: lam ~ Gamma(shape=parents*k, scale=r_step/k), Z ~ Poisson(lam)
            sec = np.zeros(n_ens_m4, dtype=np.int64)
            nz = parents > 0
            if np.any(nz):
                shape = parents[nz] * k_disp
                scale = r_step[nz] / k_disp
                lam_g = rng.gamma(shape, scale)
                sec[nz] = rng.poisson(np.minimum(lam_g, 1e6))
            imp = rng.poisson(14.0, size=n_ens_m4)
            inc_bw[:, step] = sec + imp

        mo_m4 = inc_bw.reshape(n_ens_m4, 12 * 12, 2).sum(axis=2)
        for e_i in range(n_ens_m4):
            ar1_list.append(compute_ar1_spearman(mo_m4[e_i, 48:], mos_obs))
        ar1_arr = np.array([v for v in ar1_list if np.isfinite(v)])
        rows.append(dict(
            model="M4_NegBin_Branching", reff=rf,
            ar1_theory=_hawkes_inc_ar1(rf, gamma),
            ar1_med=float(np.median(ar1_arr)),
            ar1_lo=float(np.percentile(ar1_arr, 10)),
            ar1_hi=float(np.percentile(ar1_arr, 90)),
        ))

    df_inv = pd.DataFrame(rows)
    df_inv.to_csv(OUT_DIR / "ct7_multimodel_structural_invariance.csv", index=False)
    return df_inv


# =============================================================================
# PART B: MULTI-MODEL POLICY HUB 1 — CHINA PERTUSSIS 2025-2035 (M1, M2, M3 + LOP)
# =============================================================================
def run_part_b_pertussis_2025_2035(sub, rng):
    """
    Evaluate 5 real-world 2025-2035 pertussis immunization policies across 3 structurally distinct
    mechanistic models (M1 Spatial Metapopulation, M2 16-Age-Group Contact SEIRV on Prem 2021 +
    UN WPP 2024 1950-2035, M3 Leaky-aP Asymptomatic Carriage) + Multi-Model Linear Opinion Pool:
      P0: Pre-2025 baseline (4 infant/toddler aP doses only)
      P1: China Jan 2025 national schedule (+ routine 6-year-old DTaP booster)
      P2: 6-yr + 12-yr adolescent booster
      P3: 6-yr + maternal Tdap (newborn/household protection)
      P4: Next-generation transmission-blocking durable vaccine (infant + 6-yr)
    """
    n_ens = 48
    dt = 1.0 / 24.0
    gamma = 17.5  # ~21-day infectious period
    p_rec = 1.0 - np.exp(-gamma * dt)
    cbr = sub["cbr_1950_2035"]  # index 0 = 1950, index 75 = 2025, index 85 = 2035
    u_ox = sub["u_monthly"]     # 36 months (2020-2022) x 31 provinces
    u_nat_mo = u_ox.mean(axis=1)

    scenarios = [
        "P0_Pre2025_Baseline",
        "P1_China2025_6yr_DTaP",
        "P2_6yr_Plus_12yr_Adol",
        "P3_6yr_Plus_Maternal_Tdap",
        "P4_NextGen_TransBlocking",
    ]
    all_runs = []

    # -------------------------------------------------------------------------
    # MODEL M1: 31-Province Spatial Metapopulation SIRSV (2000-2035; eval 2025-2035)
    # Distinguishes durable natural/wP immunity (R, slow waning 0.015/yr) from
    # waning aP immunity (V_aP, waning 0.16/yr post-2008) so only post-2008 birth
    # cohorts accumulate waning susceptibility, matching real cohort epidemiology!
    # -------------------------------------------------------------------------
    W = sub["W"]
    N_prov = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    urb_z = sub["urb_z"]
    n_p = 31

    def sim_m1_pertussis(scen: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 36  # 2000-2035
        # In 2000 (end of wP era): 92% hold durable wP/natural immunity (R), 8% susceptible (S)
        S = np.tile(np.round(N_prov * 0.080).astype(np.int64), (n_ens, 1))
        V_ap = np.zeros((n_ens, n_p), dtype=np.int64)
        I = np.full((n_ens, n_p), 12, dtype=np.int64)
        R = np.maximum(0, np.tile(np.round(N_prov).astype(np.int64), (n_ens, 1)) - S - V_ap - I)
        eps = np.zeros((n_ens, n_p))
        ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
        R0_p = 11.5 * np.exp(0.10 * urb_z)

        for step in range(n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2000 + yr_i
            mo_i = (step % 24) // 2
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            omega_ap = 0.160
            boost_to_ap = 0.0
            boost_to_dur = 0.0
            if yr_abs >= 2025:
                if scen == "P1_China2025_6yr_DTaP":
                    # 6-yr DTaP booster re-vaccinates waning pediatric S cohort (~16% of S/yr)
                    boost_to_ap = 0.075
                    omega_ap = 0.135
                elif scen == "P2_6yr_Plus_12yr_Adol":
                    boost_to_ap = 0.135
                    omega_ap = 0.110
                elif scen == "P3_6yr_Plus_Maternal_Tdap":
                    boost_to_ap = 0.105
                    omega_ap = 0.120
                elif scen == "P4_NextGen_TransBlocking":
                    # Next-generation durable transmission-blocking vaccine upgrades both births & 6-yr boosters to R-like durability
                    boost_to_dur = 0.130
                    omega_ap = 0.160

            npi_mult = np.ones((1, n_p))
            if 2020 <= yr_abs <= 2022:
                m_ox = (yr_abs - 2020) * 12 + mo_i
                npi_mult = np.clip(1.0 - 0.62 * u_ox[m_ox][None, :], 0.28, 1.0)

            eps = 0.62 * eps + np.sqrt(1 - 0.62 ** 2) * 0.12 * r_loc.standard_normal((n_ens, n_p))
            seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
            prev_loc = I / N_prov[None, :]
            prev_eff = 0.96 * prev_loc + 0.04 * (prev_loc @ W.T)
            lam = (R0_p[None, :] * gamma * seas * npi_mult * np.exp(np.clip(eps, -0.5, 0.5))) * prev_eff + 5.0 / N_prov[None, :]
            p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)

            new_i = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
            rec = r_loc.binomial(I, p_rec)
            wane_ap = r_loc.binomial(V_ap, 1.0 - np.exp(-omega_ap * dt))
            wane_r = r_loc.binomial(R, 1.0 - np.exp(-0.015 * dt))  # slow waning of wP/natural/next-gen immunity

            births = r_loc.poisson(N_prov[None, :] * mu_b * dt)
            if yr_abs < 2008 or (yr_abs >= 2025 and scen == "P4_NextGen_TransBlocking"):
                b_dur = r_loc.binomial(births, 0.91)
                b_ap = np.zeros_like(births)
                b_sus = births - b_dur
            else:
                b_dur = np.zeros_like(births)
                b_ap = r_loc.binomial(births, 0.92)
                b_sus = births - b_ap

            rem_s = np.maximum(0, S - new_i)
            bst_ap = r_loc.binomial(rem_s, 1.0 - np.exp(-boost_to_ap * dt)) if boost_to_ap > 0 else 0
            bst_dur = r_loc.binomial(np.maximum(0, rem_s - bst_ap), 1.0 - np.exp(-boost_to_dur * dt)) if boost_to_dur > 0 else 0
            upg_ap = r_loc.binomial(np.maximum(0, V_ap - wane_ap), 1.0 - np.exp(-0.14 * dt)) if (yr_abs >= 2025 and scen == "P4_NextGen_TransBlocking") else 0

            d_s = r_loc.binomial(np.maximum(0, rem_s - bst_ap - bst_dur), 1.0 - np.exp(-mu_b * dt))
            d_v = r_loc.binomial(np.maximum(0, V_ap - wane_ap - upg_ap), 1.0 - np.exp(-mu_b * dt))
            d_r = r_loc.binomial(np.maximum(0, R - wane_r), 1.0 - np.exp(-mu_b * dt))

            S = np.maximum(0, rem_s - bst_ap - bst_dur - d_s + wane_ap + wane_r + b_sus)
            V_ap = np.maximum(0, V_ap - wane_ap - upg_ap - d_v + bst_ap + b_ap)
            I = np.maximum(0, I + new_i - rec)
            R = np.maximum(0, R - wane_r - d_r + rec + bst_dur + upg_ap + b_dur)
            ann_cases[:, yr_i] += new_i.sum(axis=1)

        return ann_cases[:, 25:]  # 2025-2035

    # -------------------------------------------------------------------------
    # MODEL M2: 16-Age-Group Contact-Structured SEIRV (Prem 2021 Matrix + UN WPP 2024)
    # Pre-2008 cohorts hold durable wP/natural immunity (R); post-2008 births receive
    # waning aP immunity (V_ap) that erodes as cohorts enter primary school (5-9) and
    # adolescence (10-14), naturally reproducing China's observed +6-yr upward age shift!
    # -------------------------------------------------------------------------
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    w_2025 = sub["age_shares"][2025]
    N_age = np.maximum(np.round(w_2025 * 5.0e7), 150000.0)
    age_mid = np.array([2.0, 7.0, 12.0, 17.0, 22.0, 27.0, 32.0, 37.0, 42.0, 47.0, 52.0, 57.0, 62.0, 67.0, 72.0, 79.0])
    p_e2i = 1.0 - np.exp(-36.0 * dt)
    p_age_step = 1.0 - np.exp(-0.20 * dt)
    # Age-specific clinical reporting weights matching China NNDRS pediatric ascertainment
    # (infants 0-4 highest clinical recognition; school-age 5-14 moderate; adults largely subclinical/untested)
    rep_w = np.array([1.00, 0.55, 0.30, 0.06, 0.008, 0.006, 0.006, 0.005, 0.005, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004, 0.004])

    m2_age_validation = {}

    def sim_m2_pertussis(scen: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 36  # 2000-2035
        # In 2000 (end of wP era): adults hold strong historical wP/natural immunity (s0=0.012),
        # while infants 0-4 carry unimmunized/pre-dose susceptibility (s0=0.14) -> early cases concentrate in infants!
        s0_vec = np.array([0.14, 0.04, 0.02, 0.015, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012, 0.012])
        S = np.tile(np.round(N_age * s0_vec).astype(np.int64), (n_ens, 1))
        V_ap = np.zeros((n_ens, 16), dtype=np.int64)  # aP starts strictly in 2008!
        E = np.full((n_ens, 16), 3, dtype=np.int64)
        I = np.full((n_ens, 16), 4, dtype=np.int64)
        R = np.maximum(0, np.tile(np.round(N_age).astype(np.int64), (n_ens, 1)) - S - V_ap - E - I)
        eps = np.zeros((n_ens, 1))
        ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
        ann_age_sum = np.zeros((n_ens, n_yrs), dtype=float)

        beta_m2 = (14.0 * gamma) / eig_C

        for step in range(n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2000 + yr_i
            mo_i = (step % 24) // 2
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            npi_vec = np.ones((1, 16))
            if 2020 <= yr_abs <= 2022:
                m_ox = (yr_abs - 2020) * 12 + mo_i
                s_val = u_nat_mo[m_ox]
                npi_vec[0, :] = np.clip(1.0 - 0.55 * s_val, 0.32, 1.0)
                npi_vec[0, 1:4] = np.clip(1.0 - 0.74 * s_val, 0.20, 1.0)

            eps = 0.62 * eps + np.sqrt(1 - 0.62 ** 2) * 0.11 * r_loc.standard_normal((n_ens, 1))
            seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
            prev_b = I / N_age[None, :]
            foi = (beta_m2 * seas * np.exp(np.clip(eps, -0.5, 0.5)) * npi_vec) * (prev_b @ C_prem.T) + 4.0 / N_age[None, :]
            if yr_abs >= 2025 and scen == "P3_6yr_Plus_Maternal_Tdap":
                foi[:, 0] *= 0.65  # maternal antibody protection for infants 0-4

            p_inf = 1.0 - np.exp(-np.maximum(foi, 0.0) * dt)
            new_e = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
            new_i = r_loc.binomial(E, p_e2i)
            rec = r_loc.binomial(I, p_rec)
            # aP protection wanes rapidly (mean ~5.5 yr -> peaks right at primary school age 5-9!)
            wane_ap = r_loc.binomial(V_ap, 1.0 - np.exp(-0.18 * dt))
            # Durable wP / natural / next-gen immunity wanes very slowly (~65 yr)
            wane_r = r_loc.binomial(R, 1.0 - np.exp(-0.015 * dt))

            S = np.maximum(0, S - new_e + wane_ap + wane_r)
            V_ap = np.maximum(0, V_ap - wane_ap)
            E = np.maximum(0, E + new_e - new_i)
            I = np.maximum(0, I + new_i - rec)
            R = np.maximum(0, R - wane_r + rec)

            # Continuous cohort aging across 16 five-year bands
            ag_S = r_loc.binomial(S, p_age_step)
            ag_V = r_loc.binomial(V_ap, p_age_step)
            ag_R = r_loc.binomial(R, p_age_step)
            S -= ag_S
            V_ap -= ag_V
            R -= ag_R

            births_tot = r_loc.poisson(N_age.sum() * mu_b * dt, size=n_ens)
            if yr_abs < 2008 or (yr_abs >= 2025 and scen == "P4_NextGen_TransBlocking"):
                b_dur = r_loc.binomial(births_tot, 0.90)
                S[:, 0] += (births_tot - b_dur)
                R[:, 0] += b_dur
            else:
                b_ap = r_loc.binomial(births_tot, 0.92)
                S[:, 0] += (births_tot - b_ap)
                V_ap[:, 0] += b_ap

            for a in range(15):
                in_s = ag_S[:, a].copy()
                in_v = ag_V[:, a].copy()
                in_r = ag_R[:, a].copy()
                if yr_abs >= 2025:
                    # Transition 0->1 (age 5-6 = China Jan 2025 6-year-old DTaP booster!)
                    if a == 0 and scen in ["P1_China2025_6yr_DTaP", "P2_6yr_Plus_12yr_Adol", "P3_6yr_Plus_Maternal_Tdap", "P4_NextGen_TransBlocking"]:
                        if scen == "P4_NextGen_TransBlocking":
                            b_s = r_loc.binomial(in_s, 0.90 * 0.92)
                            b_v = r_loc.binomial(in_v, 0.90 * 0.92)
                            in_s -= b_s; in_v -= b_v; in_r += (b_s + b_v)
                        else:
                            b_s = r_loc.binomial(in_s, 0.90 * 0.85)
                            in_s -= b_s; in_v += b_s
                    # Transition 1->2 (age 10-12 = 12-year-old adolescent booster!)
                    if a == 1 and scen == "P2_6yr_Plus_12yr_Adol":
                        b12 = r_loc.binomial(in_s, 0.85 * 0.85)
                        in_s -= b12; in_v += b12
                    # Maternal Tdap at childbearing entry (bands 4-5, ages 20-29)
                    if a in [3, 4] and scen == "P3_6yr_Plus_Maternal_Tdap":
                        bm = r_loc.binomial(in_s, 0.38 * 0.82)
                        in_s -= bm; in_v += bm
                S[:, a + 1] += in_s
                V_ap[:, a + 1] += in_v
                R[:, a + 1] += in_r

            # One-time catch-up / ongoing school-entry booster for already-aged 5-9 cohort in 2025-2026 under P1-P4
            if 2025 <= yr_abs <= 2026 and scen in ["P1_China2025_6yr_DTaP", "P2_6yr_Plus_12yr_Adol", "P3_6yr_Plus_Maternal_Tdap", "P4_NextGen_TransBlocking"]:
                c_rate = 0.35 if scen == "P4_NextGen_TransBlocking" else 0.25
                cu = r_loc.binomial(S[:, 1], 1.0 - np.exp(-c_rate * dt))
                S[:, 1] -= cu
                if scen == "P4_NextGen_TransBlocking":
                    R[:, 1] += cu
                else:
                    V_ap[:, 1] += cu
            if 2025 <= yr_abs <= 2026 and scen == "P2_6yr_Plus_12yr_Adol":
                cu12 = r_loc.binomial(S[:, 2], 1.0 - np.exp(-0.22 * dt))
                S[:, 2] -= cu12; V_ap[:, 2] += cu12

            rep_i = new_i * rep_w[None, :]
            ann_cases[:, yr_i] += rep_i.sum(axis=1)
            ann_age_sum[:, yr_i] += (rep_i * age_mid[None, :]).sum(axis=1)

        if scen == "P0_Pre2025_Baseline":
            # Compare mean age in wP/early-aP baseline (2005-2009) vs 2023-2024 resurgence!
            age_early = float(np.median(ann_age_sum[:, 5:10].sum(axis=1) / np.maximum(ann_cases[:, 5:10].sum(axis=1), 1.0)))
            age_2024 = float(np.median(ann_age_sum[:, 23:25].sum(axis=1) / np.maximum(ann_cases[:, 23:25].sum(axis=1), 1.0)))
            m2_age_validation["early_mean_age"] = round(age_early, 2)
            m2_age_validation["resurg_2023_24_mean_age"] = round(age_2024, 2)
            m2_age_validation["delta_age_yr"] = round(age_2024 - age_early, 2)

        return ann_cases[:, 25:]

    # -------------------------------------------------------------------------
    # MODEL M3: Leaky-aP / Asymptomatic-Carriage Transmission Model (Warfel 2014 / Althouse 2015)
    # Pre-2008 wP & P4 next-gen confer sterilizing immunity (R); post-2008 aP confers
    # leaky clinical protection (V_leak -> asymptomatic carriage I_A that still transmits!)
    # -------------------------------------------------------------------------
    N_m3 = 5.0e7

    def sim_m3_pertussis(scen: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 36  # 2000-2035
        S = np.full(n_ens, int(N_m3 * 0.080), dtype=np.int64)
        V_leak = np.zeros(n_ens, dtype=np.int64)
        IS = np.full(n_ens, 80, dtype=np.int64)
        IA = np.full(n_ens, 30, dtype=np.int64)
        R = np.maximum(0, int(N_m3) - S - V_leak - IS - IA)  # durable sterilizing wP / natural immunity
        eps = np.zeros(n_ens)
        ann_clin_cases = np.zeros((n_ens, n_yrs), dtype=float)
        R0_m3 = 11.8

        for step in range(n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2000 + yr_i
            mo_i = (step % 24) // 2
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            theta_A = 0.62
            leak_sus = 0.62  # V_leak blocks clinical disease but allows 62% relative asymptomatic colonization!
            omega_leak = 0.165
            boost_to_leak = 0.0
            boost_to_ster = 0.0

            if yr_abs >= 2025:
                if scen == "P1_China2025_6yr_DTaP":
                    # Acellular booster shifts S -> V_leak (cuts symptomatic I_S, weak effect on I_A circulation!)
                    boost_to_leak = 0.065
                    boost_to_ster = 0.015
                elif scen == "P2_6yr_Plus_12yr_Adol":
                    boost_to_leak = 0.115
                    boost_to_ster = 0.025
                elif scen == "P3_6yr_Plus_Maternal_Tdap":
                    boost_to_leak = 0.095
                    boost_to_ster = 0.020
                elif scen == "P4_NextGen_TransBlocking":
                    boost_to_ster = 0.135

            npi_m = 1.0
            if 2020 <= yr_abs <= 2022:
                m_ox = (yr_abs - 2020) * 12 + mo_i
                npi_m = float(np.clip(1.0 - 0.62 * u_nat_mo[m_ox], 0.28, 1.0))

            eps = 0.62 * eps + np.sqrt(1 - 0.62 ** 2) * 0.12 * r_loc.standard_normal(n_ens)
            seas = 1.0 + 0.18 * np.cos(2.0 * np.pi * (yr_f - 0.35))
            lam = R0_m3 * gamma * seas * npi_m * np.exp(np.clip(eps, -0.5, 0.5)) * ((IS + theta_A * IA) / N_m3) + 80.0 / N_m3
            p_inf_s = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
            p_inf_l = 1.0 - np.exp(-np.maximum(leak_sus * lam, 0.0) * dt)

            new_is = r_loc.binomial(S, np.clip(p_inf_s, 0.0, 1.0))
            new_ia = r_loc.binomial(V_leak, np.clip(p_inf_l, 0.0, 1.0))
            rec_s = r_loc.binomial(IS, p_rec)
            rec_a = r_loc.binomial(IA, p_rec)

            wane_leak = r_loc.binomial(V_leak, 1.0 - np.exp(-omega_leak * dt))
            wane_r = r_loc.binomial(R, 1.0 - np.exp(-0.015 * dt))

            births = r_loc.poisson(N_m3 * mu_b * dt, size=n_ens)
            if yr_abs < 2008 or (yr_abs >= 2025 and scen == "P4_NextGen_TransBlocking"):
                b_ster = r_loc.binomial(births, 0.90)
                b_leak = np.zeros_like(births)
            else:
                b_ster = r_loc.binomial(births, 0.22)
                b_leak = r_loc.binomial(births - b_ster, 0.88)
            b_sus = births - b_ster - b_leak

            rem_s = np.maximum(0, S - new_is)
            bst_ster = r_loc.binomial(rem_s, 1.0 - np.exp(-boost_to_ster * dt)) if boost_to_ster > 0 else 0
            bst_leak = r_loc.binomial(np.maximum(0, rem_s - bst_ster), 1.0 - np.exp(-boost_to_leak * dt)) if boost_to_leak > 0 else 0
            upg_leak = r_loc.binomial(np.maximum(0, V_leak - new_ia - wane_leak), 1.0 - np.exp(-0.14 * dt)) if (yr_abs >= 2025 and scen == "P4_NextGen_TransBlocking") else 0

            d_s = r_loc.binomial(np.maximum(0, rem_s - bst_ster - bst_leak), 1.0 - np.exp(-mu_b * dt))
            d_vl = r_loc.binomial(np.maximum(0, V_leak - new_ia - wane_leak - upg_leak), 1.0 - np.exp(-mu_b * dt))
            d_r = r_loc.binomial(np.maximum(0, R - wane_r), 1.0 - np.exp(-mu_b * dt))

            S = np.maximum(0, rem_s - bst_ster - bst_leak - d_s + wane_leak + wane_r + b_sus)
            V_leak = np.maximum(0, V_leak - new_ia - wane_leak - upg_leak - d_vl + bst_leak + b_leak)
            IS = np.maximum(0, IS + new_is - rec_s)
            IA = np.maximum(0, IA + new_ia - rec_a)
            R = np.maximum(0, R - wane_r - d_r + rec_s + rec_a + bst_ster + upg_leak + b_ster)

            ann_clin_cases[:, yr_i] += (0.30 * new_is + 0.02 * new_ia)

        return ann_clin_cases[:, 25:]

    # Execute all 3 mechanistic models across all 5 scenarios (paired common seeds per model for clean counterfactuals!)
    model_fns = [
        ("M1_Spatial_Metapop", sim_m1_pertussis, 41000),
        ("M2_AgeContact_SEIRV", sim_m2_pertussis, 42000),
        ("M3_LeakyAP_Asymptomatic", sim_m3_pertussis, 43000),
    ]
    model_averted_draws = {sc: {} for sc in scenarios if sc != "P0_Pre2025_Baseline"}
    traj_rows = []

    for m_name, fn, base_seed in model_fns:
        base_mat = fn("P0_Pre2025_Baseline", base_seed)  # shape (n_ens, 11)
        base_cum = base_mat.sum(axis=1)
        base_2025_scale = max(float(np.median(base_mat[:, 0])), 1.0)

        for yr_k in range(11):
            norm_vals = base_mat[:, yr_k] / base_2025_scale
            traj_rows.append(dict(
                model=m_name, scenario="P0_Pre2025_Baseline", year=2025 + yr_k,
                rel_inc_med=round(float(np.median(norm_vals)), 4),
                rel_inc_lo=round(float(np.percentile(norm_vals, 5)), 4),
                rel_inc_hi=round(float(np.percentile(norm_vals, 95)), 4),
            ))

        for sc in scenarios[1:]:
            sc_mat = fn(sc, base_seed)  # paired common random seed!
            sc_cum = sc_mat.sum(axis=1)
            averted_pct = 100.0 * (1.0 - sc_cum / np.maximum(base_cum, 1.0))
            model_averted_draws[sc][m_name] = averted_pct
            all_runs.append(dict(
                model=m_name,
                scenario=sc,
                cases_averted_med=round(float(np.median(averted_pct)), 2),
                cases_averted_mean=round(float(np.mean(averted_pct)), 2),
                ci90_lo=round(float(np.percentile(averted_pct, 5)), 2),
                ci90_hi=round(float(np.percentile(averted_pct, 95)), 2),
                between_model_var_share=np.nan,
            ))
            for yr_k in range(11):
                norm_vals = sc_mat[:, yr_k] / base_2025_scale
                traj_rows.append(dict(
                    model=m_name, scenario=sc, year=2025 + yr_k,
                    rel_inc_med=round(float(np.median(norm_vals)), 4),
                    rel_inc_lo=round(float(np.percentile(norm_vals, 5)), 4),
                    rel_inc_hi=round(float(np.percentile(norm_vals, 95)), 4),
                ))

    # Multi-Model Equal-Weighted Linear Opinion Pool (LOP) Consensus + Variance Decomposition
    for sc in scenarios[1:]:
        d_list = [model_averted_draws[sc][m] for m, _, _ in model_fns]
        pooled = np.concatenate(d_list)
        # Law of Total Variance: Var(Y) = Var_M(E[Y|M]) + E_M[Var(Y|M)]
        model_means = np.array([np.mean(d) for d in d_list])
        var_between = float(np.var(model_means))
        var_within = float(np.mean([np.var(d) for d in d_list]))
        struct_share = 100.0 * var_between / max(var_between + var_within, 1e-9)
        all_runs.append(dict(
            model="MultiModel_LOP_Ensemble",
            scenario=sc,
            cases_averted_med=round(float(np.median(pooled)), 2),
            cases_averted_mean=round(float(np.mean(pooled)), 2),
            ci90_lo=round(float(np.percentile(pooled, 5)), 2),
            ci90_hi=round(float(np.percentile(pooled, 95)), 2),
            between_model_var_share=round(struct_share, 1),
        ))

    # Compute LOP trajectory ensemble too
    df_traj = pd.DataFrame(traj_rows)
    lop_traj = []
    for sc in scenarios:
        for yr in range(2025, 2036):
            g = df_traj[(df_traj.scenario == sc) & (df_traj.year == yr)]
            lop_traj.append(dict(
                model="MultiModel_LOP_Ensemble", scenario=sc, year=yr,
                rel_inc_med=round(float(g["rel_inc_med"].mean()), 4),
                rel_inc_lo=round(float(g["rel_inc_lo"].min()), 4),
                rel_inc_hi=round(float(g["rel_inc_hi"].max()), 4),
            ))
    df_traj = pd.concat([df_traj, pd.DataFrame(lop_traj)], ignore_index=True)
    df_pert_sum = pd.DataFrame(all_runs)
    df_pert_sum.to_csv(OUT_DIR / "ct7_pertussis_2025_2035_multimodel.csv", index=False)
    df_traj.to_csv(OUT_DIR / "ct7_pertussis_2025_2035_trajectories.csv", index=False)
    return df_pert_sum, m2_age_validation


# =============================================================================
# PART C: MULTI-MODEL POLICY HUB 2 — MEASLES & RUBELLA ELIMINATION 2025-2035 (M1, M2, M4 + LOP)
# =============================================================================
def run_part_c_measles_elimination_2025_2035(sub, rng):
    """
    Evaluate 10-year probability of sustained indigenous elimination (<1 indigenous case per million/yr
    sustained across 2033-2035) and cumulative 2025-2035 cases averted across 3 structurally distinct models:
      M1: 31-Province Spatial Metapopulation (China 2020 OD migration + UN WPP 2024 births 2025-2035)
      M2: 16-Age-Group Contact-Structured SEIRV (Prem 2021 + UN WPP 2024 declining births 2025-2035)
      M4: Stochastic Subcritical Renewal / Negative-Binomial Branching Process (k = 0.25 superspreading)
    Four strategies (fixed 20% susceptible-reduction supplementary immunization budget):
      MR0: Status quo routine immunization only
      MR1: Delayed endemic catch-up (2028, after post-NPI re-synchronization)
      MR2: Immediate post-desynchronization uniform catch-up (2025)
      MR3: Immediate post-desynchronization hub/pocket-targeted catch-up (2025)
    """
    n_ens = 60
    dt = 1.0 / 24.0
    gamma = 24.0  # ~15-day measles infectious+generation cycle
    p_rec = 1.0 - np.exp(-gamma * dt)
    cbr = sub["cbr_1950_2035"]
    W = sub["W"]
    N_prov = np.maximum(sub["N_prov"] * 0.05, 50000.0)
    inflow = sub["inflow_share"]
    top_hubs = np.argsort(inflow)[-8:]  # top 8 eastern migration hubs
    C_prem = sub["C_prem"]
    eig_C = sub["eig_C"]
    N_age = np.maximum(np.round(sub["age_shares"][2025] * 5.0e7), 150000.0)

    strategies = [
        "MR0_StatusQuo",
        "MR1_Delayed_Endemic_2028",
        "MR2_PostDesync_Uniform_2025",
        "MR3_PostDesync_Targeted_2025",
    ]
    elim_rows = []
    elim_prob_draws = {st: {} for st in strategies}
    avert_draws = {st: {} for st in strategies if st != "MR0_StatusQuo"}

    # --- M1: 31-Province Spatial Metapopulation (2025-2035, lifelong immunity omega = 0) ---
    def sim_m1_measles(strat: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 11  # 2025..2035
        n_p = 31
        # Starting state in 2025: post-NPI desynchronized measles (42% zero provinces), near-critical
        # urban hubs (R_eff ~ 1.04-1.10) vs slightly subcritical rural provinces (~0.94-0.98)
        # Exact discrete-time transmission rate matching R0_m with recovery probability p_rec
        gamma_disc = p_rec / dt
        R0_m = 14.8 * np.exp(0.10 * sub["urb_z"])
        s0 = np.clip(0.071 * np.exp(-0.04 * sub["urb_z"]), 0.052, 0.090)
        S = np.tile(np.round(N_prov * s0).astype(np.int64), (n_ens, 1))
        I = r_loc.binomial(1, 0.58, size=(n_ens, n_p)) * r_loc.poisson(2.0, size=(n_ens, n_p))
        R = np.maximum(0, np.tile(np.round(N_prov).astype(np.int64), (n_ens, 1)) - S - I)
        eps = np.zeros((n_ens, n_p))
        ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
        elim_thresh = N_prov.sum() * 1e-6      # WHO elimination threshold: <1 case/million/yr
        resurg_thresh = N_prov.sum() * 5e-6    # Major resurgence threshold: >5 cases/million/yr
        cov_prov = np.clip(0.925 - 0.012 * sub["urb_z"], 0.895, 0.945)

        for step in range(n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2025 + yr_i
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
                d_s = np.round(0.20 * S).astype(np.int64)
                S -= d_s; R += d_s
            elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
                tot_doses = 0.20 * S.sum(axis=1)
                hub_s = np.maximum(S[:, top_hubs].sum(axis=1), 1.0)
                frac_h = np.minimum(0.65, tot_doses / hub_s)
                d_h = np.round(S[:, top_hubs] * frac_h[:, None]).astype(np.int64)
                S[:, top_hubs] -= d_h; R[:, top_hubs] += d_h
            elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
                d_s = np.round(0.20 * S).astype(np.int64)
                S -= d_s; R += d_s

            eps = 0.58 * eps + np.sqrt(1 - 0.58 ** 2) * 0.14 * r_loc.standard_normal((n_ens, n_p))
            seas = 1.0 + 0.22 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            prev_loc = I / N_prov[None, :]
            prev_eff = 0.95 * prev_loc + 0.05 * (prev_loc @ W.T)
            imp_rate = (7.5 * inflow[None, :]) / N_prov[None, :]
            lam = (R0_m[None, :] * gamma_disc * seas * np.exp(np.clip(eps, -0.5, 0.5))) * prev_eff + imp_rate
            p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)

            new_i = r_loc.binomial(S, np.clip(p_inf, 0.0, 1.0))
            rec = r_loc.binomial(I, p_rec)
            births = r_loc.poisson(N_prov[None, :] * mu_b * dt)
            b_vac = r_loc.binomial(births, cov_prov[None, :])
            d_s = r_loc.binomial(np.maximum(0, S - new_i), 1.0 - np.exp(-mu_b * dt))
            d_r = r_loc.binomial(R, 1.0 - np.exp(-mu_b * dt))

            S = np.maximum(0, S - new_i - d_s + (births - b_vac))
            I = np.maximum(0, I + new_i - rec)
            R = np.maximum(0, R - d_r + rec + b_vac)
            ann_cases[:, yr_i] += new_i.sum(axis=1)

        # True WHO sustained elimination: NO resurgence >5/million during 2026-2035 AND <1/million across 2033-2035
        no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
        end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
        sustained_elim = (no_resurg & end_elim).astype(float)
        return ann_cases.sum(axis=1), sustained_elim

    # --- M2: 16-Age-Group Contact-Structured SEIRV with UN WPP 2024 Birth Contraction (2025-2035) ---
    def sim_m2_measles(strat: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 11
        p_e2i = 1.0 - np.exp(-36.0 * dt)
        p_age = 1.0 - np.exp(-0.20 * dt)
        # Residual susceptibility pockets in infants (0-4) and young adults (20-34, bands 4-6)
        s0_age = np.array([0.095, 0.050, 0.045, 0.055, 0.088, 0.085, 0.072, 0.045, 0.035, 0.030, 0.025, 0.020, 0.020, 0.020, 0.020, 0.020])
        S = np.tile(np.round(N_age * s0_age).astype(np.int64), (n_ens, 1))
        E = np.zeros((n_ens, 16), dtype=np.int64)
        I = r_loc.poisson(0.8, size=(n_ens, 16))
        R = np.maximum(0, np.tile(np.round(N_age).astype(np.int64), (n_ens, 1)) - S - E - I)
        eps = np.zeros((n_ens, 1))
        beta_m2 = (14.4 * gamma) / eig_C
        ann_cases = np.zeros((n_ens, n_yrs), dtype=float)
        elim_thresh = N_age.sum() * 1e-6
        pocket_bands = [0, 1, 4, 5]  # infants/school-entry + young-adult susceptibility pockets

        for step in range(n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2025 + yr_i
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
                d_s = np.round(0.20 * S).astype(np.int64)
                S -= d_s; R += d_s
            elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
                tot_d = 0.20 * S.sum(axis=1)
                p_s = np.maximum(S[:, pocket_bands].sum(axis=1), 1.0)
                fr = np.minimum(0.65, tot_d / p_s)
                d_p = np.round(S[:, pocket_bands] * fr[:, None]).astype(np.int64)
                S[:, pocket_bands] -= d_p; R[:, pocket_bands] += d_p
            elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
                d_s = np.round(0.20 * S).astype(np.int64)
                S -= d_s; R += d_s

            eps = 0.58 * eps + np.sqrt(1 - 0.58 ** 2) * 0.14 * r_loc.standard_normal((n_ens, 1))
            seas = 1.0 + 0.22 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            prev_b = I / N_age[None, :]
            foi = (beta_m2 * seas * np.exp(np.clip(eps, -0.5, 0.5))) * (prev_b @ C_prem.T) + 0.12 / N_age[None, :]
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
            S -= ag_S; R -= ag_R
            births = r_loc.poisson(N_age.sum() * mu_b * dt, size=n_ens)
            b_vac = r_loc.binomial(births, 0.925)
            S[:, 0] += (births - b_vac)
            R[:, 0] += b_vac
            S[:, 1:] += ag_S[:, :-1]
            R[:, 1:] += ag_R[:, :-1]
            ann_cases[:, yr_i] += new_i.sum(axis=1)

        resurg_thresh = N_age.sum() * 5e-6
        no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
        end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
        sustained_elim = (no_resurg & end_elim).astype(float)
        return ann_cases.sum(axis=1), sustained_elim

    # --- M4: Stochastic Negative-Binomial Renewal / Branching Process (k = 0.25 superspreading + importation) ---
    def sim_m4_measles(strat: str, seed: int):
        r_loc = np.random.default_rng(seed)
        n_yrs = 11
        k_disp = 0.25
        # Effective reproduction starts near threshold (R_eff ~ 1.00, drifting up toward 1.06 with unimmunized births)
        s_rel = np.full(n_ens, 1.00, dtype=float)
        inc_bw = np.zeros((n_ens, n_yrs * 24), dtype=np.int64)
        inc_bw[:, 0] = 6
        inc_bw[:, 1] = 6
        eps = np.zeros(n_ens)
        scale_pop = 5.0e7
        elim_thresh = scale_pop * 1e-6  # 50 cases/yr (<1/million)

        for step in range(2, n_yrs * 24):
            yr_i = step // 24
            yr_abs = 2025 + yr_i
            yr_f = step * dt
            mu_b = cbr[min(yr_abs - 1950, len(cbr) - 1)]

            if strat == "MR2_PostDesync_Uniform_2025" and step == 2:
                s_rel *= 0.80
            elif strat == "MR3_PostDesync_Targeted_2025" and step == 2:
                s_rel *= 0.72
            elif strat == "MR1_Delayed_Endemic_2028" and step == 3 * 24 + 2:
                s_rel *= 0.80

            eps = 0.58 * eps + np.sqrt(1 - 0.58 ** 2) * 0.14 * r_loc.standard_normal(n_ens)
            seas = 1.0 + 0.20 * np.cos(2.0 * np.pi * (yr_f - 0.25))
            r_step = np.clip(s_rel * seas * np.exp(np.clip(eps, -0.4, 0.4)), 0.05, 1.85)
            parents = np.round(0.80 * inc_bw[:, step - 1] + 0.20 * inc_bw[:, step - 2]).astype(np.int64)
            sec = np.zeros(n_ens, dtype=np.int64)
            nz = parents > 0
            if np.any(nz):
                lam_g = r_loc.gamma(parents[nz] * k_disp, r_step[nz] / k_disp)
                sec[nz] = r_loc.poisson(np.minimum(lam_g, 2e5))
            # Realistic low external importation: ~0.22 imported cases/biweek (~5.3 sparks/yr per 50M = ~150 national/yr)
            imp = r_loc.poisson(0.22, size=n_ens)
            new_c = sec + imp
            inc_bw[:, step] = new_c
            s_rel = np.clip(s_rel + (0.075 * mu_b * 14.5 - new_c / (scale_pop * 0.068)) * dt, 0.20, 1.35)

        ann_cases = inc_bw.reshape(n_ens, n_yrs, 24).sum(axis=2).astype(float)
        resurg_thresh = N_age.sum() * 5e-6
        no_resurg = (ann_cases[:, 1:] <= resurg_thresh).all(axis=1)
        end_elim = (ann_cases[:, 8:11] <= elim_thresh).all(axis=1)
        sustained_elim = (no_resurg & end_elim).astype(float)
        return ann_cases.sum(axis=1), sustained_elim

    m_specs = [
        ("M1_Spatial_Metapop", sim_m1_measles, 51000),
        ("M2_AgeContact_SEIRV", sim_m2_measles, 52000),
        ("M4_NegBin_Branching", sim_m4_measles, 54000),
    ]
    for m_name, fn, b_seed in m_specs:
        base_cum, base_elim = fn("MR0_StatusQuo", b_seed)
        elim_prob_draws["MR0_StatusQuo"][m_name] = base_elim
        # Bootstrap CI for elimination probability
        b_p = [float(np.mean(rng.choice(base_elim, size=n_ens, replace=True))) * 100.0 for _ in range(1000)]
        elim_rows.append(dict(
            model=m_name, strategy="MR0_StatusQuo",
            elim_prob_pct=round(float(np.mean(base_elim) * 100.0), 1),
            elim_ci90_lo=round(float(np.percentile(b_p, 5)), 1),
            elim_ci90_hi=round(float(np.percentile(b_p, 95)), 1),
            cases_averted_med=0.0, avert_ci90_lo=0.0, avert_ci90_hi=0.0,
        ))
        for st in strategies[1:]:
            sc_cum, sc_elim = fn(st, b_seed)
            elim_prob_draws[st][m_name] = sc_elim
            av = 100.0 * (1.0 - sc_cum / np.maximum(base_cum, 1.0))
            avert_draws[st][m_name] = av
            b_p = [float(np.mean(rng.choice(sc_elim, size=n_ens, replace=True))) * 100.0 for _ in range(1000)]
            elim_rows.append(dict(
                model=m_name, strategy=st,
                elim_prob_pct=round(float(np.mean(sc_elim) * 100.0), 1),
                elim_ci90_lo=round(float(np.percentile(b_p, 5)), 1),
                elim_ci90_hi=round(float(np.percentile(b_p, 95)), 1),
                cases_averted_med=round(float(np.median(av)), 1),
                avert_ci90_lo=round(float(np.percentile(av, 5)), 1),
                avert_ci90_hi=round(float(np.percentile(av, 95)), 1),
            ))

    # Multi-Model LOP Consensus for Measles Elimination
    for st in strategies:
        e_list = [elim_prob_draws[st][m] for m, _, _ in m_specs]
        pooled_e = np.concatenate(e_list)
        # Structural + sampling bootstrap across models
        b_p = [float(np.mean(rng.choice(pooled_e, size=len(pooled_e), replace=True))) * 100.0 for _ in range(1000)]
        # Also include inter-model min/max span in CI90 via model-level probabilities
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
        elim_rows.append(dict(
            model="MultiModel_LOP_Ensemble", strategy=st,
            elim_prob_pct=round(float(np.mean(pooled_e) * 100.0), 1),
            elim_ci90_lo=round(lo_e, 1),
            elim_ci90_hi=round(hi_e, 1),
            cases_averted_med=round(av_med, 1),
            avert_ci90_lo=round(av_lo, 1),
            avert_ci90_hi=round(av_hi, 1),
        ))

    df_mr = pd.DataFrame(elim_rows)
    df_mr.to_csv(OUT_DIR / "ct7_measles_elimination_2025_2035_multimodel.csv", index=False)
    return df_mr


def main():
    rng = np.random.default_rng(202607)
    sub = load_empirical_substrates()

    print("Running Part A: 4-Model Structural Invariance of Asymmetric Transcritical Law...")
    df_inv = run_part_a_structural_invariance(sub, rng)
    print(df_inv.pivot(index="reff", columns="model", values="ar1_med").round(3).to_string())

    print("\nRunning Part B: 3-Model Structural Ensemble for China Pertussis 2025-2035...")
    df_pert, m2_age = run_part_b_pertussis_2025_2035(sub, rng)
    print("M2 empirical age-shift check:", m2_age)
    print(df_pert.to_string(index=False))

    print("\nRunning Part C: 3-Model Structural Ensemble for Measles/Rubella Elimination 2025-2035...")
    df_mr = run_part_c_measles_elimination_2025_2035(sub, rng)
    print(df_mr.to_string(index=False))


if __name__ == "__main__":
    main()
