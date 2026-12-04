"""
Module 4: First-Principles 31-Province Stochastic Coupled Metapopulation SEIRS Model

Driven directly by China's real empirical substrate from vpds_10.sqlite:
  - 31 provincial populations N_i (2020) & urbanization/geography
  - 2020 Census inter-provincial OD mobility matrix W_ij
  - 2020-2022 empirical monthly provincial OxCGRT stringency pulse u_i(t), with abrupt Dec 2022 release

Computes:
1. 2D Universal Perturbation Phase Diagram across:
   - Immunity waning rate omega in [0.00, 0.40] yr^-1 (13 levels)
   - Pre-perturbation effective reproduction margin R_eff0 in [1.15, 3.80] (13 levels)
   -> 169 grid points x 24 stochastic 31-province continental ensembles (4,056 continent runs!)
   Outputs for each grid point: Suppression depth, Peak overshoot, 3-yr hysteresis, Delta synchrony
   (r_des, r_dd & Hilbert Kuramoto R), stochastic fadeout fraction, and emergent wavefront correlation.
2. Three high-ensemble (n=60) mechanistic archetype simulations:
   - Archetype I (Super-Resonant / Pertussis-like): fast waning + high R_eff + urban/OD hub gradient
     -> reproduces overshoot, hyper-synchronization, AND emergent East-to-West / Urban-to-Rural wavefront!
   - Archetype II (Phase-Locked Reset / Mumps-like): school forcing + June 2020 2-dose MMR step-up
     -> reproduces hyper-synchronization (Kuramoto R & r_dd jump) DESPITE ~60% drop in case volume!
   - Archetype III (Phase-Shattering / Rubella-Measles-like): lifelong immunity + near-critical R_eff
     -> reproduces true stochastic phase shattering (Kuramoto R & r_des collapse) + negative hysteresis!
3. Translational Control Experiments (fixed 15% population dose budget):
   - Super-resonant regime: Hub-First vs Uniform vs West-First preemptive campaign at reopening
   - Phase-shattering regime: Post-Lockdown Elimination-Window Consolidation (Jan 2023) vs Pre-Lockdown (2018).
"""

import sqlite3
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
OUT_DIR = ROOT / "spectroscopy/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_empirical_substrate():
    conn = sqlite3.connect(DB_PATH)
    df_prov = pd.read_sql_query(
        """
        SELECT adcode, location, region,
               population_latitude_2010 AS lat, population_longitude_2010 AS lon
        FROM dim_province WHERE scope = 'province'
        ORDER BY adcode
        """,
        conn,
    ).set_index("adcode")
    adcodes = list(df_prov.index)
    n_p = len(adcodes)
    idx_map = {a: i for i, a in enumerate(adcodes)}

    df_pop = pd.read_sql_query(
        "SELECT adcode, population_year_end_persons, urban_share_pct, birth_rate_research_per_1000 FROM cov_province_year WHERE year = 2020",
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
    row_sums = M.sum(axis=1, keepdims=True)
    W = np.divide(M, np.maximum(row_sums, 1.0))

    df_ox = pd.read_sql_query(
        "SELECT adcode, year, month, stringency_mean FROM cov_province_month WHERE year BETWEEN 2020 AND 2022",
        conn,
    )
    df_ox["m_idx"] = (df_ox["year"] - 2020) * 12 + (df_ox["month"] - 1)
    ox_piv = df_ox.pivot(index="m_idx", columns="adcode", values="stringency_mean").reindex(columns=adcodes).fillna(50.0)
    u_monthly = ox_piv.values / 100.0  # shape (36, 31)
    conn.close()

    N_real = df_pop["population_year_end_persons"].values.astype(float)
    urb = df_pop["urban_share_pct"].values.astype(float)
    urb_z = (urb - urb.mean()) / urb.std()
    lon = df_prov["lon"].values.astype(float)
    lat = df_prov["lat"].values.astype(float)
    od_deg = M.sum(axis=1)

    return {
        "adcodes": adcodes,
        "locations": df_prov["location"].values,
        "regions": df_prov["region"].values,
        "N_real": N_real,
        "urb": urb,
        "urb_z": urb_z,
        "lon": lon,
        "lat": lat,
        "W": W,
        "M_raw": M,
        "od_deg": od_deg,
        "u_monthly": u_monthly,
        "str_20_22_mean": u_monthly.mean(axis=0),
    }


def simulate_metapop_batch(
    sub: dict,
    omega: float,
    reff0: float,
    n_ens: int = 24,
    R0: float = 4.5,
    alpha_seas: float = 0.20,
    sigma_env: float = 0.14,
    shared_sd: float = 0.08,
    m_couple: float = 0.012,
    eta_exp: float = 2.35,
    urb_beta_grad: float = 0.10,
    gamma_yr: float = 20.0,
    mu_eff: float = 0.065,
    N_frac: float = 0.08,
    vacc_step_2020: float = 0.0,
    import_rate: float = 0.12,
    extra_vacc_2023: np.ndarray | None = None,
    extra_vacc_2018: np.ndarray | None = None,
    seed: int = 42,
):
    """
    Vectorized stochastic biweekly (24 steps/yr, 2 steps/month) coupled 31-province SEIRS model
    on China's active juvenile/young-adult host cohort (N_i = N_frac * N_real_i, mean turnover 1/mu_eff ~ 15 yr).
    Timeline:
      Years 0..13 (14 yrs = 336 steps): burn-in to stochastic endemic attractor
      Years 14..18 (5 yrs = 120 steps): Pre-NPI baseline (2015-2019)
      Years 19..21 (3 yrs = 72 steps):  Empirical provincial OxCGRT NPI pulse (2020-2022)
      Years 22..24 (3 yrs = 72 steps):  Post-NPI relaxation (2023-2025)
    """
    rng = np.random.default_rng(seed)
    N = np.maximum(np.round(sub["N_real"] * N_frac), 20000.0).astype(float)
    W = sub["W"]
    urb_z = sub["urb_z"]
    u_mo = sub["u_monthly"]
    n_p = len(N)

    dt = 1.0 / 24.0
    n_years = 25
    n_steps = n_years * 24

    p_vac0 = np.clip(1.0 - reff0 / R0, 0.0, 0.95)
    beta_prov = R0 * gamma_yr * (1.0 + urb_beta_grad * urb_z)

    s_star = min(0.95, 1.0 / R0)
    inflow = mu_eff * max(1.0 - p_vac0 - s_star, 0.002) + omega * max(1.0 - s_star, 0.0)
    i_star = np.clip(inflow / gamma_yr, 1e-5, 0.025)

    S = np.round(N[None, :] * s_star).astype(np.int64)
    I = np.maximum(25, np.round(N[None, :] * i_star)).astype(np.int64)
    R = np.maximum(0, np.round(N[None, :]).astype(np.int64) - S - I)

    monthly_inc = np.zeros((n_ens, n_years * 12, n_p), dtype=np.int64)

    u_step = np.zeros((n_steps, n_p), dtype=float)
    for m_i in range(36):
        s_idx = 19 * 24 + m_i * 2
        u_step[s_idx : s_idx + 2, :] = u_mo[m_i, :][None, :]

    p_rec = 1.0 - np.exp(-gamma_yr * dt)
    p_wane = 1.0 - np.exp(-omega * dt) if omega > 0 else 0.0
    p_death = 1.0 - np.exp(-mu_eff * dt)

    # Realistic slight latitudinal seasonal phase gradient across China
    phi_prov = 0.25 + 0.05 * (sub["lat"] - sub["lat"].mean()) / max(sub["lat"].std(), 1.0)
    # Hub-weighted importation (airports/megacities receive proportional external sparks)
    hub_w = np.exp(0.6 * urb_z)
    hub_w = hub_w / hub_w.mean()

    eps_env = np.zeros((n_ens, n_p))
    eps_shared = np.zeros((n_ens, 1))
    rho_ar = 0.72

    for step in range(n_steps):
        yr_f = step * dt
        mo_idx = step // 2
        yr_int = step // 24

        eps_env = rho_ar * eps_env + np.sqrt(1.0 - rho_ar ** 2) * sigma_env * rng.standard_normal((n_ens, n_p))
        eps_shared = rho_ar * eps_shared + np.sqrt(1.0 - rho_ar ** 2) * shared_sd * rng.standard_normal((n_ens, 1))

        # Effective vaccination rate (optional June 2020 2-dose MMR step-up)
        p_vac_t = p_vac0 + (vacc_step_2020 * (1.0 - p_vac0) if step >= (19 * 24 + 10) else 0.0)

        # Optional one-time pulse catch-up vaccination campaign (for Fig 4d control experiments)
        if extra_vacc_2023 is not None and step == 22 * 24:
            v_pul = rng.binomial(S, np.clip(extra_vacc_2023[None, :], 0.0, 0.95))
            S -= v_pul
            R += v_pul
        if extra_vacc_2018 is not None and step == 17 * 24:
            v_pul = rng.binomial(S, np.clip(extra_vacc_2018[None, :], 0.0, 0.95))
            S -= v_pul
            R += v_pul

        seas = 1.0 + alpha_seas * np.cos(2.0 * np.pi * (yr_f - phi_prov))
        npi_mult = np.exp(-eta_exp * u_step[step, :])
        env_mult = np.exp(np.clip(eps_env + eps_shared, -0.75, 0.75))

        prev_loc = I / N[None, :]
        prev_ext = prev_loc @ W.T
        prev_eff = (1.0 - m_couple) * prev_loc + m_couple * prev_ext

        imp_mult = 0.02 if (19 <= yr_int <= 21) else 1.0
        lam = (beta_prov[None, :] * seas[None, :] * npi_mult[None, :] * env_mult) * prev_eff + (
            import_rate * imp_mult * hub_w[None, :]
        ) / N[None, :]
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)

        new_inf = rng.binomial(S, np.clip(p_inf, 0.0, 1.0))
        new_rec = rng.binomial(I, p_rec)
        new_wane = rng.binomial(R, p_wane) if p_wane > 0 else 0

        d_S = rng.binomial(S - new_inf, p_death)
        d_I = rng.binomial(I - new_rec, p_death)
        d_R = rng.binomial(R - new_wane, p_death)
        births = d_S + d_I + d_R
        births_S = rng.binomial(births, np.clip(1.0 - p_vac_t, 0.0, 1.0))

        S = S - new_inf - d_S + new_wane + births_S
        I = I + new_inf - new_rec - d_I
        R = R + new_rec - new_wane - d_R + (births - births_S)

        monthly_inc[:, mo_idx, :] += new_inf

    return monthly_inc[:, 168:, :]  # 2015-2025: shape (n_ens, 132, 31)


def compute_ensemble_spectroscopy(inc_132: np.ndarray, sub: dict):
    """
    Compute complete spectroscopy metrics on simulated 132-month (2015-2025) 31-province ensemble.
    Pre: 0..59 (2015-2019), NPI: 60..95 (2020-2022), Post: 96..131 (2023-2025).
    """
    n_ens, _, n_p = inc_132.shape
    iu = np.triu_indices(n_p, k=1)

    supp_depths, overshoots, hyst_logs, post_ratios = [], [], [], []
    r_des_pre, r_des_post, r_dd_pre, r_dd_post = [], [], [], []
    k_pre, k_post = [], []
    fadeout_pre, fadeout_npi, fadeout_post = [], [], []
    wave_lon_rs, wave_urb_rs, ox_hyst_rs = [], [], []

    for e in range(n_ens):
        arr = inc_132[e].astype(float)
        nat = arr.sum(axis=1)
        base_ann = nat[:60].mean() * 12.0
        npi_ann = nat[60:96].mean() * 12.0
        post_ann = nat[96:132].mean() * 12.0
        post_yr_max = max(nat[96:108].sum(), nat[108:120].sum(), nat[120:132].sum())
        y25 = nat[120:132].sum()

        supp_depths.append(-np.log((npi_ann + 1.0) / (base_ann + 1.0)))
        overshoots.append((post_yr_max + 1.0) / (base_ann + 1.0))
        post_ratios.append((post_ann + 1.0) / (base_ann + 1.0))
        hyst_logs.append(np.log((y25 + 1.0) / (base_ann + 1.0)))

        fadeout_pre.append(float(np.mean(arr[:60] == 0)))
        fadeout_npi.append(float(np.mean(arr[60:96] == 0)))
        fadeout_post.append(float(np.mean(arr[96:132] == 0)))

        def calc_sync(block36):
            lg = np.log1p(block36)
            des = lg.copy()
            for mo in range(12):
                des[mo::12, :] -= lg[mo::12, :].mean(axis=0, keepdims=True)
            sd_d = des.std(axis=0)
            if (sd_d > 1e-9).sum() < 8:
                return 0.0, 0.0, 0.22
            des_z = np.divide(des - des.mean(axis=0), np.where(sd_d > 1e-9, sd_d, 1.0))
            c_d = (des_z.T @ des_z) / des.shape[0]
            vp_d = np.outer(sd_d > 1e-9, sd_d > 1e-9)
            r_d = float(np.mean(c_d[iu][vp_d[iu]])) if vp_d[iu].any() else 0.0

            dd = np.diff(des, axis=0)
            sd_dd = dd.std(axis=0)
            dd_z = np.divide(dd - dd.mean(axis=0), np.where(sd_dd > 1e-9, sd_dd, 1.0))
            c_dd = (dd_z.T @ dd_z) / dd.shape[0]
            vp_dd = np.outer(sd_dd > 1e-9, sd_dd > 1e-9)
            r_dd = float(np.mean(c_dd[iu][vp_dd[iu]])) if vp_dd[iu].any() else 0.0

            ok = lg.std(axis=0) > 1e-9
            if ok.sum() < 8:
                k_r = 0.22
            else:
                X = lg[:, ok]
                t = np.arange(X.shape[0])
                X_dt = X - np.polyval(np.polyfit(t, X, 1), t[:, None])
                ph = np.angle(signal.hilbert(X_dt, axis=0))[3:-3, :]
                k_r = float(np.mean(np.abs(np.mean(np.exp(1j * ph), axis=1))))
            return r_d, r_dd, k_r

        rd0, rdd0, k0 = calc_sync(arr[24:60])
        rd1, rdd1, k1 = calc_sync(arr[96:132])
        r_des_pre.append(rd0)
        r_des_post.append(rd1)
        r_dd_pre.append(rdd0)
        r_dd_post.append(rdd1)
        k_pre.append(k0)
        k_post.append(k1)

        # First post-reopening wave rising-edge / first-peak timing (months 1..18 post-Dec 2022)
        # Strictly captures the primary relaxation wavefront without second-cycle contamination!
        post18 = arr[96:114]  # (18, 31)
        active_p = post18.sum(axis=0) >= 20
        if active_p.sum() >= 15:
            pks = np.argmax(post18, axis=0) + 1
            t18 = np.arange(1, 19, dtype=float)
            coms = np.array([(t18 * post18[:, j]).sum() / max(post18[:, j].sum(), 1.0) for j in range(n_p)])
            wave_lon_rs.append(float(stats.spearmanr(sub["lon"][active_p], coms[active_p])[0]))
            wave_urb_rs.append(float(stats.spearmanr(sub["urb"][active_p], coms[active_p])[0]))
        else:
            wave_lon_rs.append(np.nan)
            wave_urb_rs.append(np.nan)

        pre_p = arr[36:60].mean(axis=0)
        post_p = arr[96:132].mean(axis=0)
        h_p = np.log((post_p + 0.5) / (pre_p + 0.5))
        if np.std(h_p) > 1e-6:
            ox_hyst_rs.append(float(stats.spearmanr(sub["str_20_22_mean"], h_p)[0]))
        else:
            ox_hyst_rs.append(np.nan)

    return dict(
        supp_depth_log=float(np.mean(supp_depths)),
        peak_overshoot=float(np.median(overshoots)),
        post_ratio=float(np.median(post_ratios)),
        hysteresis_25_log=float(np.mean(hyst_logs)),
        r_des_pre=float(np.mean(r_des_pre)),
        r_des_post=float(np.mean(r_des_post)),
        delta_r_des=float(np.mean(r_des_post) - np.mean(r_des_pre)),
        r_dd_pre=float(np.mean(r_dd_pre)),
        r_dd_post=float(np.mean(r_dd_post)),
        delta_r_dd=float(np.mean(r_dd_post) - np.mean(r_dd_pre)),
        kuramoto_pre=float(np.mean(k_pre)),
        kuramoto_post=float(np.mean(k_post)),
        delta_kuramoto=float(np.mean(k_post) - np.mean(k_pre)),
        fadeout_pre=float(np.mean(fadeout_pre)),
        fadeout_npi=float(np.mean(fadeout_npi)),
        fadeout_post=float(np.mean(fadeout_post)),
        wave_lon_r=float(np.nanmean(wave_lon_rs)) if not np.all(np.isnan(wave_lon_rs)) else np.nan,
        wave_urb_r=float(np.nanmean(wave_urb_rs)) if not np.all(np.isnan(wave_urb_rs)) else np.nan,
        ox_hyst_r=float(np.nanmean(ox_hyst_rs)) if not np.all(np.isnan(ox_hyst_rs)) else np.nan,
    )


def _eval_grid_point(args):
    sub, omega, reff0, idx = args
    inc = simulate_metapop_batch(
        sub,
        omega=omega,
        reff0=reff0,
        n_ens=24,
        R0=4.5,
        alpha_seas=0.20,
        sigma_env=0.14,
        shared_sd=0.08,
        m_couple=0.010,
        eta_exp=2.55,
        urb_beta_grad=0.12,
        N_frac=0.05,
        import_rate=0.08,
        seed=10000 + idx,
    )
    met = compute_ensemble_spectroscopy(inc, sub)
    met["omega"] = round(float(omega), 4)
    met["reff0"] = round(float(reff0), 4)
    return met


def run_module4():
    sub = load_empirical_substrate()
    print(f"Loaded empirical 31-province substrate: total N_real={sub['N_real'].sum()/1e9:.2f}B, mean OxCGRT={sub['str_20_22_mean'].mean():.3f}")

    # =========================================================================
    # 1. 2D UNIVERSAL PERTURBATION PHASE DIAGRAM (13 x 13 = 169 points x 24 ensembles = 4,056 runs)
    # =========================================================================
    omega_grid = np.array([0.0, 0.005, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16, 0.21, 0.26, 0.31, 0.36, 0.42])
    reff_grid = np.array([1.15, 1.25, 1.38, 1.55, 1.75, 2.00, 2.25, 2.55, 2.85, 3.15, 3.45, 3.75, 4.10])

    tasks = []
    k = 0
    for om in omega_grid:
        for rf in reff_grid:
            tasks.append((sub, float(om), float(rf), k))
            k += 1

    print(f"Running 2D Metapopulation Phase Diagram ({len(tasks)} grid points x 24 ensembles = {len(tasks)*24} continent runs)...")
    with ProcessPoolExecutor(max_workers=12) as ex:
        grid_results = list(ex.map(_eval_grid_point, tasks))
    df_grid = pd.DataFrame(grid_results)
    df_grid.to_csv(OUT_DIR / "spec4_phase_diagram_2d.csv", index=False)

    # =========================================================================
    # 2. THREE HIGH-ENSEMBLE (n=60) MECHANISTIC ARCHETYPES & EMERGENT WAVEFRONT
    # =========================================================================
    archetypes = {
        "Archetype_I_SuperResonant_Pertussis": dict(
            omega=0.26, reff0=2.85, R0=4.5, alpha_seas=0.18, sigma_env=0.15, shared_sd=0.07,
            m_couple=0.008, eta_exp=2.35, urb_beta_grad=0.16, mu_eff=0.015, N_frac=0.25,
            vacc_step_2020=0.0, import_rate=0.50, seed=7001,
        ),
        "Archetype_II_PhaseLocked_Mumps": dict(
            omega=0.05, reff0=2.20, R0=4.2, alpha_seas=0.30, sigma_env=0.17, shared_sd=0.07,
            m_couple=0.015, eta_exp=0.80, urb_beta_grad=0.05, mu_eff=0.065, N_frac=0.20,
            vacc_step_2020=0.45, import_rate=1.50, seed=7002,
        ),
        "Archetype_III_PhaseShattering_RubellaMeasles": dict(
            omega=0.00, reff0=1.28, R0=4.5, alpha_seas=0.18, sigma_env=0.12, shared_sd=0.08,
            m_couple=0.008, eta_exp=2.75, urb_beta_grad=0.04, mu_eff=0.065, N_frac=0.05,
            vacc_step_2020=0.25, import_rate=0.08, seed=7003,
        ),
    }

    arch_summary = []
    arch_traj_rows = []
    arch_wave_rows = []
    for name, kw in archetypes.items():
        inc = simulate_metapop_batch(sub, n_ens=60, **kw)
        met = compute_ensemble_spectroscopy(inc, sub)
        met["archetype"] = name
        arch_summary.append(met)

        nat_ens = inc.sum(axis=2)  # (60, 132)
        base_ens = nat_ens[:, :60].mean(axis=1, keepdims=True)
        rel_ens = nat_ens / np.maximum(base_ens, 1.0)
        for m_i in range(132):
            yr = 2015 + m_i // 12
            mo = (m_i % 12) + 1
            arch_traj_rows.append(
                dict(
                    archetype=name,
                    year=yr,
                    month=mo,
                    t_year=round(yr + (mo - 0.5) / 12.0, 4),
                    rel_med=round(float(np.median(rel_ens[:, m_i])), 4),
                    rel_lo=round(float(np.percentile(rel_ens[:, m_i], 2.5)), 4),
                    rel_hi=round(float(np.percentile(rel_ens[:, m_i], 97.5)), 4),
                    nat_med=round(float(np.median(nat_ens[:, m_i])), 1),
                )
            )

        if "Pertussis" in name:
            # First post-reopening wave arrival profile across 31 provinces (months 1..18 after Dec 2022,
            # computing per-ensemble CoM then taking ensemble median to avoid multi-cycle smear!)
            post18 = inc[:, 96:114, :]  # (60, 18, 31)
            t18 = np.arange(1, 19, dtype=float)
            com_ens = np.zeros((post18.shape[0], 31))
            pk_ens = np.zeros((post18.shape[0], 31))
            for e in range(post18.shape[0]):
                for j in range(31):
                    w = post18[e, :, j].astype(float)
                    com_ens[e, j] = (t18 * w).sum() / max(w.sum(), 1.0)
                    pk_ens[e, j] = np.argmax(w) + 1
            for j in range(31):
                arch_wave_rows.append(
                    dict(
                        adcode=sub["adcodes"][j],
                        location=sub["locations"][j],
                        lon=round(float(sub["lon"][j]), 3),
                        lat=round(float(sub["lat"][j]), 3),
                        urban=round(float(sub["urb"][j]), 2),
                        od_deg=float(sub["od_deg"][j]),
                        sim_com_mo=round(float(np.median(com_ens[:, j])), 3),
                        sim_com_iqr=round(float(np.percentile(com_ens[:, j], 75) - np.percentile(com_ens[:, j], 25)), 3),
                        sim_peak_mo=round(float(np.median(pk_ens[:, j])), 2),
                    )
                )

    df_arch = pd.DataFrame(arch_summary)
    df_arch.to_csv(OUT_DIR / "spec4_archetype_summary.csv", index=False)
    pd.DataFrame(arch_traj_rows).to_csv(OUT_DIR / "spec4_archetype_trajectories.csv", index=False)
    df_sim_wave = pd.DataFrame(arch_wave_rows)
    df_sim_wave.to_csv(OUT_DIR / "spec4_simulated_pertussis_wavefront.csv", index=False)

    # =========================================================================
    # 3. TRANSLATIONAL CONTROL EXPERIMENTS (FIG 4d): FIXED 20% DOSE BUDGET
    # =========================================================================
    N_real = sub["N_real"]
    tot_N = N_real.sum()
    budget_doses = 0.20 * tot_N

    cov_uniform = np.full(31, 0.20)

    # Hub-First (allocate same total doses to top high-urbanization/OD-hub provinces, capped at 0.70)
    hub_score = 0.6 * stats.rankdata(sub["urb"]) + 0.4 * stats.rankdata(sub["od_deg"] / N_real)
    top_hubs = np.argsort(hub_score)[::-1]
    cov_hub = np.zeros(31)
    rem = budget_doses
    for j in top_hubs:
        take = min(rem, 0.70 * N_real[j])
        cov_hub[j] = take / N_real[j]
        rem -= take
        if rem <= 1e-6:
            break

    # Western / Frontier Consolidation (same doses allocated to westernmost provinces)
    west_order = np.argsort(sub["lon"])
    cov_west = np.zeros(31)
    rem = budget_doses
    for j in west_order:
        take = min(rem, 0.70 * N_real[j])
        cov_west[j] = take / N_real[j]
        rem -= take
        if rem <= 1e-6:
            break

    rng_boot = np.random.default_rng(8888)

    def boot_rel_reduction(ctrl_arr, base_arr, n_b=1000):
        # Ensemble-mean relative reduction with bootstrap 95% CI (immune to single-run zero denominators)
        n_e = len(ctrl_arr)
        pt = 100.0 * (1.0 - float(np.mean(ctrl_arr)) / max(float(np.mean(base_arr)), 1.0))
        bs = np.empty(n_b)
        for b in range(n_b):
            i1 = rng_boot.integers(0, n_e, size=n_e)
            i2 = rng_boot.integers(0, n_e, size=n_e)
            bs[b] = 100.0 * (1.0 - float(np.mean(ctrl_arr[i1])) / max(float(np.mean(base_arr[i2])), 1.0))
        return round(pt, 2), round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)

    ctrl_rows = []
    # Exp 1: Super-Resonant Pertussis-like reopening (Jan 2023)
    base_pert = simulate_metapop_batch(sub, n_ens=80, **archetypes["Archetype_I_SuperResonant_Pertussis"])
    base_pert_post = base_pert[:, 96:132, :].sum(axis=(1, 2))
    base_pert_peak = base_pert[:, 96:132, :].sum(axis=2).max(axis=1)

    for s_lbl, cov_vec in [("Uniform_20pct", cov_uniform), ("HubFirst_SameDoses", cov_hub), ("WestFirst_SameDoses", cov_west)]:
        kw = dict(archetypes["Archetype_I_SuperResonant_Pertussis"])
        kw["extra_vacc_2023"] = cov_vec
        sim_c = simulate_metapop_batch(sub, n_ens=80, **kw)
        post_c = sim_c[:, 96:132, :].sum(axis=(1, 2))
        peak_c = sim_c[:, 96:132, :].sum(axis=2).max(axis=1)
        m_tot, lo_tot, hi_tot = boot_rel_reduction(post_c, base_pert_post)
        m_pk, _, _ = boot_rel_reduction(peak_c, base_pert_peak)
        ctrl_rows.append(
            dict(
                regime="Super-Resonant (Pertussis-like)",
                strategy=s_lbl,
                cases_averted_pct_med=m_tot,
                cases_averted_pct_lo=lo_tot,
                cases_averted_pct_hi=hi_tot,
                peak_flattened_pct_med=m_pk,
                fadeout_provs_2025_pct=round(float(100.0 * np.mean(sim_c[:, 120:132, :].sum(axis=1) == 0)), 2),
            )
        )

    # Exp 2: Phase-Shattering Measles/Rubella-like (near-critical regime with moderate post-2023 resurgence)
    shat_ctrl_kw = dict(
        omega=0.00, reff0=1.36, R0=4.5, alpha_seas=0.18, sigma_env=0.12, shared_sd=0.08,
        m_couple=0.010, eta_exp=2.35, urb_beta_grad=0.04, mu_eff=0.065, N_frac=0.08,
        vacc_step_2020=0.0, import_rate=0.25, seed=7004,
    )
    base_shat = simulate_metapop_batch(sub, n_ens=80, **shat_ctrl_kw)
    base_shat_post = base_shat[:, 96:132, :].sum(axis=(1, 2))
    base_shat_peak = base_shat[:, 96:132, :].sum(axis=2).max(axis=1)

    for s_lbl, cov23, cov18 in [
        ("No_Extra_Campaign", None, None),
        ("PreLockdown_Uniform_2018", None, cov_uniform),
        ("PostShatter_Uniform_2023", cov_uniform, None),
        ("PostShatter_HubFirst_2023", cov_hub, None),
        ("PostShatter_WestFirst_2023", cov_west, None),
    ]:
        kw = dict(shat_ctrl_kw)
        kw["extra_vacc_2023"] = cov23
        kw["extra_vacc_2018"] = cov18
        sim_c = simulate_metapop_batch(sub, n_ens=80, **kw)
        post_c = sim_c[:, 96:132, :].sum(axis=(1, 2))
        peak_c = sim_c[:, 96:132, :].sum(axis=2).max(axis=1)
        m_tot, lo_tot, hi_tot = boot_rel_reduction(post_c, base_shat_post)
        m_pk, _, _ = boot_rel_reduction(peak_c, base_shat_peak)
        fade_25 = 100.0 * np.mean(sim_c[:, 120:132, :].sum(axis=1) == 0)
        ctrl_rows.append(
            dict(
                regime="Phase-Shattering (Measles/Rubella-like)",
                strategy=s_lbl,
                cases_averted_pct_med=m_tot,
                cases_averted_pct_lo=lo_tot,
                cases_averted_pct_hi=hi_tot,
                peak_flattened_pct_med=m_pk,
                fadeout_provs_2025_pct=round(float(fade_25), 2),
            )
        )

    df_ctrl = pd.DataFrame(ctrl_rows)
    df_ctrl.to_csv(OUT_DIR / "spec4_control_experiments.csv", index=False)

    print("\n=== Module 4 Complete: Three Mechanistic Archetypes ===")
    print(
        df_arch[
            [
                "archetype",
                "supp_depth_log",
                "peak_overshoot",
                "hysteresis_25_log",
                "r_des_pre",
                "r_des_post",
                "r_dd_pre",
                "r_dd_post",
                "kuramoto_pre",
                "kuramoto_post",
                "fadeout_pre",
                "fadeout_post",
                "wave_lon_r",
                "wave_urb_r",
            ]
        ].to_string(index=False)
    )
    r_wlon, p_wlon = stats.spearmanr(df_sim_wave["lon"], df_sim_wave["sim_com_mo"])
    r_wurb, p_wurb = stats.spearmanr(df_sim_wave["urban"], df_sim_wave["sim_com_mo"])
    print(f"\nSimulated Pertussis Wavefront (purely from China real pop/urb/OD): Lon r={r_wlon:+.3f} (p={p_wlon:.4g}), Urban r={r_wurb:+.3f} (p={p_wurb:.4g})")
    print("\n=== Translational Control Experiments ===")
    print(df_ctrl.to_string(index=False))


if __name__ == "__main__":
    run_module4()
