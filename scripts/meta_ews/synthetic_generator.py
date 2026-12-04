#!/usr/bin/env python3
"""
Pure-Synthetic Multi-Regime Stochastic Metapopulation Generator (Disease-Agnostic, Zero Real Data).

Generates large-scale 60-month multi-node epidemiological trajectories across 12 mechanistic regimes
(6 stable/retreat/confounded negative regimes y=0; 6 near-critical/pre-resurgence positive regimes y=1)
using stochastic SIRS metapopulations, SEIRV metapopulations, and overdispersed NegBin branching
processes, plus realistic surveillance distortions (binomial thinning, NegBin overdispersion,
+60% to +200% ascertainment ramps, step shifts, reporting delays, environmental red noise, and
transient NPI dips).

CRITICAL ANTI-SHORTCUT PROPERTIES (verified strictly on synthetic data):
1. Marginal annual case volume is matched across y=0 and y=1 (Naive Cases synthetic AUC ~ 0.50).
2. Positive regimes focus on strictly pre-surge / near-critical (R_eff -> 1-) and inter-epidemic
   trough / cyclical-destabilization dynamics rather than already-exploding outbreaks, while negative
   regimes include ascertainment ramps & reporting jumps, preventing trivial growth-rate shortcuts.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import optimize

from indicators import (
    ALL_SPATIOTEMPORAL_COLS,
    ALL_TEMPORAL_COLS,
    META_FEATURE_COLS,
    SPATIAL_COLS,
    compute_spatial_window_features,
    compute_temporal_window_features,
)

MAX_WORKERS = min(14, max(1, os.cpu_count() or 4))

REGIME_SPECS = [
    # Negative regimes (y = 0)
    ("N1_Deep_Elimination", 0),
    ("N2_Active_Retreat", 0),
    ("N3_Sparse_Elimination", 0),
    ("N4_Confounded_Ascertainment_Ramp", 0),
    ("N5_Confounded_Overdisp_Delay", 0),
    ("N6_Stationary_Endemic_Or_Clusters", 0),
    # Positive regimes (y = 1)
    ("P1_Slow_Critical_Approach", 1),
    ("P2_Sustained_NearCritical_Plateau", 1),
    ("P3_Cyclical_Saturated_Resurgence", 1),
    ("P4_Sparse_Resurgence", 1),
    ("P5_Noisy_Overdisp_Resurgence", 1),
    ("P6_Spatial_ReCoupling_Resurgence", 1),
]


def _make_truncated_geom_kernel(mean_delay_bw: float, max_d: int = 8) -> np.ndarray:
    """Truncated geometric delay kernel in biweekly steps."""
    if mean_delay_bw <= 1e-4:
        return np.array([1.0], dtype=float)
    d = np.arange(max_d + 1, dtype=float)
    max_mean = float(d[-1]) - 1e-3
    target = min(mean_delay_bw, max_mean * 0.9)

    def err(r: float) -> float:
        w = r ** d
        return float(np.sum(d * w) / np.sum(w) - target)

    r_opt = optimize.brentq(err, 1e-6, 100.0, xtol=1e-10)
    w = r_opt ** d
    return w / np.sum(w)


def _apply_biweekly_delay(inc_bw: np.ndarray, mean_delay_mo: float, rng: np.random.Generator) -> np.ndarray:
    """Apply stochastic multinomial reporting delay (mean_delay_mo months -> 2*mean_delay_mo biweekly steps)."""
    if mean_delay_mo <= 0.02:
        return inc_bw
    ker = _make_truncated_geom_kernel(mean_delay_mo * 2.0, max_d=10)
    t_len, _ = inc_bw.shape
    out = np.zeros_like(inc_bw, dtype=np.int64)
    rem = inc_bw.copy()
    rem_p = 1.0
    for k, pk in enumerate(ker):
        if rem_p <= 1e-12:
            break
        p_cond = min(1.0, float(pk) / rem_p)
        alloc = rng.binomial(rem, p_cond)
        if k == 0:
            out += alloc
        elif k < t_len:
            out[k:, :] += alloc[:-k, :]
        rem -= alloc
        rem_p -= float(pk)
    return out


def _draw_negbin_mat(mu: np.ndarray, k_disp: float, rng: np.random.Generator) -> np.ndarray:
    """Negative binomial counts parameterized by mean matrix mu and dispersion k."""
    out = np.zeros_like(mu, dtype=np.int64)
    pos = mu > 0.0
    if np.any(pos):
        m_p = np.minimum(mu[pos], 1e7)
        p = k_disp / (k_disp + m_p)
        out[pos] = rng.negative_binomial(k_disp, np.clip(p, 1e-9, 1.0 - 1e-9))
    return out


def _make_random_coupling_matrix(n_nodes: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Generate realistic heterogeneous spatial metapopulation node weights and gravity-like coupling W."""
    log_pop = rng.normal(0.0, 0.85, size=n_nodes)
    pop_share = np.exp(log_pop)
    pop_share /= pop_share.sum()

    coords = rng.uniform(0.0, 1.0, size=(n_nodes, 2))
    dist = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :]) ** 2, axis=2)) + 0.05
    grav = (pop_share[:, None] * pop_share[None, :]) / (dist ** 1.5)
    np.fill_diagonal(grav, 0.0)
    row_sum = np.maximum(grav.sum(axis=1, keepdims=True), 1e-12)
    W = grav / row_sum
    return pop_share, W


def _simulate_sirs_or_seirv_metapop(
    rng: np.random.Generator,
    n_nodes: int,
    reff_start: float,
    reff_end: float,
    target_ann_rep: float,
    p_rep_base: float,
    use_seir: bool = False,
    dynamical_cycles: bool = False,
    m_start: float = 0.02,
    m_end: float = 0.02,
    seas_amp: float = 0.20,
    phi_env: float = 0.25,
    sig_env: float = 0.10,
    npi_dip: bool = False,
    post_wave_settle: bool = False,
    burn_yrs: int = 5,
    obs_yrs: int = 5,
) -> np.ndarray:
    """
    Simulate biweekly (dt=1/24 yr) stochastic SIRS or SEIRV metapopulation.
    Returns true biweekly incident infections matrix of shape ((burn_yrs+obs_yrs)*24, n_nodes).
    """
    dt = 1.0 / 24.0
    n_burn = burn_yrs * 24
    n_obs = obs_yrs * 24
    n_steps = n_burn + n_obs

    gamma = float(rng.uniform(12.0, 28.0))  # ~13-30 day infectious period
    p_rec = 1.0 - np.exp(-gamma * dt)
    gamma_disc = p_rec / dt

    sigma_lat = float(rng.uniform(20.0, 42.0))
    p_e2i = 1.0 - np.exp(-sigma_lat * dt)
    phase = float(rng.uniform(0.0, 1.0))

    pop_share, W = _make_random_coupling_matrix(n_nodes, rng)
    r_mid = 0.5 * (reff_start + reff_end)

    target_true_ann = float(np.clip(target_ann_rep / max(p_rep_base, 0.01), 20.0, 6.0e5))

    if dynamical_cycles:
        # Full dynamical S-I-R-S with susceptible depletion, waning immunity & multi-annual cycles.
        # Random extra burn-in phase shift (0..3.5 yr) ensures window can start at ANY cycle phase!
        waning_rate = float(rng.uniform(0.08, 0.24))
        birth_rate = float(rng.uniform(0.010, 0.022))
        replen = birth_rate + waning_rate
        R0_base = float(rng.uniform(4.5, 9.5))
        eq_inc_frac = max(replen * (1.0 - 1.0 / R0_base), 0.03)
        N_tot = float(np.clip(target_true_ann / eq_inc_frac, 1.5e4, 2.5e7))
        N_p = np.maximum(np.round(N_tot * pop_share), 400.0)

        s_eq = min(0.85, 1.0 / R0_base)
        S = np.maximum(10, np.round(N_p * s_eq * rng.uniform(0.75, 1.25, size=n_nodes))).astype(np.int64)
        I = np.maximum(1, np.round((target_true_ann / gamma) * pop_share)).astype(np.int64)
        E = np.maximum(0, np.round((target_true_ann / sigma_lat) * pop_share)).astype(np.int64) if use_seir else np.zeros(n_nodes, dtype=np.int64)
        R = np.maximum(0, N_p.astype(np.int64) - S - I - E)
        imp_prov = np.maximum(0.25, 0.015 * target_true_ann * pop_share)

        beta_mult_end = float(np.clip(reff_end / max(reff_start, 0.1), 0.72, 1.32))
        wane_mult_end = 1.0 + max(0.0, (reff_end - reff_start)) * 1.8

        eps_sh = 0.0
        eps_loc = np.zeros(n_nodes)
        phi_step = float(np.sqrt(max(phi_env, 0.0)))
        inc_bw = np.zeros((n_steps, n_nodes), dtype=np.int64)

        npi_t0 = n_burn + int(rng.integers(24, 65))
        npi_dur = int(rng.integers(10, 24))

        for step in range(n_steps):
            yr_f = step * dt
            frac = float(np.clip((step - n_burn) / max(n_obs - 1, 1), 0.0, 1.0))
            m_t = m_start + (m_end - m_start) * frac
            b_mult = 1.0 + (beta_mult_end - 1.0) * frac
            w_t = waning_rate * (1.0 + (wane_mult_end - 1.0) * frac)
            if npi_dip and (npi_t0 <= step < npi_t0 + npi_dur):
                b_mult *= float(rng.uniform(0.50, 0.72))

            eps_sh = phi_step * eps_sh + np.sqrt(max(1.0 - phi_step ** 2, 1e-6)) * sig_env * float(rng.standard_normal())
            eps_loc = 0.25 * eps_loc + np.sqrt(1.0 - 0.25 ** 2) * 0.10 * rng.standard_normal(n_nodes)
            seas = 1.0 + seas_amp * np.cos(2.0 * np.pi * (yr_f - phase))
            prev = I / N_p
            prev_eff = (1.0 - m_t) * prev + m_t * (W @ prev)
            beta_eff = R0_base * b_mult * gamma_disc * seas * np.exp(np.clip(eps_sh + eps_loc, -0.65, 0.65))
            lam = beta_eff * prev_eff + imp_prov / np.maximum(S, 1.0)
            p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
            new_exp = rng.binomial(np.maximum(S, 0), np.clip(p_inf, 0.0, 1.0))

            if use_seir:
                new_inf = rng.binomial(np.maximum(E, 0), p_e2i)
                rec = rng.binomial(np.maximum(I, 0), p_rec)
                E = np.maximum(0, E + new_exp - new_inf)
                I = np.maximum(0, I + new_inf - rec)
            else:
                new_inf = new_exp
                rec = rng.binomial(np.maximum(I, 0), p_rec)
                I = np.maximum(0, I + new_inf - rec)

            p_wane = 1.0 - np.exp(-(w_t + birth_rate) * dt)
            waned = rng.binomial(np.maximum(R, 0), np.clip(p_wane, 0.0, 1.0))
            R = np.maximum(0, R + rec - waned)
            S = np.maximum(0, N_p.astype(np.int64) - I - E - R)
            inc_bw[step, :] = new_inf

        return inc_bw

    # Subcritical / near-critical drifting-R_eff stochastic SIR/SEIR metapopulation
    iota_tot = float(np.clip(target_true_ann * max(1.0 - min(r_mid, 0.94), 0.07), 5.0, 3.0e5))
    imp_prov = iota_tot * pop_share

    N_tot = float(max(target_true_ann * 25.0, 1.5e5))
    N_p = np.maximum(np.round(N_tot * pop_share), 2000.0)
    R0_int = 4.5
    s_cap_max = 0.85
    node_hetero = rng.normal(0.0, 0.08, size=n_nodes)

    init_mult = float(rng.uniform(1.6, 3.2)) if post_wave_settle else 1.0
    I = np.maximum(0, np.round(init_mult * (imp_prov / (gamma * max(1.0 - min(reff_start, 0.92), 0.08))))).astype(np.int64)
    E = np.maximum(0, np.round(init_mult * (imp_prov / (sigma_lat * max(1.0 - min(reff_start, 0.92), 0.08))))).astype(np.int64) if use_seir else np.zeros(n_nodes, dtype=np.int64)

    eps_sh = 0.0
    eps_loc = np.zeros(n_nodes)
    phi_step = float(np.sqrt(max(phi_env, 0.0)))
    inc_bw = np.zeros((n_steps, n_nodes), dtype=np.int64)

    npi_t0 = n_burn + int(rng.integers(18, 72))
    npi_dur = int(rng.integers(8, 22))
    step_cap_tot = max(target_true_ann * 1.4, 3000.0)

    for step in range(n_steps):
        yr_f = step * dt
        frac = float(np.clip((step - n_burn) / max(n_obs - 1, 1), 0.0, 1.0))
        r_t = reff_start + (reff_end - reff_start) * frac
        m_t = m_start + (m_end - m_start) * frac
        if npi_dip and (npi_t0 <= step < npi_t0 + npi_dur):
            r_t *= float(rng.uniform(0.45, 0.72))

        # Optional post-wave importation settling (inter-epidemic trough where cases gently settle while R_eff stays near 1)
        imp_mult = (1.6 - 0.8 * frac) if post_wave_settle else 1.0
        soft_damp = 1.0 / (1.0 + float(np.sum(I)) / max(step_cap_tot, 1.0))
        r_vec = np.clip(r_t * (1.0 + node_hetero * frac) * soft_damp, 0.02, 1.18)

        eps_sh = phi_step * eps_sh + np.sqrt(max(1.0 - phi_step ** 2, 1e-6)) * sig_env * float(rng.standard_normal())
        eps_loc = 0.25 * eps_loc + np.sqrt(1.0 - 0.25 ** 2) * 0.11 * rng.standard_normal(n_nodes)
        seas = 1.0 + seas_amp * np.cos(2.0 * np.pi * (yr_f - phase))
        noise_mult = np.exp(np.clip(eps_sh + eps_loc, -0.75, 0.75))

        s_frac = np.minimum(s_cap_max, r_vec / R0_int)
        S_eff = np.maximum(10, np.round(N_p * s_frac)).astype(np.int64)

        prev = I / N_p
        prev_eff = (1.0 - m_t) * prev + m_t * (W @ prev)
        beta_eff = R0_int * gamma_disc * seas * noise_mult
        lam = beta_eff * prev_eff + (imp_prov * imp_mult) / np.maximum(S_eff, 1.0)
        p_inf = 1.0 - np.exp(-np.maximum(lam, 0.0) * dt)
        new_exp = rng.binomial(S_eff, np.clip(p_inf, 0.0, 1.0))

        if use_seir:
            new_inf = rng.binomial(np.maximum(E, 0), p_e2i)
            rec = rng.binomial(np.maximum(I, 0), p_rec)
            E = np.maximum(0, E + new_exp - new_inf)
            I = np.maximum(0, I + new_inf - rec)
        else:
            new_inf = new_exp
            rec = rng.binomial(np.maximum(I, 0), p_rec)
            I = np.maximum(0, I + new_inf - rec)

        inc_bw[step, :] = new_inf

    return inc_bw


def _simulate_negbin_branching_metapop(
    rng: np.random.Generator,
    n_nodes: int,
    reff_start: float,
    reff_end: float,
    target_ann_rep: float,
    p_rep_base: float,
    k_trans: float = 0.5,
    m_start: float = 0.02,
    m_end: float = 0.02,
    seas_amp: float = 0.18,
    phi_env: float = 0.25,
    sig_env: float = 0.09,
    npi_dip: bool = False,
    burn_yrs: int = 5,
    obs_yrs: int = 5,
) -> np.ndarray:
    """Overdispersed NegBin coupled branching/renewal metapopulation (M4 paradigm)."""
    dt = 1.0 / 24.0
    n_burn = burn_yrs * 24
    n_obs = obs_yrs * 24
    n_steps = n_burn + n_obs
    phase = float(rng.uniform(0.0, 1.0))
    pop_share, W = _make_random_coupling_matrix(n_nodes, rng)
    r_mid = 0.5 * (reff_start + reff_end)
    target_true_ann = float(np.clip(target_ann_rep / max(p_rep_base, 0.01), 20.0, 4.0e5))
    iota_bw = float(np.clip(target_true_ann * max(1.0 - min(r_mid, 0.94), 0.07) / 24.0, 0.15, 1.5e4)) * pop_share

    inc_bw = np.zeros((n_steps, n_nodes), dtype=np.int64)
    init_v = np.maximum(0, np.round(iota_bw / max(1.0 - min(reff_start, 0.90), 0.10))).astype(np.int64)
    inc_bw[0, :] = init_v
    inc_bw[1, :] = init_v

    eps_sh = 0.0
    phi_step = float(np.sqrt(max(phi_env, 0.0)))
    npi_t0 = n_burn + int(rng.integers(20, 68))
    npi_dur = int(rng.integers(8, 22))
    step_cap_tot = max(target_true_ann * 0.5, 2000.0)

    for step in range(2, n_steps):
        yr_f = step * dt
        frac = float(np.clip((step - n_burn) / max(n_obs - 1, 1), 0.0, 1.0))
        r_t = reff_start + (reff_end - reff_start) * frac
        m_t = m_start + (m_end - m_start) * frac
        if npi_dip and (npi_t0 <= step < npi_t0 + npi_dur):
            r_t *= float(rng.uniform(0.45, 0.72))

        eps_sh = phi_step * eps_sh + np.sqrt(max(1.0 - phi_step ** 2, 1e-6)) * sig_env * float(rng.standard_normal())
        seas = 1.0 + seas_amp * np.cos(2.0 * np.pi * (yr_f - phase))
        parents_loc = 0.75 * inc_bw[step - 1, :] + 0.25 * inc_bw[step - 2, :]
        parents_eff = (1.0 - m_t) * parents_loc + m_t * (W @ parents_loc)
        soft_damp = 1.0 / (1.0 + float(np.sum(parents_loc)) / max(step_cap_tot, 1.0))
        r_eff_step = float(np.clip(r_t * seas * np.exp(np.clip(eps_sh, -0.5, 0.5)) * soft_damp, 0.01, 1.12))

        p_int = np.round(parents_eff).astype(np.int64)
        sec = np.zeros(n_nodes, dtype=np.int64)
        nz = p_int > 0
        if np.any(nz):
            lam_g = rng.gamma(p_int[nz] * k_trans, r_eff_step / k_trans)
            sec[nz] = rng.poisson(np.minimum(lam_g, 1e6))
        inc_bw[step, :] = sec + rng.poisson(np.maximum(iota_bw, 0.0))

    return inc_bw


def _simulate_single_trajectory(args) -> dict:
    """Worker simulating one complete 60-month multi-node trajectory and extracting all 24 indicators + 7 meta-features."""
    traj_id, regime_name, y_label, seed = args
    rng = np.random.default_rng(seed)

    n_nodes = int(rng.choice([8, 12, 16, 24, 31]))
    use_seir = bool(rng.random() < 0.45)
    use_branch = bool(rng.random() < 0.22)
    dynamical_cycles = False
    post_wave_settle = False

    p_rep_base = float(10.0 ** rng.uniform(np.log10(0.03), np.log10(0.45)))
    ramp_mult = 1.0
    step_mult = 1.0
    obs_negbin_k = None
    delay_mo = 0.0
    phi_env = float(rng.uniform(0.0, 0.30))
    sig_env = float(rng.uniform(0.06, 0.15))
    seas_amp = float(rng.uniform(0.08, 0.36))
    m_start = float(rng.uniform(0.005, 0.035))
    m_end = m_start
    npi_dip = False

    # STRICT VOLUME-MATCHED SAMPLING across negative & positive regimes:
    if regime_name in ("N3_Sparse_Elimination", "P4_Sparse_Resurgence"):
        # Genuine sparse regime with substantial zero-month fadeouts (<200/yr, down to 5/yr)
        target_ann_rep = float(10.0 ** rng.uniform(np.log10(5.0), np.log10(200.0)))
    elif regime_name in ("N6_Stationary_Endemic_Or_Clusters", "P3_Cyclical_Saturated_Resurgence"):
        target_ann_rep = float(10.0 ** rng.uniform(np.log10(400.0), np.log10(12000.0)))
    else:
        target_ann_rep = float(10.0 ** rng.uniform(np.log10(200.0), np.log10(12000.0)))

    # Regime-specific mechanistic parameters
    if regime_name == "N1_Deep_Elimination":
        r0 = float(rng.uniform(0.10, 0.55))
        r1 = float(np.clip(r0 + rng.uniform(-0.08, 0.08), 0.08, 0.60))
    elif regime_name == "N2_Active_Retreat":
        r0 = float(rng.uniform(0.65, 0.90))
        r1 = float(rng.uniform(0.10, 0.50))
        m_start = float(rng.uniform(0.02, 0.07))
        m_end = float(rng.uniform(0.003, 0.02))
    elif regime_name == "N3_Sparse_Elimination":
        r0 = float(rng.uniform(0.10, 0.60))
        r1 = float(rng.uniform(0.08, min(r0 + 0.05, 0.58)))
        p_rep_base = float(10.0 ** rng.uniform(np.log10(0.015), np.log10(0.20)))
    elif regime_name == "N4_Confounded_Ascertainment_Ramp":
        # Strong positive reporting trend / step-jump while truly subcritical (anti-growth-shortcut!)
        r0 = float(rng.uniform(0.12, 0.58))
        r1 = float(np.clip(r0 + rng.uniform(-0.05, 0.08), 0.10, 0.62))
        if rng.random() < 0.72:
            ramp_mult = float(rng.uniform(1.60, 3.00))  # +60% to +200% linear ascertainment ramp!
        else:
            step_mult = float(rng.uniform(1.50, 2.50))  # reporting-system step-change jump!
    elif regime_name == "N5_Confounded_Overdisp_Delay":
        r0 = float(rng.uniform(0.15, 0.60))
        r1 = float(np.clip(r0 + rng.uniform(-0.08, 0.10), 0.10, 0.64))
        obs_negbin_k = float(rng.uniform(3.0, 14.0))
        delay_mo = float(rng.uniform(0.25, 1.10)) if rng.random() < 0.70 else 0.0
        phi_env = float(rng.uniform(0.25, 0.65))
        sig_env = float(rng.uniform(0.12, 0.24))
        # 25% also carry mild ascertainment ramp (+40-90%)
        if rng.random() < 0.25:
            ramp_mult = float(rng.uniform(1.40, 1.90))
    elif regime_name == "N6_Stationary_Endemic_Or_Clusters":
        if rng.random() < 0.45:
            # Stationary controlled endemic cycles (high baseline AR(1), stable or gently damped!)
            dynamical_cycles = True
            use_branch = False
            r0 = 1.0
            r1 = float(rng.uniform(0.85, 1.00))
            seas_amp = float(rng.uniform(0.20, 0.40))
            m_start = float(rng.uniform(0.015, 0.045))
            m_end = float(rng.uniform(0.006, m_start))
        else:
            # Near-critical stationary superspreading clusters (no upward drift)
            use_branch = True
            r0 = float(rng.uniform(0.55, 0.76))
            r1 = float(np.clip(r0 + rng.uniform(-0.10, 0.05), 0.45, 0.78))
            obs_negbin_k = float(rng.uniform(4.0, 15.0)) if rng.random() < 0.5 else None
    elif regime_name == "P1_Slow_Critical_Approach":
        # Strictly pre-surge slow approach R_eff -> 1-
        r0 = float(rng.uniform(0.62, 0.85))
        r1 = float(rng.uniform(0.91, 1.01))
        m_start = float(rng.uniform(0.015, 0.05))
        m_end = float(rng.uniform(m_start, 0.12))
    elif regime_name == "P2_Sustained_NearCritical_Plateau":
        # Latent pre-surge plateau hovering just below criticality (flat or gently settling inter-epidemic trough!)
        r0 = float(rng.uniform(0.86, 0.96))
        r1 = float(np.clip(r0 + rng.uniform(-0.02, 0.05), 0.88, 0.99))
        post_wave_settle = bool(rng.random() < 0.40)
        m_start = float(rng.uniform(0.03, 0.08))
        m_end = float(rng.uniform(m_start, 0.14))
    elif regime_name == "P3_Cyclical_Saturated_Resurgence":
        # High-endemicity cyclical regime with slow immunity waning & spatial re-coupling
        dynamical_cycles = True
        use_branch = False
        r0 = 1.0
        r1 = float(rng.uniform(1.08, 1.30))
        seas_amp = float(rng.uniform(0.18, 0.40))
        m_start = float(rng.uniform(0.02, 0.06))
        m_end = float(rng.uniform(m_start + 0.03, 0.18))
        npi_dip = bool(rng.random() < 0.30)
    elif regime_name == "P4_Sparse_Resurgence":
        # Sparse emerging resurgence (<200/yr) where AR(1) is attenuated by thinning
        r0 = float(rng.uniform(0.55, 0.82))
        r1 = float(rng.uniform(0.90, 1.04))
        p_rep_base = float(10.0 ** rng.uniform(np.log10(0.015), np.log10(0.15)))
        m_start = float(rng.uniform(0.015, 0.05))
        m_end = float(rng.uniform(m_start, 0.12))
    elif regime_name == "P5_Noisy_Overdisp_Resurgence":
        # Near-critical under NegBin overdispersion, optional delay, and frequent transient NPI dip
        r0 = float(rng.uniform(0.70, 0.92))
        r1 = float(rng.uniform(0.91, 1.02))
        obs_negbin_k = float(rng.uniform(3.0, 14.0))
        delay_mo = float(rng.uniform(0.15, 0.65)) if rng.random() < 0.45 else 0.0
        npi_dip = bool(rng.random() < 0.45)
        post_wave_settle = bool((not npi_dip) and rng.random() < 0.25)
        m_start = float(rng.uniform(0.02, 0.06))
        m_end = float(rng.uniform(m_start, 0.14))
    elif regime_name == "P6_Spatial_ReCoupling_Resurgence":
        use_branch = False
        r0 = float(rng.uniform(0.72, 0.90))
        r1 = float(rng.uniform(0.92, 1.01))
        post_wave_settle = bool(rng.random() < 0.30)
        m_start = float(rng.uniform(0.008, 0.025))
        m_end = float(rng.uniform(0.07, 0.20))
    else:
        raise ValueError(f"Unknown regime: {regime_name}")

    # Run mechanistic simulator (5-yr burn-in + 5-yr observation)
    if use_branch:
        k_tr = float(rng.uniform(0.25, 2.5))
        inc_bw = _simulate_negbin_branching_metapop(
            rng, n_nodes, r0, r1, target_ann_rep, p_rep_base,
            k_trans=k_tr, m_start=m_start, m_end=m_end,
            seas_amp=seas_amp, phi_env=phi_env, sig_env=sig_env, npi_dip=npi_dip,
            burn_yrs=5, obs_yrs=5,
        )
    else:
        inc_bw = _simulate_sirs_or_seirv_metapop(
            rng, n_nodes, r0, r1, target_ann_rep, p_rep_base,
            use_seir=use_seir, dynamical_cycles=dynamical_cycles,
            m_start=m_start, m_end=m_end, seas_amp=seas_amp,
            phi_env=phi_env, sig_env=sig_env, npi_dip=npi_dip,
            post_wave_settle=post_wave_settle, burn_yrs=5, obs_yrs=5,
        )

    burn_bw = 5 * 24
    obs_bw = 5 * 24
    n_steps = burn_bw + obs_bw
    frac_arr = np.clip((np.arange(n_steps) - burn_bw) / max(obs_bw - 1, 1), 0.0, 1.0)

    if ramp_mult > 1.0:
        scale_t = (1.0 + (ramp_mult - 1.0) * frac_arr) / (0.5 * (1.0 + ramp_mult))
    elif step_mult > 1.0:
        jump_idx = burn_bw + int(rng.integers(30, 90))
        raw_s = np.where(np.arange(n_steps) >= jump_idx, step_mult, 1.0)
        scale_t = raw_s / float(np.mean(raw_s[burn_bw:]))
    else:
        scale_t = np.ones(n_steps, dtype=float)

    p_t = np.clip(p_rep_base * scale_t, 0.002, 1.0)
    if obs_negbin_k is not None:
        rep_bw = _draw_negbin_mat(inc_bw.astype(float) * p_t[:, None], obs_negbin_k, rng)
    else:
        rep_bw = rng.binomial(inc_bw, p_t[:, None])

    if delay_mo > 0.0:
        rep_bw = _apply_biweekly_delay(rep_bw, delay_mo, rng)

    obs_only = rep_bw[burn_bw : burn_bw + obs_bw, :]
    mo_mat = obs_only.reshape(60, 2, n_nodes).sum(axis=1).astype(float)
    mo_nat = mo_mat.sum(axis=1)

    yrs = np.repeat(np.arange(2001, 2006), 12)
    mos = np.tile(np.arange(1, 13), 5)

    feats = compute_temporal_window_features(mo_nat, mos, yrs)
    sp_feats = compute_spatial_window_features(mo_mat, mos, yrs)
    feats.update(sp_feats)

    feats["traj_id"] = traj_id
    feats["regime"] = regime_name
    feats["y"] = int(y_label)
    feats["n_nodes"] = n_nodes
    feats["ann_mean"] = float(mo_nat.sum() / 5.0)
    feats["r_start"] = round(r0, 3)
    feats["r_end"] = round(r1, 3)
    feats["dynamical_cycles"] = int(dynamical_cycles)
    feats["ramp_mult"] = round(ramp_mult, 3)
    feats["delay_mo"] = round(delay_mo, 3)
    feats["obs_negbin_k"] = round(obs_negbin_k, 2) if obs_negbin_k is not None else np.nan
    return feats


def generate_synthetic_corpus(
    n_per_regime: int = 250,
    base_seed: int = 20261203,
    train_frac: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate `12 * n_per_regime` strictly pure-synthetic 60-month metapopulation trajectories
    and split deterministically (stratified by regime) into synthetic train and holdout sets.
    """
    t0 = time.time()
    tasks = []
    tid = 0
    for r_idx, (reg_name, y_lbl) in enumerate(REGIME_SPECS):
        for k in range(n_per_regime):
            seed = base_seed + r_idx * 10000 + k * 37
            tasks.append((tid, reg_name, y_lbl, seed))
            tid += 1

    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        rows = list(ex.map(_simulate_single_trajectory, tasks, chunksize=16))

    df = pd.DataFrame(rows)
    n_tr_per = int(round(n_per_regime * train_frac))
    df["split"] = "holdout"
    for reg_name, _ in REGIME_SPECS:
        idx = df.index[df["regime"] == reg_name].values
        df.loc[idx[:n_tr_per], "split"] = "train"

    df_train = df[df["split"] == "train"].reset_index(drop=True)
    df_hold = df[df["split"] == "holdout"].reset_index(drop=True)
    print(
        f"Generated {len(df)} pure-synthetic 60-mo metapopulation trajectories "
        f"(train={len(df_train)}, holdout={len(df_hold)}) in {time.time() - t0:.1f}s."
    )
    return df_train, df_hold


if __name__ == "__main__":
    from scipy import stats
    df_tr, df_ho = generate_synthetic_corpus(n_per_regime=60, base_seed=20261203)
    df_all = pd.concat([df_tr, df_ho], ignore_index=True)
    y = df_all["y"].values
    pos_v = df_all.loc[y == 1, "ann_mean"].values
    neg_v = df_all.loc[y == 0, "ann_mean"].values
    u, _ = stats.mannwhitneyu(pos_v, neg_v)
    print(f"Volume-neutrality check: Naive ann_mean AUC = {u / (len(pos_v) * len(neg_v)):.4f} (median pos={np.median(pos_v):.0f}, neg={np.median(neg_v):.0f})")
    print("\nRegime summary:")
    print(df_all.groupby(["regime", "y"]).agg(
        n=("y", "count"),
        med_vol=("ann_mean", "median"),
        med_ar1=("csd_ar1_spearman", "median"),
        med_dfa=("info_dfa_alpha", "median"),
        med_sync=("sp_fixed_sync", "median"),
        med_rt=("epi_cori_rt_mean", "median"),
        med_gr=("epi_log_growth_rate", "median"),
        med_zero=("meta_zero_frac", "median"),
    ).round(3).to_string())
    print("\nUnivariate AUC on synthetic corpus:")
    for col in ALL_SPATIOTEMPORAL_COLS:
        m = np.isfinite(df_all[col].values)
        p = df_all.loc[m & (y == 1), col].values
        q = df_all.loc[m & (y == 0), col].values
        auc = float(stats.mannwhitneyu(p, q)[0] / (len(p) * len(q))) if (len(p) > 5 and len(q) > 5) else np.nan
        print(f"  {col:28s}: AUC={auc:.4f}  (finite={m.mean()*100:.1f}%)")
