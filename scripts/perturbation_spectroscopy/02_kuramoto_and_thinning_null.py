"""
Module 2: Continuous Kuramoto Phase Spectroscopy (2004-2025) & Exact Poisson-Thinning Null Models

Computes:
1. Rolling 24-month spatial synchrony & Kuramoto order parameter R(t) from 2004 to 2025
   - Raw deseasonalized pairwise correlation
   - HepB-residualized deseasonalized correlation (removing synchronized healthcare-reporting shocks)
   - Strictly trend-free, HepB-residualized monthly growth-rate synchrony (dd_adj)
   - Hilbert instantaneous-phase Kuramoto order parameter R_Hilbert(t)
2. Annual circular-phase Kuramoto order parameter R_phase(y) (2004-2025) & 31-province phase unit vectors
   for Pre-NPI (2015-2019) vs Post-NPI (2023-2025) phase-rose plots (Fig 2d)
3. Era-split synchrony with 1,000-replicate province-block bootstrap 95% CIs (2010-2019, 2015-2019, 2020-2022, 2023-2025)
4. 1,000-replicate exact Binomial/Poisson-thinning null models testing whether:
   - Rubella & Measles synchrony collapse exceeds finite-count Poisson attenuation
   - Mumps synchrony surge occurs AGAINST a 67% volume drop
   - Pertussis synchrony surge survives 87% downsampling to pre-NPI volumes
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
OUT_DIR = ROOT / "spectroscopy/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DAYS_STD = 30.4375
MONTH_DAYS = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def days_in_month(y: int, m: int) -> int:
    if m == 2 and (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)):
        return 29
    return MONTH_DAYS[m]


def deseasonalize(mat_log: pd.DataFrame) -> pd.DataFrame:
    mos = np.array([ym % 100 for ym in mat_log.index])
    out = mat_log.copy()
    for mo in range(1, 13):
        mk = mos == mo
        if mk.sum() > 0:
            out.loc[mk] = mat_log.loc[mk] - mat_log.loc[mk].mean(axis=0)
    return out


def residualize_against_hepb(mat_d: pd.DataFrame, hb_d: pd.DataFrame) -> pd.DataFrame:
    out = mat_d.copy()
    for c in mat_d.columns:
        if c not in hb_d.columns:
            continue
        v = mat_d[c].notna() & hb_d[c].notna()
        if v.sum() > 6 and hb_d.loc[v, c].std() > 1e-10:
            b = np.polyfit(hb_d.loc[v, c].values, mat_d.loc[v, c].values, 1)
            out.loc[v, c] = mat_d.loc[v, c].values - np.polyval(b, hb_d.loc[v, c].values)
    return out


def mean_upper_corr(mat: pd.DataFrame) -> tuple[float, np.ndarray]:
    c = mat.corr().values
    iu = np.triu_indices_from(c, k=1)
    vals = c[iu]
    return float(np.nanmean(vals)), c


def block_boot_mean_corr(cmat: np.ndarray, rng: np.random.Generator, n_boot: int = 1000) -> tuple[float, float]:
    """Province-level bootstrap (resampling provinces with replacement, off-diagonal pairs)."""
    n = cmat.shape[0]
    boots = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        sub = cmat[np.ix_(idx, idx)]
        # Exclude identical resampled province pairs where i == j in original index
        same = idx[:, None] == idx[None, :]
        mask = np.triu(~same, k=1)
        vals = sub[mask]
        boots[b] = np.nanmean(vals) if len(vals) > 0 else np.nan
    return float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def hilbert_kuramoto_series(mat_log: pd.DataFrame) -> pd.Series:
    """Compute instantaneous Kuramoto order parameter R(t) across provinces via Hilbert transform."""
    m = mat_log.interpolate(limit=2).dropna(axis=1)
    if m.shape[1] < 10 or m.shape[0] < 24:
        return pd.Series(dtype=float)
    X = m.values.astype(float)
    t = np.arange(X.shape[0])
    X_dt = np.zeros_like(X)
    valid_cols = []
    for j in range(X.shape[1]):
        if np.std(X[:, j]) < 1e-9:
            continue
        # Remove linear trend
        p = np.polyfit(t, X[:, j], 1)
        X_dt[:, j] = X[:, j] - np.polyval(p, t)
        valid_cols.append(j)
    X_dt = X_dt[:, valid_cols]
    analytic = signal.hilbert(X_dt, axis=0)
    phases = np.angle(analytic)
    R_t = np.abs(np.mean(np.exp(1j * phases), axis=1))
    return pd.Series(R_t, index=m.index)


def compute_annual_phase_vectors(df_pm: pd.DataFrame, disease: str, y0: int, y1: int, col: str = "cases_strict", min_cases: int = 5):
    """For each province-year, compute circular mean phase phi_iy; also compute era-averaged phase per province."""
    sub = df_pm[(df_pm.disease == disease) & (df_pm.year.between(y0, y1)) & df_pm[col].notna()].copy()
    theta = 2.0 * np.pi * (np.arange(1, 13) - 0.5) / 12.0
    yr_rows = []
    prov_yr_phis = []
    for yr, gy in sub.groupby("year"):
        phis = []
        for adcode, gp in gy.groupby("adcode"):
            if len(gp) != 12:
                continue
            gp = gp.sort_values("month")
            cnt = gp[col].values.astype(float)
            tot = cnt.sum()
            if tot < min_cases:
                continue
            days = np.array([days_in_month(int(yr), m) for m in range(1, 13)], dtype=float)
            adj = cnt * (DAYS_STD / days)
            z = np.sum(adj * np.exp(1j * theta)) / np.sum(adj)
            if np.abs(z) > 0.03:
                phi = float(np.angle(z))
                phis.append(phi)
                prov_yr_phis.append((adcode, int(yr), phi, float(np.abs(z)), float(tot)))
        if len(phis) >= 8:
            z_k = np.mean(np.exp(1j * np.array(phis)))
            yr_rows.append(
                dict(
                    disease=disease,
                    year=int(yr),
                    n_active_provs=len(phis),
                    kuramoto_R_phase=round(float(np.abs(z_k)), 4),
                    mean_phase_rad=round(float(np.angle(z_k)), 4),
                    mean_phase_month=round(((float(np.angle(z_k)) % (2 * np.pi)) / (2 * np.pi)) * 12.0 + 0.5, 3),
                )
            )
    return pd.DataFrame(yr_rows), pd.DataFrame(prov_yr_phis, columns=["adcode", "year", "phi_rad", "r1", "cases"])


def run_module2():
    rng = np.random.default_rng(2026)
    conn = sqlite3.connect(DB_PATH)
    df_pm = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict, cases_augmented
        FROM case_province_month
        WHERE adcode != '000000' AND year >= 2004
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    df_prov = pd.read_sql_query(
        "SELECT adcode, location, region, population_latitude_2010 AS lat, population_longitude_2010 AS lon FROM dim_province WHERE scope='province'",
        conn,
    ).set_index("adcode")
    conn.close()

    df_pm["ym"] = df_pm["year"] * 100 + df_pm["month"]

    # HepB negative control matrix (31 provinces, 2004-2025)
    hepb_raw = df_pm[(df_pm.disease == "Hepatitis B") & df_pm.cases_strict.notna()].pivot(
        index="ym", columns="adcode", values="cases_strict"
    )
    hepb_log = np.log1p(hepb_raw)

    # 1. Era-split synchrony with province-block bootstrap 95% CIs (raw, deseasonalized, HepB-adj des, HepB-adj diff, Kuramoto)
    diseases = ["Pertussis", "Mumps", "Measles", "Rubella", "ECM", "JE", "Hepatitis A", "Hepatitis B"]
    eras = [
        ("2010-2019", 2010, 2019),
        ("2015-2019", 2015, 2019),
        ("2020-2022", 2020, 2022),
        ("2023-2025", 2023, 2025),
    ]

    era_rows = []
    era_raw_mats = {}
    for d in diseases:
        for lbl, y0, y1 in eras:
            sub = df_pm[(df_pm.disease == d) & df_pm.year.between(y0, y1)]
            # Prefer strict; if < 15 provinces with >=80% strict months, also record augmented tag
            n_exp = (y1 - y0 + 1) * 12
            piv_s = sub[sub.cases_strict.notna()].pivot(index="ym", columns="adcode", values="cases_strict")
            piv_s = piv_s.loc[:, piv_s.notna().sum() >= int(0.8 * n_exp)]
            src = "strict"
            piv = piv_s
            if piv.shape[1] < 15:
                piv_a = sub[sub.cases_augmented.notna()].pivot(index="ym", columns="adcode", values="cases_augmented")
                piv_a = piv_a.loc[:, piv_a.notna().sum() >= int(0.8 * n_exp)]
                if piv_a.shape[1] >= 15:
                    piv = piv_a
                    src = "augmented"
                else:
                    continue

            era_raw_mats[(d, lbl)] = (piv, src)
            lg = np.log1p(piv)
            des = deseasonalize(lg)
            dd = des.diff().dropna(how="all")

            # HepB residualized (for all non-HepB pathogens)
            hb_sub = hepb_log.reindex(index=lg.index, columns=lg.columns)
            hb_des = deseasonalize(hb_sub)
            hb_dd = hb_des.diff().dropna(how="all")
            if d == "Hepatitis B":
                des_adj = des.copy()
                dd_adj = dd.copy()
            else:
                des_adj = residualize_against_hepb(des, hb_des)
                dd_adj = residualize_against_hepb(dd, hb_dd)

            r_des, c_des = mean_upper_corr(des)
            r_des_adj, c_des_adj = mean_upper_corr(des_adj)
            r_dd, c_dd = mean_upper_corr(dd)
            r_dd_adj, c_dd_adj = mean_upper_corr(dd_adj)

            ci_des_adj = block_boot_mean_corr(c_des_adj, rng, 1000)
            ci_dd_adj = block_boot_mean_corr(c_dd_adj, rng, 1000)

            # Hilbert Kuramoto within era (trim 3 edge months on each end)
            R_hilb_s = hilbert_kuramoto_series(lg)
            if len(R_hilb_s) > 12:
                R_hilb_mean = float(R_hilb_s.iloc[3:-3].mean())
            else:
                R_hilb_mean = np.nan

            # Annual circular phase Kuramoto
            ann_ph, _ = compute_annual_phase_vectors(df_pm, d, y0, y1, col="cases_strict" if src == "strict" else "cases_augmented", min_cases=10)
            R_ann_mean = float(ann_ph["kuramoto_R_phase"].mean()) if len(ann_ph) > 0 else np.nan

            era_rows.append(
                dict(
                    disease=d,
                    era=lbl,
                    data_version=src,
                    n_prov=piv.shape[1],
                    mean_prov_mo_cases=round(float(np.nanmean(piv.values)), 2),
                    r_des=round(r_des, 4),
                    r_des_hepb_adj=round(r_des_adj, 4),
                    r_des_adj_ci_lo=round(ci_des_adj[0], 4),
                    r_des_adj_ci_hi=round(ci_des_adj[1], 4),
                    r_dd=round(r_dd, 4),
                    r_dd_hepb_adj=round(r_dd_adj, 4),
                    r_dd_adj_ci_lo=round(ci_dd_adj[0], 4),
                    r_dd_adj_ci_hi=round(ci_dd_adj[1], 4),
                    kuramoto_hilbert=round(R_hilb_mean, 4) if not np.isnan(R_hilb_mean) else np.nan,
                    kuramoto_ann_phase=round(R_ann_mean, 4) if not np.isnan(R_ann_mean) else np.nan,
                )
            )
    df_era = pd.DataFrame(era_rows)
    df_era.to_csv(OUT_DIR / "spec2_era_synchrony_boot.csv", index=False)

    # 2. Continuous 24-month rolling spectroscopy (2004-2025) for the 5 core continuous-coverage pathogens
    #    (Pertussis [uses strict>=2004 provinces + all 31 from 2018], Mumps, Measles, Rubella, HepA, HepB)
    roll_rows = []
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "Hepatitis A", "Hepatitis B"]:
        sub = df_pm[(df_pm.disease == d) & df_pm.cases_strict.notna()]
        piv_full = sub.pivot(index="ym", columns="adcode", values="cases_strict").sort_index()
        # For continuous Hilbert R(t), use provinces complete over 2005-2025 (or augmented fallback for Pertussis 2004-2017 if needed)
        piv_aug = df_pm[(df_pm.disease == d) & df_pm.cases_augmented.notna()].pivot(
            index="ym", columns="adcode", values="cases_augmented"
        ).sort_index()
        yms = sorted(piv_full.index)
        win = 24
        # Full-span Hilbert instantaneous Kuramoto on strict-complete cols (or augmented for Pertussis/Measles if <20 strict over 22y)
        col_src = piv_full.loc[:, piv_full.notna().mean() >= 0.90]
        if col_src.shape[1] < 18 and piv_aug.shape[1] >= 18:
            col_src = piv_aug.loc[:, piv_aug.notna().mean() >= 0.90]
        R_hilb_full = hilbert_kuramoto_series(np.log1p(col_src))
        # Smooth Hilbert R(t) with 12-month centered rolling mean
        R_hilb_sm = R_hilb_full.rolling(12, center=True, min_periods=6).mean()

        for end_i in range(win - 1, len(yms)):
            w_yms = yms[end_i - win + 1 : end_i + 1]
            center_ym = w_yms[win // 2]
            m = piv_full.loc[w_yms]
            m = m.loc[:, m.notna().sum() >= 20]
            if m.shape[1] < 15:
                continue
            lg = np.log1p(m)
            des = deseasonalize(lg)
            dd = des.diff().dropna(how="all")
            hb_w = hepb_log.reindex(index=lg.index, columns=lg.columns)
            hb_des = deseasonalize(hb_w)
            hb_dd = hb_des.diff().dropna(how="all")
            if d == "Hepatitis B":
                des_adj, dd_adj = des, dd
            else:
                des_adj = residualize_against_hepb(des, hb_des)
                dd_adj = residualize_against_hepb(dd, hb_dd)
            r_des_a, _ = mean_upper_corr(des_adj)
            r_dd_a, _ = mean_upper_corr(dd_adj)
            r_des_raw, _ = mean_upper_corr(des)
            # Local Hilbert Kuramoto inside this exact 24-month window
            R_loc_s = hilbert_kuramoto_series(lg)
            R_loc = float(R_loc_s.iloc[2:-2].mean()) if len(R_loc_s) > 8 else np.nan
            roll_rows.append(
                dict(
                    disease=d,
                    center_ym=int(center_ym),
                    center_year=round(center_ym // 100 + ((center_ym % 100) - 0.5) / 12.0, 4),
                    end_ym=int(w_yms[-1]),
                    n_prov=m.shape[1],
                    r_des_raw=round(r_des_raw, 4),
                    r_des_hepb_adj=round(r_des_a, 4),
                    r_dd_hepb_adj=round(r_dd_a, 4),
                    kuramoto_hilbert_win=round(R_loc, 4) if not np.isnan(R_loc) else np.nan,
                    kuramoto_hilbert_full12=round(float(R_hilb_sm.get(center_ym, np.nan)), 4),
                )
            )
    df_roll = pd.DataFrame(roll_rows)
    df_roll.to_csv(OUT_DIR / "spec2_rolling_kuramoto_2004_2025.csv", index=False)

    # 3. Annual circular Kuramoto phase R(y) (2004-2025) & 31-province phase vectors for Pre (2015-19) vs Post (2023-25)
    ann_ph_all = []
    rose_rows = []
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "JE", "Hepatitis A", "Hepatitis B"]:
        ann_df, _ = compute_annual_phase_vectors(df_pm, d, 2004, 2025, col="cases_strict", min_cases=10)
        ann_ph_all.append(ann_df)
        for era_lbl, y0, y1 in [("Pre (2015-2019)", 2015, 2019), ("NPI (2020-2022)", 2020, 2022), ("Post (2023-2025)", 2023, 2025)]:
            _, p_df = compute_annual_phase_vectors(df_pm, d, y0, y1, col="cases_strict", min_cases=5)
            if len(p_df) == 0:
                continue
            # Circular mean phase per province within era
            for adcode, gp in p_df.groupby("adcode"):
                z_p = np.mean(np.exp(1j * gp["phi_rad"].values))
                phi_m = float(np.angle(z_p))
                rose_rows.append(
                    dict(
                        disease=d,
                        era=era_lbl,
                        adcode=adcode,
                        location=df_prov.loc[adcode, "location"] if adcode in df_prov.index else adcode,
                        region=df_prov.loc[adcode, "region"] if adcode in df_prov.index else "",
                        phi_rad=round(phi_m, 4),
                        peak_month=round(((phi_m % (2 * np.pi)) / (2 * np.pi)) * 12.0 + 0.5, 3),
                        consistency_r=round(float(np.abs(z_p)), 4),
                        mean_annual_cases=round(float(gp["cases"].mean()), 1),
                    )
                )
    pd.concat(ann_ph_all, ignore_index=True).to_csv(OUT_DIR / "spec2_annual_kuramoto_phase.csv", index=False)
    pd.DataFrame(rose_rows).to_csv(OUT_DIR / "spec2_provincial_phase_rose.csv", index=False)

    # 4. 1,000-replicate EXACT Poisson/Binomial-Thinning Null Models (both raw & HepB-adjusted!)
    #    Tests 36-month matched windows: Pre36 (2017-2019) vs Post36 (2023-2025), AND Pre36_mid (2014-2016) for Measles!
    thin_rows = []
    thin_dist_rows = []
    comparisons = [
        ("Rubella", 2017, 2019, 2023, 2025, "2017-2019 vs 2023-2025"),
        ("Mumps", 2017, 2019, 2023, 2025, "2017-2019 vs 2023-2025"),
        ("Pertussis", 2017, 2019, 2023, 2025, "2017-2019 vs 2023-2025"),
        ("Measles", 2014, 2016, 2023, 2025, "2014-2016 (pre-elim) vs 2023-2025"),
        ("Measles", 2017, 2019, 2023, 2025, "2017-2019 (near-elim) vs 2023-2025"),
        ("Hepatitis A", 2017, 2019, 2023, 2025, "2017-2019 vs 2023-2025"),
    ]
    n_sim = 1000
    for d, y0, y1, p0, p1, clbl in comparisons:
        sub_pre = df_pm[(df_pm.disease == d) & df_pm.year.between(y0, y1) & df_pm.cases_strict.notna()].pivot(
            index="ym", columns="adcode", values="cases_strict"
        )
        sub_post = df_pm[(df_pm.disease == d) & df_pm.year.between(p0, p1) & df_pm.cases_strict.notna()].pivot(
            index="ym", columns="adcode", values="cases_strict"
        )
        common = sorted(
            set(sub_pre.columns[sub_pre.notna().sum() >= 30]) & set(sub_post.columns[sub_post.notna().sum() >= 30])
        )
        m_pre = sub_pre[common].fillna(0.0)
        m_post = sub_post[common].fillna(0.0)
        hb_pre = deseasonalize(hepb_log.reindex(index=m_pre.index, columns=common))
        hb_post = deseasonalize(hepb_log.reindex(index=m_post.index, columns=common))
        hb_pre_dd = hb_pre.diff().dropna()
        hb_post_dd = hb_post.diff().dropna()

        hb_pre_arr = hb_pre.values
        hb_post_arr = hb_post.values
        hb_pre_dd_arr = hb_pre_dd.values
        hb_post_dd_arr = hb_post_dd.values
        mos_pre = np.array([ym % 100 for ym in m_pre.index])
        mos_post = np.array([ym % 100 for ym in m_post.index])
        iu_c = np.triu_indices(len(common), k=1)

        # Precompute centered HepB denominators for O(1) vectorized OLS residualization!
        def prep_hb(H):
            H0 = np.nan_to_num(H, nan=0.0)
            Hc = H0 - H0.mean(axis=0, keepdims=True)
            denom = np.sum(Hc * Hc, axis=0, keepdims=True)
            denom = np.where(denom > 1e-12, denom, 1.0)
            return Hc, denom

        h_pre_c, h_pre_d = prep_hb(hb_pre_arr)
        h_post_c, h_post_d = prep_hb(hb_post_arr)
        h_pre_ddc, h_pre_ddd = prep_hb(hb_pre_dd_arr)
        h_post_ddc, h_post_ddd = prep_hb(hb_post_dd_arr)

        def eval_metrics_fast(arr_cnt, mos_idx, hc, hd, hddc, hddd):
            lg = np.log1p(arr_cnt)
            des = lg.copy()
            for mo in range(1, 13):
                mk = mos_idx == mo
                if mk.any():
                    des[mk] -= lg[mk].mean(axis=0, keepdims=True)
            # Vectorized columnwise OLS residualization against HepB
            des_c = des - des.mean(axis=0, keepdims=True)
            b1 = np.sum(des_c * hc, axis=0, keepdims=True) / hd
            res_d = des_c - b1 * hc
            sd1 = res_d.std(axis=0, keepdims=True)
            ok1 = sd1[0] > 1e-10
            z1 = np.divide(res_d, np.where(sd1 > 1e-10, sd1, 1.0))
            c1 = (z1.T @ z1) / res_d.shape[0]
            vp1 = np.outer(ok1, ok1)[iu_c]
            r1 = float(np.mean(c1[iu_c][vp1])) if vp1.any() else 0.0

            dd = np.diff(des, axis=0)
            dd_c = dd - dd.mean(axis=0, keepdims=True)
            b2 = np.sum(dd_c * hddc, axis=0, keepdims=True) / hddd
            res_dd = dd_c - b2 * hddc
            sd2 = res_dd.std(axis=0, keepdims=True)
            ok2 = sd2[0] > 1e-10
            z2 = np.divide(res_dd, np.where(sd2 > 1e-10, sd2, 1.0))
            c2 = (z2.T @ z2) / res_dd.shape[0]
            vp2 = np.outer(ok2, ok2)[iu_c]
            r2 = float(np.mean(c2[iu_c][vp2])) if vp2.any() else 0.0
            return r1, r2

        pre_des, pre_dd = eval_metrics_fast(m_pre.values, mos_pre, h_pre_c, h_pre_d, h_pre_ddc, h_pre_ddd)
        post_des, post_dd = eval_metrics_fast(m_post.values, mos_post, h_post_c, h_post_d, h_post_ddc, h_post_ddd)
        ratio = float(m_post.values.sum()) / max(float(m_pre.values.sum()), 1.0)

        sim_des = np.empty(n_sim)
        sim_dd = np.empty(n_sim)
        if ratio < 1.0:
            # Downsample Pre -> Post exact total volume
            base_arr = np.round(m_pre.values).astype(int)
            mode = "thin_pre_to_post"
            p_thin = np.clip(ratio, 0.0, 1.0)
            for s in range(n_sim):
                th = rng.binomial(base_arr, p_thin)
                sim_des[s], sim_dd[s] = eval_metrics_fast(th, mos_pre, h_pre_c, h_pre_d, h_pre_ddc, h_pre_ddd)
            p_low_des = (np.sum(sim_des <= post_des) + 1) / (n_sim + 1)
            p_high_des = (np.sum(sim_des >= post_des) + 1) / (n_sim + 1)
            p_low_dd = (np.sum(sim_dd <= post_dd) + 1) / (n_sim + 1)
            p_high_dd = (np.sum(sim_dd >= post_dd) + 1) / (n_sim + 1)
        else:
            # Volume surged (Pertussis): downsample Post -> Pre exact total volume
            base_arr = np.round(m_post.values).astype(int)
            mode = "thin_post_to_pre"
            p_thin = np.clip(1.0 / ratio, 0.0, 1.0)
            for s in range(n_sim):
                th = rng.binomial(base_arr, p_thin)
                sim_des[s], sim_dd[s] = eval_metrics_fast(th, mos_post, h_post_c, h_post_d, h_post_ddc, h_post_ddd)
            p_low_des = (np.sum(sim_des <= pre_des) + 1) / (n_sim + 1)
            p_high_des = (np.sum(sim_des >= pre_des) + 1) / (n_sim + 1)
            p_low_dd = (np.sum(sim_dd <= pre_dd) + 1) / (n_sim + 1)
            p_high_dd = (np.sum(sim_dd >= pre_dd) + 1) / (n_sim + 1)

        thin_rows.append(
            dict(
                disease=d,
                comparison=clbl,
                n_prov=len(common),
                volume_ratio_post_vs_pre=round(ratio, 4),
                thinning_mode=mode,
                thinning_prob=round(p_thin, 4),
                pre_des_hepb_adj=round(pre_des, 4),
                post_des_hepb_adj=round(post_des, 4),
                null_des_median=round(float(np.median(sim_des)), 4),
                null_des_ci_lo=round(float(np.percentile(sim_des, 2.5)), 4),
                null_des_ci_hi=round(float(np.percentile(sim_des, 97.5)), 4),
                p_collapse_des=round(float(p_low_des), 4),
                p_surge_des=round(float(p_high_des), 4),
                pre_dd_hepb_adj=round(pre_dd, 4),
                post_dd_hepb_adj=round(post_dd, 4),
                null_dd_median=round(float(np.median(sim_dd)), 4),
                null_dd_ci_lo=round(float(np.percentile(sim_dd, 2.5)), 4),
                null_dd_ci_hi=round(float(np.percentile(sim_dd, 97.5)), 4),
                p_collapse_dd=round(float(p_low_dd), 4),
                p_surge_dd=round(float(p_high_dd), 4),
            )
        )
        # Save 1,000 null draws for violin/ridge plots (Fig 2c)
        for s in range(n_sim):
            thin_dist_rows.append(
                dict(
                    disease=d,
                    comparison=clbl,
                    thinning_mode=mode,
                    sim_des_hepb_adj=round(float(sim_des[s]), 5),
                    sim_dd_hepb_adj=round(float(sim_dd[s]), 5),
                )
            )

    df_thin = pd.DataFrame(thin_rows)
    df_thin.to_csv(OUT_DIR / "spec2_poisson_thinning_null_1000.csv", index=False)
    pd.DataFrame(thin_dist_rows).to_csv(OUT_DIR / "spec2_poisson_thinning_draws.csv", index=False)

    print("=== Module 2 Complete: Era Synchrony (HepB-Adjusted + Kuramoto) ===")
    print(
        df_era[
            [
                "disease",
                "era",
                "n_prov",
                "r_des_hepb_adj",
                "r_dd_hepb_adj",
                "r_dd_adj_ci_lo",
                "r_dd_adj_ci_hi",
                "kuramoto_hilbert",
                "kuramoto_ann_phase",
            ]
        ].to_string(index=False)
    )
    print("\n=== 1,000-Replicate Poisson-Thinning Null Models (HepB-Adjusted) ===")
    print(
        df_thin[
            [
                "disease",
                "comparison",
                "thinning_mode",
                "pre_des_hepb_adj",
                "post_des_hepb_adj",
                "null_des_median",
                "null_des_ci_lo",
                "null_des_ci_hi",
                "p_collapse_des",
                "p_surge_des",
                "pre_dd_hepb_adj",
                "post_dd_hepb_adj",
                "null_dd_median",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run_module2()
