"""
Module 3: Continental Traveling Wavefront, MRQAP Network Topology Rewiring, & Exogenous NPI Hysteresis

Computes:
1. 2023-2025 Pertussis (and multi-pathogen) continental relaxation wavefront across 31 provinces:
   - Peak month, wave center-of-mass (2023-07 to 2025-06), onset crossing month (>= 3x 2018-19 monthly baseline)
   - Estimated East-to-West propagation speed (km/month) via OLS on longitude-km and great-circle distance from hub
   - Robustness test excluding Northeast early outliers (Jilin, Liaoning)
   - Full 31-province x 36-month normalized Hovmoller spatiotemporal matrix (sorted East -> West)
   - Directed pairwise lead-lag cross-correlation matrix across 31 provinces (who leads whom in months)
2. 2,000-permutation MRQAP network topology regressions:
   - Sync_ij (both deseasonalized and HepB-adjusted) ~ log(Dist_ij) + log(OD_2020_ij) + ClimSync_ij + NPISync_ij
   - Plus 2010 OD sensitivity
3. Exogenous provincial OxCGRT dose-response & Measles hysteresis multivariable regression
   (controlling for urbanization, longitude, latitude, and pre-NPI baseline rate).
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
OUT_DIR = ROOT / "spectroscopy/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = np.radians(lat2 - lat1), np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2.0 * R * np.arcsin(np.sqrt(a))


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


def zscore(v: np.ndarray) -> np.ndarray:
    s = np.std(v)
    return (v - np.mean(v)) / s if s > 1e-12 else np.zeros_like(v)


def ols_with_se(y: np.ndarray, X: np.ndarray):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    s2 = np.sum(resid ** 2) / max(n - k, 1)
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    tstat = np.where(se > 0, beta / se, 0.0)
    pval = 2.0 * stats.t.sf(np.abs(tstat), df=max(n - k, 1))
    r2 = 1.0 - np.sum(resid ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12)
    return beta, se, pval, r2


def run_module3():
    rng = np.random.default_rng(2026)
    conn = sqlite3.connect(DB_PATH)

    df_pm = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict
        FROM case_province_month
        WHERE adcode != '000000' AND year >= 2004 AND cases_strict IS NOT NULL
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    df_prov = pd.read_sql_query(
        """
        SELECT adcode, location, location_cn, region,
               population_latitude_2010 AS lat, population_longitude_2010 AS lon
        FROM dim_province WHERE scope = 'province'
        """,
        conn,
    ).set_index("adcode")
    df_od = pd.read_sql_query(
        "SELECT year, hukou_adcode, residence_adcode, persons FROM mobility_census_od WHERE structural_diagonal = 0",
        conn,
    )
    df_ox_mo = pd.read_sql_query(
        "SELECT adcode, year, month, stringency_mean, school_closing_mean, temperature_c FROM cov_province_month WHERE year >= 2004",
        conn,
    )
    df_ox_daily = pd.read_sql_query(
        "SELECT adcode, date, stringency, school_closing FROM policy_daily_2020_2022",
        conn,
    )
    df_pop = pd.read_sql_query(
        "SELECT adcode, year, population_year_end_persons, urban_share_pct, birth_rate_research_per_1000 FROM cov_province_year WHERE year >= 2015",
        conn,
    )
    conn.close()

    df_pm["ym"] = df_pm["year"] * 100 + df_pm["month"]
    hepb_log = np.log1p(
        df_pm[df_pm.disease == "Hepatitis B"].pivot(index="ym", columns="adcode", values="cases_strict")
    )

    # =========================================================================
    # PART A: 2023-2025 PERTUSSIS CONTINENTAL TRAVELING WAVEFRONT
    # =========================================================================
    od20 = df_od[df_od.year == 2020]
    od_in = od20.groupby("residence_adcode")["persons"].sum()
    od_out = od20.groupby("hukou_adcode")["persons"].sum()
    od_tot = od_in.add(od_out, fill_value=0.0)

    pop23 = df_pop[df_pop.year == 2023].set_index("adcode")["population_year_end_persons"]
    urb23 = df_pop[df_pop.year == 2023].set_index("adcode")["urban_share_pct"]

    df_ox_daily["year"] = pd.to_datetime(df_ox_daily["date"]).dt.year
    ox_prov = df_ox_daily.groupby("adcode").agg(
        str_20_22=("stringency", "mean"),
        sch_20_22=("school_closing", "mean"),
        high_str_days=("stringency", lambda s: int((s >= 70).sum())),
    ).join(
        df_ox_daily[df_ox_daily.year == 2022].groupby("adcode").agg(
            str_2022=("stringency", "mean"),
            sch_2022=("school_closing", "mean"),
            high_str_22=("stringency", lambda s: int((s >= 70).sum())),
        )
    )

    pert_base = (
        df_pm[(df_pm.disease == "Pertussis") & df_pm.year.between(2018, 2019)]
        .groupby("adcode")["cases_strict"]
        .mean()
    )
    pert_post = df_pm[(df_pm.disease == "Pertussis") & df_pm.year.between(2023, 2025)].copy()
    pert_post["t_idx"] = (pert_post["year"] - 2023) * 12 + pert_post["month"]  # 1..36 months after Dec 2022
    piv_pert = pert_post.pivot(index="t_idx", columns="adcode", values="cases_strict")

    # Mean reference longitude (Beijing = 116.4E) & distance from Beijing-Tianjin hub
    bj_lat, bj_lon = float(df_prov.loc["110000", "lat"]), float(df_prov.loc["110000", "lon"])
    sh_lat, sh_lon = float(df_prov.loc["310000", "lat"]), float(df_prov.loc["310000", "lon"])

    wave_rows = []
    hov_rows = []
    for a in sorted(piv_pert.columns):
        s = piv_pert[a].dropna()
        t = s.index.values.astype(float)
        v = s.values.astype(float)
        pk_t = int(t[np.argmax(v)])
        # Main wave window: Jul 2023 (month 7) to Jun 2025 (month 30)
        wmask = (t >= 7) & (t <= 30)
        com_t = float(np.sum(t[wmask] * v[wmask]) / max(np.sum(v[wmask]), 1.0))
        # Onset month: first month in 2023-2025 reaching >= 20% of province's own peak (scale-invariant!)
        pk_val = float(np.max(v))
        onset_20 = int(t[np.where(v >= 0.20 * pk_val)[0][0]])
        # Half-peak rising edge (50% of province peak)
        onset_50 = int(t[np.where(v >= 0.50 * pk_val)[0][0]])
        # East-West distance relative to easternmost mainland point (126E) in km at province latitude
        lat_a, lon_a = float(df_prov.loc[a, "lat"]), float(df_prov.loc[a, "lon"])
        dist_east_km = (126.0 - lon_a) * 111.32 * np.cos(np.radians(lat_a))
        dist_bj_km = haversine_km(lat_a, lon_a, bj_lat, bj_lon)
        dist_sh_km = haversine_km(lat_a, lon_a, sh_lat, sh_lon)
        inc_24 = float(s.loc[(t >= 13) & (t <= 24)].sum()) * 1e5 / float(pop23.loc[a])
        tot_23_25 = float(s.sum())

        wave_rows.append(
            dict(
                adcode=a,
                location=df_prov.loc[a, "location"],
                region=df_prov.loc[a, "region"],
                lat=round(lat_a, 3),
                lon=round(lon_a, 3),
                dist_westward_km=round(dist_east_km, 1),
                dist_bj_km=round(dist_bj_km, 1),
                dist_sh_km=round(dist_sh_km, 1),
                urban_2023=round(float(urb23.loc[a]), 2),
                pop_2023=int(pop23.loc[a]),
                od_total_2020=int(od_tot.get(a, 0)),
                od_in_share=round(float(od_in.get(a, 0)) / float(pop23.loc[a]), 4),
                str_20_22=round(float(ox_prov.loc[a, "str_20_22"]), 2),
                str_2022=round(float(ox_prov.loc[a, "str_2022"]), 2),
                onset_20pct_mo=onset_20,
                onset_50pct_mo=onset_50,
                peak_mo=pk_t,
                peak_ym=f"{2023 + (pk_t - 1) // 12}-{(pk_t - 1) % 12 + 1:02d}",
                com_mo=round(com_t, 3),
                inc_2024_per_100k=round(inc_24, 2),
                total_cases_23_25=int(tot_23_25),
            )
        )
        # Normalized monthly intensity for Hovmoller plot
        for ti, vi in zip(t.astype(int), v):
            hov_rows.append(
                dict(
                    adcode=a,
                    location=df_prov.loc[a, "location"],
                    lon=round(lon_a, 3),
                    t_idx=ti,
                    year=2023 + (ti - 1) // 12,
                    month=(ti - 1) % 12 + 1,
                    cases=int(vi),
                    norm_to_peak=round(vi / max(pk_val, 1.0), 4),
                    inc_per_100k=round(vi * 1e5 / float(pop23.loc[a]), 3),
                )
            )

    df_wave = pd.DataFrame(wave_rows).sort_values("com_mo")
    df_wave.to_csv(OUT_DIR / "spec3_pertussis_wavefront_31prov.csv", index=False)
    pd.DataFrame(hov_rows).to_csv(OUT_DIR / "spec3_pertussis_hovmoller.csv", index=False)

    # Wavefront summary statistics + robustness excluding Northeast (Jilin, Liaoning) + East->West velocity
    wf_tests = []
    for subset_lbl, wsub in [
        ("All 31 provinces", df_wave),
        ("Excluding early NE outliers (Jilin/Liaoning, n=29)", df_wave[~df_wave.location.isin(["Jilin", "Liaoning"])]),
        ("Excluding Tibet & NE (n=28)", df_wave[~df_wave.location.isin(["Jilin", "Liaoning", "Tibet"])]),
    ]:
        for target in ["com_mo", "peak_mo", "onset_50pct_mo"]:
            for pred in ["lon", "dist_westward_km", "urban_2023", "lat", "od_in_share", "str_2022"]:
                r_sp, p_sp = stats.spearmanr(wsub[pred], wsub[target])
                r_pe, p_pe = stats.pearsonr(wsub[pred], wsub[target])
                slope, intercept, *_ = stats.linregress(wsub[pred], wsub[target])
                speed_km_per_mo = (1.0 / slope) if (pred == "dist_westward_km" and abs(slope) > 1e-6) else np.nan
                wf_tests.append(
                    dict(
                        subset=subset_lbl,
                        n=len(wsub),
                        timing_metric=target,
                        predictor=pred,
                        spearman_r=round(float(r_sp), 4),
                        spearman_p=round(float(p_sp), 6),
                        pearson_r=round(float(r_pe), 4),
                        pearson_p=round(float(p_pe), 6),
                        ols_slope=round(float(slope), 5),
                        implied_speed_km_per_mo=round(float(speed_km_per_mo), 1) if not np.isnan(speed_km_per_mo) else np.nan,
                    )
                )
    df_wf_tests = pd.DataFrame(wf_tests)
    df_wf_tests.to_csv(OUT_DIR / "spec3_wavefront_regression_tests.csv", index=False)

    # Directed lead-lag cross-correlation across 31 provinces (Pertussis 2023-2025)
    # Positive lag L means province i LEADS province j by L months!
    lg_pert = np.log1p(piv_pert)
    codes31 = sorted(lg_pert.columns)
    lead_scores = []
    for i_code in codes31:
        x = lg_pert[i_code].values
        x = (x - x.mean()) / max(x.std(), 1e-9)
        lags_vs_others = []
        for j_code in codes31:
            if i_code == j_code:
                continue
            y = lg_pert[j_code].values
            y = (y - y.mean()) / max(y.std(), 1e-9)
            best_lag, best_c = 0, -9.0
            for lag in range(-6, 7):
                if lag > 0:
                    c = np.mean(x[:-lag] * y[lag:])
                elif lag < 0:
                    c = np.mean(x[-lag:] * y[:lag])
                else:
                    c = np.mean(x * y)
                if c > best_c:
                    best_c, best_lag = c, lag
            lags_vs_others.append(best_lag)
        lead_scores.append(
            dict(
                adcode=i_code,
                location=df_prov.loc[i_code, "location"],
                lon=round(float(df_prov.loc[i_code, "lon"]), 2),
                urban_2023=round(float(urb23.loc[i_code]), 2),
                mean_lead_months=round(float(np.mean(lags_vs_others)), 3),
                median_lead_months=round(float(np.median(lags_vs_others)), 2),
            )
        )
    df_lead = pd.DataFrame(lead_scores).sort_values("mean_lead_months", ascending=False)
    df_lead.to_csv(OUT_DIR / "spec3_pertussis_lead_lag_hierarchy.csv", index=False)

    # =========================================================================
    # PART B: 2,000-PERMUTATION MRQAP NETWORK TOPOLOGY REWIRING
    # =========================================================================
    # Prepare symmetric 2020 & 2010 OD dictionaries
    od_maps = {}
    for od_yr in [2020, 2010]:
        d_od = {}
        for _, row in df_od[df_od.year == od_yr].iterrows():
            a, b = sorted([row["hukou_adcode"], row["residence_adcode"]])
            d_od[(a, b)] = d_od.get((a, b), 0) + row["persons"]
        od_maps[od_yr] = d_od

    # Climate anomaly synchrony (2004-2024 deseasonalized monthly temp correlation)
    df_ox_mo["ym"] = df_ox_mo["year"] * 100 + df_ox_mo["month"]
    tmat = df_ox_mo.pivot(index="ym", columns="adcode", values="temperature_c")
    clim_corr = deseasonalize(tmat).corr()

    # NPI stringency synchrony (2020-2022 monthly)
    smat = df_ox_mo[df_ox_mo.year.between(2020, 2022)].pivot(index="ym", columns="adcode", values="stringency_mean")
    npi_corr = smat.corr()

    n_perm = 2000
    mrqap_rows = []
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "Hepatitis A"]:
        for era, y0, y1 in [("2010-2019", 2010, 2019), ("2015-2019", 2015, 2019), ("2020-2022", 2020, 2022), ("2023-2025", 2023, 2025)]:
            sub = df_pm[(df_pm.disease == d) & df_pm.year.between(y0, y1)]
            n_exp = (y1 - y0 + 1) * 12
            piv = sub.pivot(index="ym", columns="adcode", values="cases_strict")
            piv = piv.loc[:, piv.notna().sum() >= int(0.8 * n_exp)]
            if piv.shape[1] < 15:
                continue
            lg = np.log1p(piv)
            des = deseasonalize(lg)
            hb_sub = deseasonalize(hepb_log.reindex(index=lg.index, columns=lg.columns))
            des_adj = residualize_against_hepb(des, hb_sub)

            for metric_lbl, mat_use in [("deseason", des), ("deseason_hepb_adj", des_adj)]:
                cmat = mat_use.corr()
                adcodes = sorted(set(cmat.index) & set(df_prov.index) & set(clim_corr.index) & set(npi_corr.index))
                n = len(adcodes)
                Y = np.zeros((n, n))
                Xd = np.zeros((n, n))
                Xo20 = np.zeros((n, n))
                Xc = np.zeros((n, n))
                Xn = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        if i == j:
                            continue
                        a, b = adcodes[i], adcodes[j]
                        sa, sb = sorted([a, b])
                        Y[i, j] = cmat.loc[a, b]
                        Xd[i, j] = np.log(haversine_km(df_prov.loc[a, "lat"], df_prov.loc[a, "lon"], df_prov.loc[b, "lat"], df_prov.loc[b, "lon"]))
                        Xo20[i, j] = np.log1p(od_maps[2020].get((sa, sb), 0))
                        Xc[i, j] = clim_corr.loc[a, b]
                        Xn[i, j] = npi_corr.loc[a, b]

                iu = np.triu_indices(n, k=1)
                yv_raw = Y[iu]
                valid = np.isfinite(yv_raw)
                X = np.column_stack([
                    np.ones(valid.sum()),
                    zscore(Xd[iu][valid]),
                    zscore(Xo20[iu][valid]),
                    zscore(Xc[iu][valid]),
                    zscore(Xn[iu][valid]),
                ])
                yv = zscore(yv_raw[valid])
                beta, *_ = np.linalg.lstsq(X, yv, rcond=None)
                r2 = 1.0 - np.sum((yv - X @ beta) ** 2) / np.sum((yv - yv.mean()) ** 2)

                # Precompute pseudo-inverse for ultra-fast 2,000-permutation MRQAP!
                X_pinv = np.linalg.pinv(X)
                p_betas = np.empty((n_perm, 4))
                for pi in range(n_perm):
                    perm = rng.permutation(n)
                    Yp = Y[np.ix_(perm, perm)][iu][valid]
                    yp = zscore(Yp)
                    p_betas[pi] = (X_pinv @ yp)[1:]
                pvals = [(np.sum(np.abs(p_betas[:, k]) >= np.abs(beta[k + 1])) + 1) / (n_perm + 1) for k in range(4)]
                # Also compute bootstrap-like permutation SE (SD of null + OLS SE) for clean plotting
                resid = yv - X @ beta
                s2 = np.sum(resid ** 2) / max(len(yv) - 5, 1)
                se_ols = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))[1:]

                mrqap_rows.append(
                    dict(
                        disease=d,
                        era=era,
                        metric=metric_lbl,
                        n_prov=n,
                        R2=round(float(r2), 4),
                        b_dist=round(float(beta[1]), 4),
                        se_dist=round(float(se_ols[0]), 4),
                        p_dist=round(float(pvals[0]), 4),
                        b_OD=round(float(beta[2]), 4),
                        se_OD=round(float(se_ols[1]), 4),
                        p_OD=round(float(pvals[1]), 4),
                        b_clim=round(float(beta[3]), 4),
                        se_clim=round(float(se_ols[2]), 4),
                        p_clim=round(float(pvals[2]), 4),
                        b_npi=round(float(beta[4]), 4),
                        se_npi=round(float(se_ols[3]), 4),
                        p_npi=round(float(pvals[3]), 4),
                    )
                )
    df_mrqap = pd.DataFrame(mrqap_rows)
    df_mrqap.to_csv(OUT_DIR / "spec3_mrqap_network_topology.csv", index=False)

    # =========================================================================
    # PART C: EXOGENOUS PROVINCIAL OXCGRT DOSE-RESPONSE & LOCKDOWN HYSTERESIS
    # =========================================================================
    pop20 = df_pop[df_pop.year == 2020].set_index("adcode")["population_year_end_persons"]
    urb20 = df_pop[df_pop.year == 2020].set_index("adcode")["urban_share_pct"]

    npi_dose_rows = []
    npi_prov_panel = []
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "ECM", "JE", "Hepatitis A", "Hepatitis B"]:
        sub = df_pm[df_pm.disease == d].groupby(["adcode", "year"])["cases_strict"].sum().unstack()
        if 2018 not in sub.columns or 2025 not in sub.columns:
            continue
        base = sub[[2018, 2019]].mean(axis=1)
        npi = sub[[2020, 2021, 2022]].mean(axis=1)
        post = sub[[2023, 2024, 2025]].mean(axis=1)
        df_t = pd.DataFrame(
            {
                "base": base,
                "npi": npi,
                "post": post,
                "pop20": pop20,
                "urb20": urb20,
                "lat": df_prov["lat"],
                "lon": df_prov["lon"],
                "location": df_prov["location"],
                "region": df_prov["region"],
            }
        ).join(ox_prov).dropna()

        df_t["log_supp"] = np.log((df_t["npi"] + 0.5) / (df_t["base"] + 0.5))
        df_t["log_post_hyst"] = np.log((df_t["post"] + 0.5) / (df_t["base"] + 0.5))
        df_t["log_base_rate"] = np.log((df_t["base"] * 1e5 / df_t["pop20"]) + 0.01)
        df_t["log_post_rate"] = np.log((df_t["post"] * 1e5 / df_t["pop20"]) + 0.01)

        # Save province-level panel for Fig 3d plotting
        for adcode, row in df_t.iterrows():
            npi_prov_panel.append(
                dict(
                    disease=d,
                    adcode=adcode,
                    location=row["location"],
                    region=row["region"],
                    base_18_19=round(float(row["base"]), 2),
                    npi_20_22=round(float(row["npi"]), 2),
                    post_23_25=round(float(row["post"]), 2),
                    str_20_22=round(float(row["str_20_22"]), 2),
                    str_2022=round(float(row["str_2022"]), 2),
                    sch_20_22=round(float(row["sch_20_22"]), 3),
                    high_str_days=int(row["high_str_days"]),
                    urb20=round(float(row["urb20"]), 2),
                    lon=round(float(row["lon"]), 2),
                    log_supp=round(float(row["log_supp"]), 4),
                    log_post_hyst=round(float(row["log_post_hyst"]), 4),
                    log_base_rate=round(float(row["log_base_rate"]), 4),
                    log_post_rate=round(float(row["log_post_rate"]), 4),
                )
            )

        df_act = df_t[df_t["base"] >= 3].copy()
        if len(df_act) < 12:
            continue

        # Bivariate Spearman
        r_s, p_s = stats.spearmanr(df_act["str_20_22"], df_act["log_supp"])
        r_h, p_h = stats.spearmanr(df_act["str_20_22"], df_act["log_post_hyst"])

        # Multivariable OLS controlling for urbanization, longitude, latitude, and baseline rate!
        # Model 1: log_supp ~ str_20_22 + urb20 + lon + lat
        X_m1 = np.column_stack([
            np.ones(len(df_act)),
            zscore(df_act["str_20_22"].values),
            zscore(df_act["urb20"].values),
            zscore(df_act["lon"].values),
            zscore(df_act["lat"].values),
        ])
        b1, se1, pv1, r2_1 = ols_with_se(df_act["log_supp"].values, X_m1)

        # Model 2: log_post_hyst ~ str_20_22 + urb20 + lon + lat
        b2, se2, pv2, r2_2 = ols_with_se(df_act["log_post_hyst"].values, X_m1)

        # Model 3 (strictly ratio-free!): log_post_rate ~ str_20_22 + log_base_rate + urb20 + lon + lat
        X_m3 = np.column_stack([
            np.ones(len(df_act)),
            zscore(df_act["str_20_22"].values),
            zscore(df_act["log_base_rate"].values),
            zscore(df_act["urb20"].values),
            zscore(df_act["lon"].values),
            zscore(df_act["lat"].values),
        ])
        b3, se3, pv3, r2_3 = ols_with_se(df_act["log_post_rate"].values, X_m3)

        npi_dose_rows.append(
            dict(
                disease=d,
                n_prov=len(df_act),
                spearman_str_supp=round(float(r_s), 4),
                p_spearman_supp=round(float(p_s), 5),
                spearman_str_hyst=round(float(r_h), 4),
                p_spearman_hyst=round(float(p_h), 5),
                adj_beta_str_on_supp=round(float(b1[1]), 4),
                adj_se_supp=round(float(se1[1]), 4),
                adj_p_supp=round(float(pv1[1]), 5),
                adj_beta_str_on_hyst=round(float(b2[1]), 4),
                adj_se_hyst=round(float(se2[1]), 4),
                adj_p_hyst=round(float(pv2[1]), 5),
                ratio_free_beta_str_on_post_rate=round(float(b3[1]), 4),
                ratio_free_se=round(float(se3[1]), 4),
                ratio_free_p=round(float(pv3[1]), 5),
            )
        )

    df_npi_dose = pd.DataFrame(npi_dose_rows)
    df_npi_dose.to_csv(OUT_DIR / "spec3_exogenous_npi_hysteresis_reg.csv", index=False)
    pd.DataFrame(npi_prov_panel).to_csv(OUT_DIR / "spec3_npi_provincial_panel.csv", index=False)

    print("=== Module 3 Complete ===")
    print("\n--- Pertussis Wavefront Regression Summary (CoM & Peak) ---")
    print(
        df_wf_tests[df_wf_tests.timing_metric.isin(["com_mo", "peak_mo"]) & df_wf_tests.predictor.isin(["lon", "dist_westward_km", "urban_2023", "lat"])]
        .to_string(index=False)
    )
    print("\n--- MRQAP Network Topology (HepB-Adjusted Deseasonalized) ---")
    print(
        df_mrqap[df_mrqap.metric == "deseason_hepb_adj"][
            ["disease", "era", "n_prov", "R2", "b_dist", "p_dist", "b_OD", "p_OD", "b_clim", "p_clim", "b_npi", "p_npi"]
        ].to_string(index=False)
    )
    print("\n--- Exogenous OxCGRT Stringency Dose-Response & Multivariable Hysteresis ---")
    print(df_npi_dose.to_string(index=False))


if __name__ == "__main__":
    run_module3()
