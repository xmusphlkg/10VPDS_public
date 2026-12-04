"""
Module 1: 76-Year Multi-Pathogen Dynamical Atlas & Wavelet Bifurcation Map (1950-2025)

Analyzes 912 consecutive months (1950-2025, ~200 million cases) across China's 6 continuous 76-year
vaccine-preventable diseases (Measles, Pertussis, ECM, JE, Diphtheria, Polio) alongside UN WPP 2024
1950-2025 demography (CBR 48.9 -> 6.15 per 1000, TFR 7.51 -> 1.02) and EPI coverage history.

Computes:
1. Full 1950-2025 national annual incidence rates (per 100,000), cumulative cases, era peaks, and
   exact suppression/re-emergence ratios
2. Continuous Morlet wavelet power spectra (1950-2025) & rolling dominant multi-year period (1.5-8 yr)
   capturing Earn-Rohani-Grenfell dynamical bifurcations as effective birth replenishment b(1-p) fell >100-fold
3. 76-year annual seasonal concentration (R1, bias-corrected R_corr) & peak calendar month trajectories
4. Quantitative ledger of China's Four Historic Continental Shocks across the 6 pathogens:
   - Shock 1 (1959-1961): Great Famine demographic collapse & 1963 33.5M baby boom
   - Shock 2 (1966-1968): Mass rail mobility surge (1967 3.00M ECM pandemic)
   - Shock 3 (1978 / 2008 / 2018): EPI rollout, wP->aP switch, and 2018-19 ASF livestock transition
   - Shock 4 (2020-2025): Acute Zero-COVID contact suppression & abrupt release.
"""

import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
OUT_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIX_PATHOGENS = ["Measles", "Pertussis", "ECM", "JE", "Diphtheria", "Polio"]
DAYS_STD = 30.4375
MONTH_DAYS = {1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30, 7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}


def days_in_month(y: int, m: int) -> int:
    if m == 2 and (y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)):
        return 29
    return MONTH_DAYS[m]


def morlet_wavelet_power(x: np.ndarray, dt: float = 1.0 / 12.0, periods_yr: np.ndarray | None = None, w0: float = 6.0) -> np.ndarray:
    """
    Exact continuous Morlet wavelet transform via FFT (Torrence & Compo 1998).
    Returns normalized wavelet power matrix of shape (len(periods_yr), len(x)).
    """
    if periods_yr is None:
        periods_yr = np.geomspace(0.5, 10.0, 65)
    n = len(x)
    x0 = (x - np.mean(x)) / max(np.std(x), 1e-10)
    # Zero-pad to next power of 2 to avoid wrap-around artifacts
    n_pad = int(2 ** np.ceil(np.log2(2 * n)))
    xp = np.zeros(n_pad)
    xp[:n] = x0
    xf = np.fft.fft(xp)
    freqs_rad = 2.0 * np.pi * np.fft.fftfreq(n_pad, d=dt)  # angular freq in rad/yr

    # Morlet Fourier factor: period = (4*pi*s)/(w0 + sqrt(2+w0^2))
    fourier_factor = (4.0 * np.pi) / (w0 + np.sqrt(2.0 + w0 ** 2))
    scales = periods_yr / fourier_factor

    power = np.zeros((len(scales), n), dtype=float)
    for i, s in enumerate(scales):
        # Daughter wavelet in Fourier space (positive frequencies only)
        norm = np.sqrt(2.0 * np.pi * s / dt) * (np.pi ** (-0.25))
        psi_hat = np.where(freqs_rad > 0, norm * np.exp(-0.5 * (s * freqs_rad - w0) ** 2), 0.0)
        wt = np.fft.ifft(xf * psi_hat)[:n]
        power[i, :] = np.abs(wt) ** 2
    return power


def run_module1():
    conn = sqlite3.connect(DB_PATH)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict, cases_augmented
        FROM case_province_month
        WHERE scope='national' AND disease IN ('Measles','Pertussis','ECM','JE','Diphtheria','Polio')
        ORDER BY disease, year, month
        """,
        conn,
    )
    df_wpp = pd.read_sql_query(
        """
        SELECT year, pop_july1_persons, births_persons, cbr_per_1000, tfr, median_age_years
        FROM demography_wpp2024_scenarios
        WHERE variant='Medium' AND year BETWEEN 1950 AND 2025
        ORDER BY year
        """,
        conn,
    ).set_index("year")
    df_vac = pd.read_sql_query(
        """
        SELECT year, antigen_indicator, coverage_fraction
        FROM immunization_wuenic_national
        WHERE antigen_indicator IN ('MCV1','DTPCV3','POL3')
        """,
        conn,
    ).pivot(index="year", columns="antigen_indicator", values="coverage_fraction")
    conn.close()

    # 1. Full 1950-2025 annual trajectory & seasonality table
    ann_rows = []
    theta = 2.0 * np.pi * (np.arange(1, 13) - 0.5) / 12.0
    for d in SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].copy()
        for yr, g in sub.groupby("year"):
            yr = int(yr)
            # Use strict when all 12 months non-null, else note missing
            g = g.sort_values("month")
            valid_strict = g["cases_strict"].notna().sum() == 12
            if valid_strict:
                cnt = g["cases_strict"].values.astype(float)
                src = "strict"
            elif g["cases_augmented"].notna().sum() == 12:
                cnt = g["cases_augmented"].values.astype(float)
                src = "augmented"
            else:
                cnt = g["cases_strict"].fillna(0).values.astype(float)
                src = "partial_zero"
            tot = float(cnt.sum())
            pop = float(df_wpp.loc[yr, "pop_july1_persons"])
            inc_100k = tot * 1e5 / pop
            if tot >= 10:
                days = np.array([days_in_month(yr, m) for m in range(1, 13)], dtype=float)
                adj = cnt * (DAYS_STD / days)
                p = adj / adj.sum()
                z1 = np.sum(p * np.exp(1j * theta))
                r1 = float(np.abs(z1))
                r_corr = float(np.sqrt(max(0.0, (tot * r1 * r1 - 1.0) / (tot - 1.0))))
                ang = float(np.angle(z1)) % (2.0 * np.pi)
                pk_mo = ang / (2.0 * np.pi) * 12.0 + 0.5
            else:
                r1, r_corr, pk_mo = np.nan, np.nan, np.nan
            ann_rows.append(
                dict(
                    disease=d,
                    year=yr,
                    cases=int(round(tot)),
                    source=src,
                    pop_persons=int(pop),
                    inc_per_100k=round(inc_100k, 4),
                    cbr_per_1000=round(float(df_wpp.loc[yr, "cbr_per_1000"]), 3),
                    tfr=round(float(df_wpp.loc[yr, "tfr"]), 3),
                    median_age=round(float(df_wpp.loc[yr, "median_age_years"]), 2),
                    R1=round(r1, 4) if not np.isnan(r1) else np.nan,
                    R_corr=round(r_corr, 4) if not np.isnan(r_corr) else np.nan,
                    peak_month=round(pk_mo, 3) if not np.isnan(pk_mo) else np.nan,
                )
            )
    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(OUT_DIR / "ct1_76yr_annual_atlas.csv", index=False)

    # 2. Continuous Morlet wavelet spectra (1950-2025) for Measles, Pertussis, ECM, Diphtheria, Polio, JE
    periods = np.geomspace(0.5, 9.0, 55)  # 0.5 yr to 9 yr
    wav_summary_rows = []
    wav_grid_rows = []
    for d in SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].sort_values(["year", "month"]).copy()
        # Use strict, fill rare missing zero-era months with 0 for continuous 912-month grid
        grid = pd.DataFrame([(y, m) for y in range(1950, 2026) for m in range(1, 13)], columns=["year", "month"])
        mrg = grid.merge(sub[["year", "month", "cases_strict", "cases_augmented"]], on=["year", "month"], how="left")
        vals = mrg["cases_strict"].fillna(mrg["cases_augmented"]).fillna(0.0).values.astype(float)
        # Detrend slow 15-year secular decline via Gaussian filter (sigma=48 months) on log1p so wavelet captures cycles!
        lg = np.log1p(vals)
        lg_dt = lg - ndimage.gaussian_filter1d(lg, sigma=48.0, mode="nearest")
        pwr = morlet_wavelet_power(lg_dt, dt=1.0 / 12.0, periods_yr=periods, w0=6.0)

        # Annualized wavelet power & dominant multi-year cycle (1.4 - 8.0 yr) vs annual (0.85 - 1.18 yr)
        m_ann = (periods >= 0.85) & (periods <= 1.18)
        m_mul = (periods >= 1.45) & (periods <= 8.0)
        for yr_idx, yr in enumerate(range(1950, 2026)):
            sl = slice(yr_idx * 12, (yr_idx + 1) * 12)
            yr_cases = vals[sl].sum()
            p_yr = pwr[:, sl].mean(axis=1)
            p_ann = float(p_yr[m_ann].mean())
            p_mul = float(p_yr[m_mul].max())
            dom_mul_per = float(periods[m_mul][np.argmax(p_yr[m_mul])]) if yr_cases >= 50 else np.nan
            mul_share = float(p_yr[m_mul].sum() / max(p_yr[m_mul].sum() + p_yr[m_ann].sum(), 1e-9)) if yr_cases >= 50 else np.nan
            wav_summary_rows.append(
                dict(
                    disease=d,
                    year=yr,
                    cases=int(round(yr_cases)),
                    dom_multiyear_period=round(dom_mul_per, 3) if not np.isnan(dom_mul_per) else np.nan,
                    multiyear_power_share=round(mul_share, 4) if not np.isnan(mul_share) else np.nan,
                    annual_wavelet_power=round(p_ann, 4),
                    multiyear_peak_power=round(p_mul, 4),
                )
            )
            # Save full 2D wavelet power grid for Measles, Pertussis, Polio, Diphtheria (for Fig 1b)
            if d in ("Measles", "Pertussis", "Polio", "Diphtheria"):
                for pi, per in enumerate(periods):
                    wav_grid_rows.append(
                        dict(
                            disease=d,
                            year=yr,
                            period_yr=round(float(per), 4),
                            power=round(float(p_yr[pi]), 5),
                        )
                    )
    df_wav_sum = pd.DataFrame(wav_summary_rows)
    df_wav_sum.to_csv(OUT_DIR / "ct1_wavelet_dominant_periods.csv", index=False)
    pd.DataFrame(wav_grid_rows).to_csv(OUT_DIR / "ct1_wavelet_2d_grid.csv", index=False)

    # 3. Era bifurcation summary (Pre-EPI 1950-1977 vs EPI 1978-2007 vs Post-Transition 2008-2025)
    era_rows = []
    for d in SIX_PATHOGENS:
        sub = df_ann[df_ann.disease == d].merge(df_wav_sum[df_wav_sum.disease == d][["year", "dom_multiyear_period", "multiyear_power_share"]], on="year")
        for elbl, y0, y1 in [("Pre-EPI (1950-1977)", 1950, 1977), ("EPI Transition (1978-2007)", 1978, 2007), ("Post-Transition (2008-2025)", 2008, 2025)]:
            g = sub[sub.year.between(y0, y1)]
            era_rows.append(
                dict(
                    disease=d,
                    era=elbl,
                    total_cases=int(g["cases"].sum()),
                    mean_annual_cases=round(float(g["cases"].mean()), 1),
                    mean_inc_100k=round(float(g["inc_per_100k"].mean()), 3),
                    median_R1=round(float(g["R1"].median()), 3) if g["R1"].notna().any() else np.nan,
                    median_multi_period_yr=round(float(g["dom_multiyear_period"].median()), 2) if g["dom_multiyear_period"].notna().any() else np.nan,
                    mean_multi_share=round(float(g["multiyear_power_share"].mean()), 3) if g["multiyear_power_share"].notna().any() else np.nan,
                )
            )
    df_era = pd.DataFrame(era_rows)
    df_era.to_csv(OUT_DIR / "ct1_era_bifurcation_summary.csv", index=False)

    # 4. Four Historic Continental Shocks Ledger (1950-2025)
    piv_c = df_ann.pivot(index="year", columns="disease", values="cases")
    shocks = [
        ("1_Famine_1959_1961", 1955, 1958, 1959, 1961, "Demographic birth collapse & malnutrition"),
        ("2_BabyBoom_1963_1965", 1960, 1961, 1963, 1965, "33.5M/yr births (TFR 7.51) susceptible surge"),
        ("3_RailMobility_1966_1968", 1962, 1965, 1966, 1968, "Mass inter-provincial youth mobility (1967 3M ECM)"),
        ("4_ASF_Livestock_2018_2019", 2015, 2018, 2019, 2019, "African Swine Fever swine restructuring (pre-COVID)"),
        ("5_ZeroCOVID_NPI_2020_2022", 2015, 2019, 2020, 2022, "Continent-wide contact suppression"),
        ("6_PostRelease_2023_2025", 2015, 2019, 2023, 2025, "Abrupt simultaneous Dec 2022 release"),
    ]
    shock_rows = []
    for slbl, b0, b1, e0, e1, desc in shocks:
        for d in SIX_PATHOGENS:
            base = float(piv_c.loc[b0:b1, d].mean())
            ev_mean = float(piv_c.loc[e0:e1, d].mean())
            ev_peak = float(piv_c.loc[e0:e1, d].max())
            ev_min = float(piv_c.loc[e0:e1, d].min())
            shock_rows.append(
                dict(
                    shock=slbl,
                    description=desc,
                    disease=d,
                    baseline_mean=round(base, 1),
                    event_mean=round(ev_mean, 1),
                    event_peak=round(ev_peak, 1),
                    mean_ratio=round(ev_mean / max(base, 0.5), 3) if base > 0 else np.nan,
                    peak_ratio=round(ev_peak / max(base, 0.5), 3) if base > 0 else np.nan,
                    min_ratio=round(ev_min / max(base, 0.5), 3) if base > 0 else np.nan,
                )
            )
    pd.DataFrame(shock_rows).to_csv(OUT_DIR / "ct1_four_historic_shocks.csv", index=False)

    print("=== Module 1 Complete: 76-Year Multi-Pathogen Dynamical Atlas ===")
    print(df_era.to_string(index=False))
    print("\n--- Total 76-Year Cases (1950-2025) across the 6 continuous pathogens ---")
    print(df_ann.groupby("disease")["cases"].sum().sort_values(ascending=False).to_string())


if __name__ == "__main__":
    run_module1()
