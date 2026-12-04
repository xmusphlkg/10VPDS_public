"""
Module 1: Continent-Scale Perturbation-Relaxation Spectrum (2004-2025)

Computes:
1. National & provincial monthly normalized relaxation trajectories (raw & HepB-reporting-adjusted)
2. 10-pathogen perturbation-relaxation summary table (Suppression depth, trough, 2023-2025 peak overshoot,
   3-year hysteresis, cumulative 2020-2025 net deficit/surplus, empirical relaxation half-life/trend)
3. Structural age-spectrum rewiring (mean age, Shannon entropy, Jensen-Shannon divergence pre->npi->post)
4. Cross-pathogen dynamic coupling matrix (how 2020-2022 NPIs transiently synchronized distinct pathogens
   and how they decoupled in 2023-2025, both raw and HepB-adjusted)
5. Daily/monthly 31-province OxCGRT impulse profile summary for Figure 1a.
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

ACTIVE_DISEASES = [
    "Pertussis",
    "Mumps",
    "Measles",
    "Rubella",
    "ECM",
    "JE",
    "Hepatitis A",
    "Hepatitis B",
]
ALL_DISEASES = ACTIVE_DISEASES + ["Diphtheria", "Polio"]


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    kl_p = np.sum(np.where(p > 0, p * np.log2((p + 1e-15) / (m + 1e-15)), 0.0))
    kl_q = np.sum(np.where(q > 0, q * np.log2((q + 1e-15) / (m + 1e-15)), 0.0))
    return float(0.5 * (kl_p + kl_q))


def shannon_bits(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    p = p / max(p.sum(), 1e-12)
    nz = p[p > 0]
    return float(-np.sum(nz * np.log2(nz)))


def run_module1():
    conn = sqlite3.connect(DB_PATH)

    # 1. Load national monthly cases (2004-2025)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE adcode = '000000' AND year >= 2004 AND cases_strict IS NOT NULL
        ORDER BY disease, year, month
        """,
        conn,
    )
    df_nat["ym"] = df_nat["year"] * 100 + df_nat["month"]
    df_nat["date"] = pd.to_datetime(
        df_nat["year"].astype(str) + "-" + df_nat["month"].astype(str).str.zfill(2) + "-15"
    )

    # Compute Hepatitis B monthly healthcare-utilization index relative to 2015-2019 same-calendar-month mean
    hb = df_nat[df_nat.disease == "Hepatitis B"].copy()
    hb_m_base = hb[hb.year.between(2015, 2019)].groupby("month")["cases_strict"].mean()
    hb["hepb_month_idx"] = hb["cases_strict"] / hb["month"].map(hb_m_base)
    hb_map = hb.set_index("ym")["hepb_month_idx"]

    # Build monthly relaxation trajectories (2015-2025) normalized to 2015-2019 annual monthly average
    traj_rows = []
    for d in ACTIVE_DISEASES:
        sub = df_nat[(df_nat.disease == d) & (df_nat.year >= 2015)].copy().sort_values("ym")
        base_mo_overall = sub[sub.year.between(2015, 2019)]["cases_strict"].mean()
        base_by_mo = sub[sub.year.between(2015, 2019)].groupby("month")["cases_strict"].mean()
        sub["rel_to_base_mean"] = sub["cases_strict"] / max(base_mo_overall, 1e-9)
        sub["rel_to_same_month"] = sub["cases_strict"] / sub["month"].map(base_by_mo).clip(lower=0.5)
        sub["hepb_idx"] = sub["ym"].map(hb_map)
        sub["rel_hepb_adj"] = sub["rel_to_base_mean"] / sub["hepb_idx"].clip(lower=0.2)
        sub["rel_same_mo_hepb_adj"] = sub["rel_to_same_month"] / sub["hepb_idx"].clip(lower=0.2)
        # 12-month centered/trailing rolling ratio to see smooth relaxation envelope
        sub["roll12_rel"] = sub["cases_strict"].rolling(12, min_periods=6).mean() / max(base_mo_overall, 1e-9)
        sub["roll12_hepb_adj"] = sub["rel_hepb_adj"].rolling(12, min_periods=6).mean()
        traj_rows.append(
            sub[
                [
                    "disease",
                    "year",
                    "month",
                    "ym",
                    "date",
                    "cases_strict",
                    "rel_to_base_mean",
                    "rel_to_same_month",
                    "hepb_idx",
                    "rel_hepb_adj",
                    "rel_same_mo_hepb_adj",
                    "roll12_rel",
                    "roll12_hepb_adj",
                ]
            ]
        )
    df_traj = pd.concat(traj_rows, ignore_index=True)
    df_traj.to_csv(OUT_DIR / "spec1_monthly_trajectories.csv", index=False)

    # 2. Summary impulse-response spectrum across ALL 10 pathogens
    ann = df_nat.groupby(["disease", "year"])["cases_strict"].sum().unstack()
    hb_ann_base = ann.loc["Hepatitis B", 2015:2019].mean()
    hb_ann_idx = ann.loc["Hepatitis B"] / hb_ann_base

    # Ecological metadata for phase-space interpretation
    meta_map = {
        "Pertussis": ("Respiratory (bacterial)", "Waning (~3.3 yr aP)", "Super-resonant overshoot"),
        "Mumps": ("Respiratory (viral)", "Partial waning + 2020 2-dose MMR", "Phase-locked reset"),
        "Measles": ("Respiratory (viral)", "Lifelong (near-elimination)", "Phase shattering / hysteresis"),
        "Rubella": ("Respiratory (viral)", "Lifelong + 2020 2-dose MMR", "Phase shattering / hysteresis"),
        "ECM": ("Respiratory (bacterial)", "Waning / carriage", "Stochastic rebound / low-N"),
        "JE": ("Vector-borne (arbovirus)", "Lifelong + 2018-19 ASF shock", "Exogenous / climate-locked"),
        "Hepatitis A": ("Fecal-oral (viral)", "Lifelong (WASH floor)", "Fast damped return"),
        "Hepatitis B": ("Chronic reservoir (viral)", "Chronic cohort", "Reporting negative control"),
        "Diphtheria": ("Respiratory (bacterial)", "Eliminated (absorbing 0)", "Absorbing zero"),
        "Polio": ("Fecal-oral (viral)", "Eliminated (absorbing 0)", "Absorbing zero"),
    }

    spec_rows = []
    for d in ALL_DISEASES:
        guild, imm_type, regime = meta_map[d]
        if d not in ann.index or ann.loc[d, 2015:2019].mean() == 0:
            spec_rows.append(
                dict(
                    disease=d,
                    guild=guild,
                    immunity_profile=imm_type,
                    dynamical_regime=regime,
                    base_15_19_ann=0.0,
                    npi_20_22_ann=0.0,
                    post_23_25_ann=0.0,
                    supp_ratio_npi=np.nan,
                    trough_ratio_npi=np.nan,
                    supp_depth_log=np.nan,
                    peak_overshoot_ratio=np.nan,
                    post_mean_ratio=np.nan,
                    ratio_2023=np.nan,
                    ratio_2024=np.nan,
                    ratio_2025=np.nan,
                    hysteresis_25_log=np.nan,
                    hysteresis_25_hepb_adj_log=np.nan,
                    cum_6yr_expected=0.0,
                    cum_6yr_observed=0.0,
                    cum_6yr_net_ratio=np.nan,
                    peak_post_month="",
                    months_to_peak_after_dec22=np.nan,
                )
            )
            continue

        base = float(ann.loc[d, 2015:2019].mean())
        npi = float(ann.loc[d, 2020:2022].mean())
        npi_min = float(ann.loc[d, 2020:2022].min())
        post = float(ann.loc[d, 2023:2025].mean())
        post_max = float(ann.loc[d, 2023:2025].max())
        c23, c24, c25 = float(ann.loc[d, 2023]), float(ann.loc[d, 2024]), float(ann.loc[d, 2025])
        cum_exp = 6.0 * base
        cum_obs = float(ann.loc[d, 2020:2025].sum())

        # Monthly peak post-Dec 2022
        sub_post = df_nat[(df_nat.disease == d) & (df_nat.year >= 2023)].sort_values("ym")
        pk_row = sub_post.loc[sub_post["cases_strict"].idxmax()]
        months_to_pk = (int(pk_row["year"]) - 2023) * 12 + int(pk_row["month"])

        # HepB-adjusted 2025 hysteresis
        c25_adj = c25 / float(hb_ann_idx.loc[2025])
        spec_rows.append(
            dict(
                disease=d,
                guild=guild,
                immunity_profile=imm_type,
                dynamical_regime=regime,
                base_15_19_ann=round(base, 1),
                npi_20_22_ann=round(npi, 1),
                post_23_25_ann=round(post, 1),
                supp_ratio_npi=round(npi / base, 4),
                trough_ratio_npi=round(npi_min / base, 4),
                supp_depth_log=round(-np.log((npi + 0.5) / (base + 0.5)), 4),
                peak_overshoot_ratio=round(post_max / base, 4),
                post_mean_ratio=round(post / base, 4),
                ratio_2023=round(c23 / base, 4),
                ratio_2024=round(c24 / base, 4),
                ratio_2025=round(c25 / base, 4),
                hysteresis_25_log=round(np.log((c25 + 0.5) / (base + 0.5)), 4),
                hysteresis_25_hepb_adj_log=round(np.log((c25_adj + 0.5) / (base + 0.5)), 4),
                cum_6yr_expected=round(cum_exp, 1),
                cum_6yr_observed=round(cum_obs, 1),
                cum_6yr_net_ratio=round(cum_obs / cum_exp, 4),
                peak_post_month=f"{int(pk_row['year'])}-{int(pk_row['month']):02d}",
                months_to_peak_after_dec22=months_to_pk,
            )
        )
    df_spec = pd.DataFrame(spec_rows)
    df_spec.to_csv(OUT_DIR / "spec1_impulse_response_summary.csv", index=False)

    # 3. Age-spectrum structural rewiring (2004-2025 annual & era comparisons with bootstrap CIs)
    df_age = pd.read_sql_query(
        """
        SELECT disease, year, age_group, age_group_order, age_lower, age_upper, cases, deaths
        FROM v_case_national_age_strata
        WHERE age_lower IS NOT NULL
        ORDER BY disease, year, age_group_order
        """,
        conn,
    )
    df_age["age_mid"] = np.where(
        df_age["age_upper"].notna(),
        0.5 * (df_age["age_lower"] + df_age["age_upper"]),
        df_age["age_lower"] + 2.5,
    )

    rng = np.random.default_rng(2026)
    age_rows = []
    age_annual_rows = []
    for d in ACTIVE_DISEASES:
        sub = df_age[df_age.disease == d]
        # Reference 2015-2019 pooled distribution
        ref = sub[sub.year.between(2015, 2019)].groupby("age_group_order")[["cases", "age_mid"]].agg(
            {"cases": "sum", "age_mid": "first"}
        )
        p_ref = ref["cases"].values / max(ref["cases"].sum(), 1.0)
        mids = ref["age_mid"].values

        for yr, g in sub.groupby("year"):
            g2 = g.set_index("age_group_order").reindex(ref.index, fill_value=0)
            tot = g2["cases"].sum()
            if tot <= 0:
                continue
            py = g2["cases"].values / tot
            age_annual_rows.append(
                dict(
                    disease=d,
                    year=int(yr),
                    total_cases=int(tot),
                    mean_age=round(float(np.sum(py * mids)), 3),
                    shannon_H=round(shannon_bits(py), 4),
                    jsd_vs_15_19=round(jsd_bits(p_ref, py), 5),
                )
            )

        # Era contrasts: Pre (2015-19), NPI (2020-22), Post (2023-25) with 1,000 multinomial bootstrap CIs
        counts = {}
        for lbl, y0, y1 in [("pre", 2015, 2019), ("npi", 2020, 2022), ("post", 2023, 2025)]:
            g = sub[sub.year.between(y0, y1)].groupby("age_group_order")["cases"].sum().reindex(ref.index, fill_value=0)
            counts[lbl] = g.values.astype(int)

        p_pre = counts["pre"] / max(counts["pre"].sum(), 1)
        p_npi = counts["npi"] / max(counts["npi"].sum(), 1)
        p_post = counts["post"] / max(counts["post"].sum(), 1)

        # Multinomial bootstrap for JSD_pre_post and delta_H
        jsd_boot = np.empty(1000)
        dh_boot = np.empty(1000)
        n_pre, n_post = int(counts["pre"].sum()), int(counts["post"].sum())
        for b in range(1000):
            bp = rng.multinomial(n_pre, p_pre) / n_pre
            bq = rng.multinomial(n_post, p_post) / n_post
            jsd_boot[b] = jsd_bits(bp, bq)
            dh_boot[b] = shannon_bits(bq) - shannon_bits(bp)

        age_rows.append(
            dict(
                disease=d,
                n_pre=n_pre,
                n_npi=int(counts["npi"].sum()),
                n_post=n_post,
                mean_age_pre=round(float(np.sum(p_pre * mids)), 2),
                mean_age_npi=round(float(np.sum(p_npi * mids)), 2),
                mean_age_post=round(float(np.sum(p_post * mids)), 2),
                delta_age_post_vs_pre=round(float(np.sum((p_post - p_pre) * mids)), 2),
                H_pre=round(shannon_bits(p_pre), 3),
                H_npi=round(shannon_bits(p_npi), 3),
                H_post=round(shannon_bits(p_post), 3),
                delta_H=round(shannon_bits(p_post) - shannon_bits(p_pre), 3),
                delta_H_ci_lo=round(float(np.percentile(dh_boot, 2.5)), 3),
                delta_H_ci_hi=round(float(np.percentile(dh_boot, 97.5)), 3),
                jsd_pre_npi=round(jsd_bits(p_pre, p_npi), 4),
                jsd_pre_post=round(jsd_bits(p_pre, p_post), 4),
                jsd_pre_post_ci_lo=round(float(np.percentile(jsd_boot, 2.5)), 4),
                jsd_pre_post_ci_hi=round(float(np.percentile(jsd_boot, 97.5)), 4),
            )
        )
    df_age_rewire = pd.DataFrame(age_rows)
    df_age_rewire.to_csv(OUT_DIR / "spec1_age_spectrum_rewiring.csv", index=False)
    pd.DataFrame(age_annual_rows).to_csv(OUT_DIR / "spec1_age_spectrum_annual.csv", index=False)

    # 4. Cross-pathogen dynamic coupling matrix (monthly growth-rate correlations across 8 active pathogens)
    nat_piv = np.log1p(df_nat[df_nat.disease.isin(ACTIVE_DISEASES)].pivot(index="ym", columns="disease", values="cases_strict"))
    # Deseasonalize each pathogen using 2010-2019 calendar-month means
    mos = np.array([ym % 100 for ym in nat_piv.index])
    pre_mask = np.array([2010 <= ym // 100 <= 2019 for ym in nat_piv.index])
    nat_des = nat_piv.copy()
    for mo in range(1, 13):
        m_pre = pre_mask & (mos == mo)
        m_all = mos == mo
        nat_des.loc[m_all] = nat_piv.loc[m_all] - nat_piv.loc[m_pre].mean(axis=0)
    nat_dd = nat_des.diff().dropna()

    # Also compute HepB-residualized national monthly deseasonalized diff
    nat_dd_adj = nat_dd.copy()
    for col in ACTIVE_DISEASES:
        if col == "Hepatitis B":
            continue
        b = np.polyfit(nat_dd["Hepatitis B"].values, nat_dd[col].values, 1)
        nat_dd_adj[col] = nat_dd[col].values - np.polyval(b, nat_dd["Hepatitis B"].values)

    cp_rows = []
    for era, y0, y1 in [("2010-2019", 2010, 2019), ("2020-2022", 2020, 2022), ("2023-2025", 2023, 2025)]:
        idx = [ym for ym in nat_dd.index if y0 <= ym // 100 <= y1]
        c_raw = nat_dd.loc[idx].corr()
        c_adj = nat_dd_adj.loc[idx].corr()
        for i, d1 in enumerate(ACTIVE_DISEASES):
            for j, d2 in enumerate(ACTIVE_DISEASES):
                if j <= i:
                    continue
                cp_rows.append(
                    dict(
                        era=era,
                        disease_1=d1,
                        disease_2=d2,
                        r_dd_raw=round(float(c_raw.loc[d1, d2]), 4),
                        r_dd_hepb_adj=round(float(c_adj.loc[d1, d2]), 4),
                    )
                )
    df_cp = pd.DataFrame(cp_rows)
    df_cp.to_csv(OUT_DIR / "spec1_cross_pathogen_coupling.csv", index=False)

    # 5. Export provincial monthly OxCGRT impulse heatmap data (2020-2022) + zero post-2022 for Fig 1a
    df_ox = pd.read_sql_query(
        """
        SELECT c.adcode, p.location, p.region, p.population_latitude_2010 AS lat,
               p.population_longitude_2010 AS lon, c.year, c.month,
               c.stringency_mean, c.school_closing_mean
        FROM cov_province_month c
        JOIN dim_province p ON c.adcode = p.adcode
        WHERE c.year BETWEEN 2020 AND 2022
        ORDER BY p.population_longitude_2010 DESC, c.year, c.month
        """,
        conn,
    )
    df_ox.to_csv(OUT_DIR / "spec1_oxcgrt_monthly_impulse.csv", index=False)

    conn.close()
    print("=== Module 1 Complete: Perturbation-Relaxation Spectrum ===")
    print(df_spec[["disease", "dynamical_regime", "base_15_19_ann", "supp_ratio_npi", "peak_overshoot_ratio", "ratio_2025", "supp_depth_log", "hysteresis_25_log"]].to_string(index=False))
    print("\n=== Age-Spectrum Rewiring ===")
    print(df_age_rewire[["disease", "mean_age_pre", "mean_age_post", "delta_H", "jsd_pre_post", "jsd_pre_post_ci_lo", "jsd_pre_post_ci_hi"]].to_string(index=False))

    # Print mean pairwise cross-pathogen coupling (excluding HepB) by era
    sub_cp = df_cp[(df_cp.disease_1 != "Hepatitis B") & (df_cp.disease_2 != "Hepatitis B")]
    print("\n=== Mean Cross-Pathogen Growth-Rate Coupling (7 non-HepB active pathogens) ===")
    print(sub_cp.groupby("era")[["r_dd_raw", "r_dd_hepb_adj"]].mean().round(4))


if __name__ == "__main__":
    run_module1()
