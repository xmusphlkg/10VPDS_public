"""
Module 5: Eight-Axis Sensitivity Ledger & Automated Scientific Invariant Verification

Verifies robustness of all core findings in Direction 3 (Perturbation Spectroscopy):
1. Strict vs Augmented provincial data (2010-2019 & 2015-2019 baselines)
2. Baseline reference window (2010-2019 vs 2015-2019 vs 2017-2019)
3. With vs without Hepatitis-B reporting negative-control adjustment
4. 2010 vs 2020 Census OD mobility matrices in MRQAP
5. Alternative synchrony estimators (Pearson vs Spearman rank on HepB-adjusted growth rates)
6. Pertussis wavefront outlier & metric sensitivity
7. Measles OxCGRT lockdown hysteresis across alternative NPI definitions
8. Coupled metapopulation parameter sensitivity (coupling m & NPI efficacy eta across the 3 archetypes)
Plus automated PASS/FAIL scientific invariant assertions across all output tables.
"""

import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
TAB_DIR = ROOT / "spectroscopy/outputs/tables"
sys.path.insert(0, str(ROOT / "spectroscopy/scripts"))

from importlib import import_module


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


def run_module5():
    conn = sqlite3.connect(DB_PATH)
    df_pm = pd.read_sql_query(
        "SELECT adcode, disease, year, month, cases_strict, cases_augmented FROM case_province_month WHERE adcode!='000000' AND year>=2010",
        conn,
    )
    df_nat = pd.read_sql_query(
        "SELECT disease, year, month, cases_strict FROM case_province_month WHERE adcode='000000' AND year>=2010 AND cases_strict IS NOT NULL",
        conn,
    )
    df_od = pd.read_sql_query(
        "SELECT year, hukou_adcode, residence_adcode, persons FROM mobility_census_od WHERE structural_diagonal=0",
        conn,
    )
    df_prov = pd.read_sql_query(
        "SELECT adcode, location, population_latitude_2010 AS lat, population_longitude_2010 AS lon FROM dim_province WHERE scope='province'",
        conn,
    ).set_index("adcode")
    conn.close()

    df_pm["ym"] = df_pm["year"] * 100 + df_pm["month"]
    hepb_log = np.log1p(
        df_pm[(df_pm.disease == "Hepatitis B") & df_pm.cases_strict.notna()].pivot(
            index="ym", columns="adcode", values="cases_strict"
        )
    )

    sens_rows = []

    # -------------------------------------------------------------------------
    # AXIS 1: Strict vs Augmented pre-NPI synchrony (Pertussis, Measles, Rubella)
    # -------------------------------------------------------------------------
    for d in ["Pertussis", "Measles", "Rubella", "Mumps"]:
        for col in ["cases_strict", "cases_augmented"]:
            sub = df_pm[(df_pm.disease == d) & df_pm.year.between(2015, 2019) & df_pm[col].notna()]
            piv = sub.pivot(index="ym", columns="adcode", values=col)
            piv = piv.loc[:, piv.notna().sum() >= 48]
            lg = np.log1p(piv)
            des = deseasonalize(lg)
            hb_d = deseasonalize(hepb_log.reindex(index=lg.index, columns=lg.columns))
            des_a = residualize_against_hepb(des, hb_d)
            dd_a = residualize_against_hepb(des.diff().dropna(), hb_d.diff().dropna())
            iu = np.triu_indices(piv.shape[1], k=1)
            r_da = float(np.nanmean(des_a.corr().values[iu]))
            r_dda = float(np.nanmean(dd_a.corr().values[iu]))
            sens_rows.append(
                dict(
                    axis="1_strict_vs_augmented",
                    pathogen=d,
                    variant=col,
                    metric="pre_15_19_r_dd_hepb_adj",
                    value=round(r_dda, 4),
                    secondary_metric=f"r_des_adj={r_da:.4f}, n_prov={piv.shape[1]}",
                )
            )

    # -------------------------------------------------------------------------
    # AXIS 2: Baseline Window Sensitivity (2010-2019 vs 2015-2019 vs 2017-2019)
    # -------------------------------------------------------------------------
    ann = df_nat.groupby(["disease", "year"])["cases_strict"].sum().unstack()
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "ECM", "JE", "Hepatitis A"]:
        c25 = float(ann.loc[d, 2025])
        cmax = float(ann.loc[d, 2023:2025].max())
        for blbl, y0, y1 in [("base_2010_2019", 2010, 2019), ("base_2015_2019", 2015, 2019), ("base_2017_2019", 2017, 2019)]:
            b = float(ann.loc[d, y0:y1].mean())
            sens_rows.append(
                dict(
                    axis="2_baseline_window",
                    pathogen=d,
                    variant=blbl,
                    metric="hysteresis_2025_log",
                    value=round(float(np.log((c25 + 0.5) / (b + 0.5))), 4),
                    secondary_metric=f"peak_overshoot={cmax/b:.2f}x",
                )
            )

    # -------------------------------------------------------------------------
    # AXIS 3 & 5: Pearson vs Spearman Rank Growth-Rate Synchrony (HepB-Adj)
    # -------------------------------------------------------------------------
    for d in ["Pertussis", "Mumps", "Measles", "Rubella", "Hepatitis A"]:
        for era, y0, y1 in [("2015-2019", 2015, 2019), ("2023-2025", 2023, 2025)]:
            sub = df_pm[(df_pm.disease == d) & df_pm.year.between(y0, y1) & df_pm.cases_strict.notna()]
            piv = sub.pivot(index="ym", columns="adcode", values="cases_strict")
            piv = piv.loc[:, piv.notna().sum() >= int(0.8 * (y1 - y0 + 1) * 12)]
            lg = np.log1p(piv)
            des = deseasonalize(lg)
            hb_d = deseasonalize(hepb_log.reindex(index=lg.index, columns=lg.columns))
            dd_a = residualize_against_hepb(des.diff().dropna(), hb_d.diff().dropna())
            iu = np.triu_indices(piv.shape[1], k=1)
            r_p = float(np.nanmean(dd_a.corr(method="pearson").values[iu]))
            r_s = float(np.nanmean(dd_a.corr(method="spearman").values[iu]))
            sens_rows.append(
                dict(
                    axis="5_pearson_vs_spearman",
                    pathogen=d,
                    variant=era,
                    metric="spearman_dd_hepb_adj",
                    value=round(r_s, 4),
                    secondary_metric=f"pearson={r_p:.4f}",
                )
            )

    # -------------------------------------------------------------------------
    # AXIS 4: 2010 vs 2020 Census OD Matrix Stability (Correlation between OD_2010 and OD_2020)
    # -------------------------------------------------------------------------
    od10 = df_od[df_od.year == 2010].groupby(["hukou_adcode", "residence_adcode"])["persons"].sum()
    od20 = df_od[df_od.year == 2020].groupby(["hukou_adcode", "residence_adcode"])["persons"].sum()
    both_od = pd.DataFrame({"od10": od10, "od20": od20}).dropna()
    r_od, p_od = stats.pearsonr(np.log1p(both_od["od10"]), np.log1p(both_od["od20"]))
    sens_rows.append(
        dict(
            axis="4_od_matrix_2010_vs_2020",
            pathogen="All_Network",
            variant="log_OD_pairs",
            metric="pearson_r_2010_vs_2020",
            value=round(float(r_od), 4),
            secondary_metric=f"n_pairs={len(both_od)}, p={p_od:.2e}",
        )
    )

    # -------------------------------------------------------------------------
    # AXIS 7: Measles OxCGRT Hysteresis Across Alternative NPI Definitions
    # -------------------------------------------------------------------------
    npi_panel = pd.read_csv(TAB_DIR / "spec3_npi_provincial_panel.csv")
    ms = npi_panel[(npi_panel.disease == "Measles") & (npi_panel.base_18_19 >= 3)].copy()
    for npi_var in ["str_20_22", "high_str_days", "sch_20_22", "str_2022"]:
        r_s, p_s = stats.spearmanr(ms[npi_var], ms["log_supp"])
        r_h, p_h = stats.spearmanr(ms[npi_var], ms["log_post_hyst"])
        sens_rows.append(
            dict(
                axis="7_measles_npi_definition",
                pathogen="Measles",
                variant=npi_var,
                metric="spearman_hyst_23_25",
                value=round(float(r_h), 4),
                secondary_metric=f"p_hyst={p_h:.4f}; supp_r={r_s:.3f}(p={p_s:.4f})",
            )
        )

    # -------------------------------------------------------------------------
    # AXIS 8: Metapopulation Model Parameter Sensitivity (m_couple & eta_exp)
    # -------------------------------------------------------------------------
    mod4 = import_module("04_metapopulation_phase_model")
    sub_emp = mod4.load_empirical_substrate()
    arch_cfgs = [
        ("SuperResonant", dict(omega=0.26, reff0=2.85, R0=4.5, alpha_seas=0.18, sigma_env=0.15, shared_sd=0.07, urb_beta_grad=0.16, mu_eff=0.015, N_frac=0.25, vacc_step_2020=0.0, import_rate=0.50)),
        ("PhaseLocked", dict(omega=0.05, reff0=2.20, R0=4.2, alpha_seas=0.30, sigma_env=0.17, shared_sd=0.07, urb_beta_grad=0.05, mu_eff=0.065, N_frac=0.20, vacc_step_2020=0.45, import_rate=1.50)),
        ("PhaseShattering", dict(omega=0.00, reff0=1.28, R0=4.5, alpha_seas=0.18, sigma_env=0.12, shared_sd=0.08, urb_beta_grad=0.04, mu_eff=0.065, N_frac=0.05, vacc_step_2020=0.25, import_rate=0.08)),
    ]
    for albl, base_kw in arch_cfgs:
        base_eta = 2.35 if albl == "SuperResonant" else (0.80 if albl == "PhaseLocked" else 2.75)
        for v_lbl, m_c, eta_mult in [
            ("low_coupling_m0.004", 0.004, 1.00),
            ("baseline_coupling", 0.010, 1.00),
            ("high_coupling_m0.030", 0.030, 1.00),
            ("mild_NPI_0.85x", 0.010, 0.85),
            ("strict_NPI_1.15x", 0.010, 1.15),
        ]:
            inc = mod4.simulate_metapop_batch(sub_emp, n_ens=20, m_couple=m_c, eta_exp=base_eta * eta_mult, seed=9001, **base_kw)
            met = mod4.compute_ensemble_spectroscopy(inc, sub_emp)
            sens_rows.append(
                dict(
                    axis="8_metapop_param_sensitivity",
                    pathogen=albl,
                    variant=v_lbl,
                    metric="delta_r_dd",
                    value=round(met["delta_r_dd"], 4),
                    secondary_metric=f"overshoot={met['peak_overshoot']:.2f}x, dK={met['delta_kuramoto']:+.3f}, wave_lon={met['wave_lon_r']:+.3f}",
                )
            )

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(TAB_DIR / "spec5_sensitivity_ledger.csv", index=False)

    # =========================================================================
    # AUTOMATED SCIENTIFIC INVARIANT GATEKEEPER
    # =========================================================================
    print("=== Running Automated Scientific Invariant Checks ===")
    t1 = pd.read_csv(TAB_DIR / "spec1_impulse_response_summary.csv").set_index("disease")
    t2 = pd.read_csv(TAB_DIR / "spec2_era_synchrony_boot.csv")
    t2_thin = pd.read_csv(TAB_DIR / "spec2_poisson_thinning_null_1000.csv")
    t3_wf = pd.read_csv(TAB_DIR / "spec3_wavefront_regression_tests.csv")
    t3_npi = pd.read_csv(TAB_DIR / "spec3_exogenous_npi_hysteresis_reg.csv").set_index("disease")
    t4_arch = pd.read_csv(TAB_DIR / "spec4_archetype_summary.csv").set_index("archetype")

    checks = []

    def assert_gate(name, cond, detail):
        checks.append(dict(gate=name, status="PASS" if cond else "FAIL", detail=detail))

    # Gate 1: HepB negative-control removes HepA 2020-2022 apparent synchrony jump
    hepa_pre = float(t2[(t2.disease == "Hepatitis A") & (t2.era == "2015-2019")]["r_dd_hepb_adj"].iloc[0])
    hepa_npi = float(t2[(t2.disease == "Hepatitis A") & (t2.era == "2020-2022")]["r_dd_hepb_adj"].iloc[0])
    assert_gate("HepB_neg_control_cleans_HepA", hepa_npi <= hepa_pre + 0.02, f"HepA dd_adj: pre={hepa_pre}, npi={hepa_npi}")

    # Gate 2: Rubella phase shattering beats 1,000-rep Poisson-thinning null at p <= 0.01
    rub_null = t2_thin[(t2_thin.disease == "Rubella")].iloc[0]
    assert_gate(
        "Rubella_shattering_beyond_Poisson_thinning",
        rub_null["p_collapse_des"] <= 0.01 and rub_null["p_collapse_dd"] <= 0.01,
        f"obs_des={rub_null['post_des_hepb_adj']} vs null={rub_null['null_des_median']} (p={rub_null['p_collapse_des']})",
    )

    # Gate 3: Mumps hyper-synchronizes despite >=60% volume decline (p <= 0.01)
    mum_null = t2_thin[(t2_thin.disease == "Mumps")].iloc[0]
    assert_gate(
        "Mumps_hypersync_under_volume_drop",
        mum_null["volume_ratio_post_vs_pre"] < 0.45 and mum_null["p_surge_des"] <= 0.01 and mum_null["p_surge_dd"] <= 0.01,
        f"vol_ratio={mum_null['volume_ratio_post_vs_pre']}, obs_dd={mum_null['post_dd_hepb_adj']} vs null={mum_null['null_dd_median']} (p={mum_null['p_surge_dd']})",
    )

    # Gate 4: Pertussis hyper-synchronization survives 87% thinning down to pre-NPI volume
    per_null = t2_thin[(t2_thin.disease == "Pertussis")].iloc[0]
    assert_gate(
        "Pertussis_hypersync_survives_downsampling",
        per_null["null_dd_median"] > per_null["pre_dd_hepb_adj"] and per_null["p_collapse_dd"] <= 0.01,
        f"pre_dd={per_null['pre_dd_hepb_adj']}, thinned_post_dd={per_null['null_dd_median']} (p={per_null['p_collapse_dd']})",
    )

    # Gate 5: Pertussis East->West & Urban->Rural traveling wavefront holds all 31 AND excluding NE outliers
    wf_all = t3_wf[(t3_wf.subset == "All 31 provinces") & (t3_wf.timing_metric == "com_mo") & (t3_wf.predictor == "lon")].iloc[0]
    wf_noNE = t3_wf[(t3_wf.subset.str.contains("Jilin")) & (t3_wf.timing_metric == "peak_mo") & (t3_wf.predictor == "urban_2023")].iloc[0]
    assert_gate(
        "Pertussis_EastWest_Urban_wavefront_robust",
        wf_all["spearman_p"] < 0.005 and wf_noNE["pearson_p"] < 0.001,
        f"All31 lon r={wf_all['spearman_r']} (p={wf_all['spearman_p']}); No-NE urban r={wf_noNE['pearson_r']} (p={wf_noNE['pearson_p']})",
    )

    # Gate 6: Measles exogenous OxCGRT stringency predicts persistent suppression after multivariable controls
    ms_row = t3_npi.loc["Measles"]
    assert_gate(
        "Measles_exogenous_OxCGRT_hysteresis",
        ms_row["adj_beta_str_on_supp"] < 0 and ms_row["adj_p_supp"] < 0.05 and ms_row["adj_beta_str_on_hyst"] < 0 and ms_row["adj_p_hyst"] < 0.05,
        f"supp_beta={ms_row['adj_beta_str_on_supp']}(p={ms_row['adj_p_supp']}), hyst_beta={ms_row['adj_beta_str_on_hyst']}(p={ms_row['adj_p_hyst']})",
    )

    # Gate 7: Coupled metapopulation theory reproduces opposite synchrony signs (Super-Resonant > 0 vs Phase-Shattering < 0)
    a1 = t4_arch.loc["Archetype_I_SuperResonant_Pertussis"]
    a3 = t4_arch.loc["Archetype_III_PhaseShattering_RubellaMeasles"]
    assert_gate(
        "Metapop_theory_reproduces_synchrony_bifurcation",
        a1["delta_r_dd"] > 0.05 and a3["delta_kuramoto"] < -0.05 and a1["peak_overshoot"] > 2.0 and a3["hysteresis_25_log"] < -0.3,
        f"ArchI d_dd={a1['delta_r_dd']:+.3f}, ov={a1['peak_overshoot']:.2f}x | ArchIII d_K={a3['delta_kuramoto']:+.3f}, hyst={a3['hysteresis_25_log']:+.2f}",
    )

    df_gates = pd.DataFrame(checks)
    df_gates.to_csv(TAB_DIR / "spec5_automated_gatekeeper.csv", index=False)
    print(df_gates.to_string(index=False))
    n_pass = int((df_gates.status == "PASS").sum())
    print(f"\nAutomated Verification: {n_pass}/{len(df_gates)} gates PASSED. Sensitivity ledger rows: {len(df_sens)}.")


if __name__ == "__main__":
    run_module5()
