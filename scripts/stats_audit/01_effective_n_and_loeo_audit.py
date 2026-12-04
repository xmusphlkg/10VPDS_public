"""
Statistical Robustness Audit — Part (a):
Effective Independent Events, Effective Sample Size (N_eff), Autocorrelation & Window Overlap,
Episode-Level / Episode-Clustered AUC, and Leave-One-Episode-Out (LOEO) AUC & CIs.

Outputs written strictly to:
  /home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/stats_audit/
    - audit_a1_episode_overlap_neff.csv
    - audit_a2_episode_collapsed_and_clustered_auc.csv
    - audit_a3_leave_one_episode_out_auc.csv
"""

from __future__ import annotations

import itertools
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
TAB_DIR = ROOT / "critical_transitions/outputs/tables"
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/stats_audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Reuse exact core functions from Module 8 to ensure 100% parity
sys.path.insert(0, str(ROOT / "critical_transitions/scripts"))
import importlib.util

spec = importlib.util.spec_from_file_location(
    "mod8", str(ROOT / "critical_transitions/scripts/08_temporal_rigor_verification.py")
)
mod8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod8)


def episode_label(disease: str, outcome_label: int) -> str:
    if disease == "Polio" and outcome_label == 1:
        return "Polio_PreResurg_1984_1990"
    if disease == "Pertussis" and outcome_label == 1:
        return "Pertussis_LatentResurg_2004_2019"
    if disease == "Polio" and outcome_label == 0:
        return "Polio_TrueElim_1991_1999"
    if disease == "Diphtheria" and outcome_label == 0:
        return "Diphtheria_TrueElim_1980_1999"
    if disease == "ECM" and outcome_label == 0:
        return "ECM_DeepRetreat_1988_2019"
    if disease == "Pertussis" and outcome_label == 0:
        return "Pertussis_wP_Retreat_1990_1999"
    return "Other"


def sample_acf(x: np.ndarray, max_lag: int = 5) -> list[float]:
    """Compute sample autocorrelation at lags 1..max_lag."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3 or np.std(x) < 1e-12:
        return [np.nan] * max_lag
    xc = x - np.mean(x)
    denom = float(np.dot(xc, xc))
    out = []
    for k in range(1, max_lag + 1):
        if k >= n - 1:
            out.append(np.nan)
        else:
            out.append(float(np.dot(xc[:-k], xc[k:]) / denom))
    return out


def compute_neff_bartlett_and_ar1(x: np.ndarray) -> tuple[float, float, float]:
    """
    Compute effective sample size N_eff for an autocorrelated series x:
    1) AR(1) Bretherton et al. (1999) / Dawdy-Matalas formula: N_eff = n * (1 - r1)/(1 + r1), bounded in [1, n]
    2) Bartlett / Bayley-Hammersley truncated sum over positive initial lags (Geyer initial positive sequence):
       N_eff = n / (1 + 2 * sum_{k=1}^{K} (1 - k/n) * r_k), bounded in [1, n]
    Returns (n_eff_ar1, n_eff_bartlett, lag1_acf).
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n <= 1:
        return float(n), float(n), np.nan
    acfs = sample_acf(x, max_lag=min(n - 2, 10))
    r1 = acfs[0]
    if not np.isfinite(r1):
        return float(n), float(n), np.nan

    # AR(1) N_eff
    r1_pos = max(0.0, min(r1, 0.99))
    neff_ar1 = float(np.clip(n * (1.0 - r1_pos) / (1.0 + r1_pos), 1.0, float(n)))

    # Truncated Bartlett N_eff (stop at first non-positive lag to avoid negative-tail noise)
    infl = 1.0
    for k, rk in enumerate(acfs, start=1):
        if not np.isfinite(rk) or rk <= 0.0:
            break
        infl += 2.0 * (1.0 - k / float(n)) * rk
    neff_bart = float(np.clip(n / max(infl, 1.0), 1.0, float(n)))
    return neff_ar1, neff_bart, r1


def weighted_auc(pos_groups: list[np.ndarray], neg_groups: list[np.ndarray]) -> float:
    """Equal-episode-weighted AUC: average pairwise AUC across all (pos_ep, neg_ep) pairs."""
    pair_aucs = []
    for p in pos_groups:
        p = p[np.isfinite(p)]
        if len(p) == 0:
            continue
        for q in neg_groups:
            q = q[np.isfinite(q)]
            if len(q) == 0:
                continue
            pair_aucs.append(mod8.fast_auc_from_arrays(p, q))
    return float(np.mean(pair_aucs)) if pair_aucs else np.nan


def obuchowski_clustered_auc_se(pos_groups: list[np.ndarray], neg_groups: list[np.ndarray]) -> tuple[float, float, float, float]:
    """
    Obuchowski (1997, Biometrics 53:567-578) clustered ROC AUC variance estimator
    for pooled-observation AUC when observations are clustered within K_pos positive
    and K_neg negative episodes. Uses structural components V10 (pos) and V01 (neg)
    summed within each cluster.
    Returns (auc_pooled, se_obuchowski, ci_lo_wald, ci_hi_wald).
    """
    pos_clean = [g[np.isfinite(g)] for g in pos_groups if np.any(np.isfinite(g))]
    neg_clean = [g[np.isfinite(g)] for g in neg_groups if np.any(np.isfinite(g))]
    kp, kn = len(pos_clean), len(neg_clean)
    if kp < 2 or kn < 2:
        return np.nan, np.nan, np.nan, np.nan
    all_p = np.concatenate(pos_clean)
    all_n = np.concatenate(neg_clean)
    mp, mn = len(all_p), len(all_n)
    theta = mod8.fast_auc_from_arrays(all_p, all_n)

    # Cluster-level structural sums
    # For each positive cluster i: sum_{a in cluster i} (1/mn * sum_{b in all_n} psi(X_ia, Y_b) - theta)
    s10 = []
    for p in pos_clean:
        v_ia = np.mean((p[:, None] > all_n[None, :]) + 0.5 * (p[:, None] == all_n[None, :]), axis=1)
        s10.append(float(np.sum(v_ia - theta)))
    s01 = []
    for q in neg_clean:
        v_jb = np.mean((all_p[:, None] > q[None, :]) + 0.5 * (all_p[:, None] == q[None, :]), axis=0)
        s01.append(float(np.sum(v_jb - theta)))

    s10 = np.array(s10, dtype=float)
    s01 = np.array(s01, dtype=float)
    var10 = (kp / (kp - 1.0)) * float(np.sum(s10 ** 2)) / (mp ** 2)
    var01 = (kn / (kn - 1.0)) * float(np.sum(s01 ** 2)) / (mn ** 2)
    se = float(np.sqrt(max(var10 + var01, 0.0)))
    # Note: small cluster count (df ~ min(kp, kn)-1 = 1) makes normal Wald conservative/wide;
    # we report standard normal Wald [theta +- 1.96*se] clipped to [0,1] AND exact cluster-boot CIs.
    ci_lo = float(np.clip(theta - 1.96 * se, 0.0, 1.0))
    ci_hi = float(np.clip(theta + 1.96 * se, 0.0, 1.0))
    return theta, se, ci_lo, ci_hi


def exact_episode_cluster_bootstrap(
    pos_groups: list[np.ndarray],
    neg_groups: list[np.ndarray],
    ref_pos_groups: list[np.ndarray] | None = None,
    ref_neg_groups: list[np.ndarray] | None = None,
) -> dict:
    """
    Exact enumeration of ALL (K_pos^K_pos) x (K_neg^K_neg) stratified episode-cluster
    bootstrap resamples! With K_pos=2 and K_neg=4, there are 2^2 * 4^4 = 1,024 exact draws
    (zero Monte Carlo error).
    Returns exact quantiles (2.5%, 50%, 97.5%), min, max, and exact paired two-sided p vs reference.
    """
    kp = len(pos_groups)
    kn = len(neg_groups)
    pos_draws = list(itertools.product(range(kp), repeat=kp))
    neg_draws = list(itertools.product(range(kn), repeat=kn))

    # Precompute pairwise AUCs between every (i, j) episode pair for fast exact computation
    # Wait: pooled AUC weights each drawn episode by its sample size n_e!
    pos_sizes = [int(np.isfinite(g).sum()) for g in pos_groups]
    neg_sizes = [int(np.isfinite(g).sum()) for g in neg_groups]
    pair_u = np.zeros((kp, kn), dtype=float)
    for i in range(kp):
        pi = pos_groups[i][np.isfinite(pos_groups[i])]
        for j in range(kn):
            nj = neg_groups[j][np.isfinite(neg_groups[j])]
            if len(pi) > 0 and len(nj) > 0:
                pair_u[i, j] = float(np.sum((pi[:, None] > nj[None, :]) + 0.5 * (pi[:, None] == nj[None, :])))

    has_ref = ref_pos_groups is not None and ref_neg_groups is not None
    if has_ref:
        ref_pos_sizes = [int(np.isfinite(g).sum()) for g in ref_pos_groups]
        ref_neg_sizes = [int(np.isfinite(g).sum()) for g in ref_neg_groups]
        ref_pair_u = np.zeros((kp, kn), dtype=float)
        for i in range(kp):
            pi = ref_pos_groups[i][np.isfinite(ref_pos_groups[i])]
            for j in range(kn):
                nj = ref_neg_groups[j][np.isfinite(ref_neg_groups[j])]
                if len(pi) > 0 and len(nj) > 0:
                    ref_pair_u[i, j] = float(np.sum((pi[:, None] > nj[None, :]) + 0.5 * (pi[:, None] == nj[None, :])))

    aucs_pooled = []
    aucs_eqwt = []
    diffs_pooled = []
    diffs_eqwt = []
    for pd_tup in pos_draws:
        for nd_tup in neg_draws:
            tot_u = 0.0
            tot_p = sum(pos_sizes[i] for i in pd_tup)
            tot_n = sum(neg_sizes[j] for j in nd_tup)
            eq_vals = []
            for i in pd_tup:
                for j in nd_tup:
                    tot_u += pair_u[i, j]
                    if pos_sizes[i] > 0 and neg_sizes[j] > 0:
                        eq_vals.append(pair_u[i, j] / (pos_sizes[i] * neg_sizes[j]))
            a_pool = tot_u / (tot_p * tot_n) if (tot_p > 0 and tot_n > 0) else np.nan
            a_eq = float(np.mean(eq_vals)) if eq_vals else np.nan
            aucs_pooled.append(a_pool)
            aucs_eqwt.append(a_eq)

            if has_ref:
                r_u = 0.0
                r_p = sum(ref_pos_sizes[i] for i in pd_tup)
                r_n = sum(ref_neg_sizes[j] for j in nd_tup)
                r_eq = []
                for i in pd_tup:
                    for j in nd_tup:
                        r_u += ref_pair_u[i, j]
                        if ref_pos_sizes[i] > 0 and ref_neg_sizes[j] > 0:
                            r_eq.append(ref_pair_u[i, j] / (ref_pos_sizes[i] * ref_neg_sizes[j]))
                ra_pool = r_u / (r_p * r_n) if (r_p > 0 and r_n > 0) else np.nan
                ra_eq = float(np.mean(r_eq)) if r_eq else np.nan
                diffs_pooled.append(a_pool - ra_pool)
                diffs_eqwt.append(a_eq - ra_eq)

    ap = np.array(aucs_pooled, dtype=float)
    ae = np.array(aucs_eqwt, dtype=float)
    res = dict(
        n_exact_combos=len(ap),
        exact_boot_pool_lo=float(np.nanpercentile(ap, 2.5)),
        exact_boot_pool_hi=float(np.nanpercentile(ap, 97.5)),
        exact_boot_pool_min=float(np.nanmin(ap)),
        exact_boot_pool_max=float(np.nanmax(ap)),
        exact_boot_eqwt_lo=float(np.nanpercentile(ae, 2.5)),
        exact_boot_eqwt_hi=float(np.nanpercentile(ae, 97.5)),
        exact_boot_eqwt_min=float(np.nanmin(ae)),
        exact_boot_eqwt_max=float(np.nanmax(ae)),
    )
    if has_ref:
        dp = np.array(diffs_pooled, dtype=float)
        de = np.array(diffs_eqwt, dtype=float)
        obs_dp = float(np.sum(pair_u) / (sum(pos_sizes) * sum(neg_sizes)) - np.sum(ref_pair_u) / (sum(ref_pos_sizes) * sum(ref_neg_sizes)))
        # Exact paired bootstrap p-value (fraction crossing 0, two-sided)
        p_pool = float(min(1.0, 2.0 * np.mean(dp <= 0.0))) if obs_dp > 0 else float(min(1.0, 2.0 * np.mean(dp >= 0.0)))
        obs_de = float(np.mean([pair_u[i, j] / (pos_sizes[i] * neg_sizes[j]) for i in range(kp) for j in range(kn)]) - np.mean([ref_pair_u[i, j] / (ref_pos_sizes[i] * ref_neg_sizes[j]) for i in range(kp) for j in range(kn)]))
        p_eq = float(min(1.0, 2.0 * np.mean(de <= 0.0))) if obs_de > 0 else float(min(1.0, 2.0 * np.mean(de >= 0.0)))
        res["exact_p_vs_ref_pool"] = p_pool
        res["exact_p_vs_ref_eqwt"] = p_eq
        res["exact_diff_pool_ci_lo"] = float(np.nanpercentile(dp, 2.5))
        res["exact_diff_pool_ci_hi"] = float(np.nanpercentile(dp, 97.5))
    return res


def run_audit_a():
    print("=== Statistical Audit Part (a): Effective Sample Size, Overlap, Episode-Clustered & LOEO AUC ===")
    conn = sqlite3.connect(DB_PATH)
    df_nat = pd.read_sql_query(
        """
        SELECT disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='national' AND cases_strict IS NOT NULL
          AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, year, month
        """,
        conn,
    )
    conn.close()

    raw_store = {}
    for d in mod8.SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].sort_values(["year", "month"]).reset_index(drop=True)
        raw_store[d] = (sub["cases_strict"].values.astype(float), sub["year"].values.astype(int), sub["month"].values.astype(int))

    df_ct6 = pd.read_csv(TAB_DIR / "ct6_multimodel_surveillance_series.csv")
    series_5yr = mod8.build_detrender_series_dict(raw_store, df_ct6, window_years=5, min_months=48)
    df_5 = mod8.assemble_unified_panel(series_5yr)
    df_5["episode"] = [episode_label(r.disease, r.outcome_label) for r in df_5.itertuples()]

    strata = mod8.get_benchmark_strata(df_5)
    # Attach episode column to strata
    strata = [(lbl, df_s.assign(episode=[episode_label(r.disease, r.outcome_label) for r in df_s.itertuples()])) for lbl, df_s in strata]

    # ------------------------------------------------------------------
    # A1: Episode Window Counts, Monthly Overlap, Within-Episode ACF, and N_eff
    # ------------------------------------------------------------------
    a1_rows = []
    audit_cols = [
        ("Spearman_AR1_Orig", "ar1_orig"),
        ("Spearman_AR1_CausalWithinGauss", "ar1_withingauss"),
        ("Spearman_AR1_CausalWithinLin", "ar1_withinlin"),
        ("Spectral_Reddening_Orig", "red_orig"),
        ("Hybrid_Orig", "hybrid_orig"),
        ("Hybrid_CausalWithinGauss", "hybrid_withingauss"),
        ("Cori_Renewal_Rt", "cori_rt_level"),
        ("Naive_Annual_Cases", "ann_mean"),
    ]
    for s_lbl, df_s in strata:
        for (lbl, ep), g in df_s.groupby(["outcome_label", "episode"], sort=True):
            g = g.sort_values("end_year")
            n_win = len(g)
            y_min, y_max = int(g["end_year"].min()), int(g["end_year"].max())
            # Distinct calendar months covered by all 5-year windows [ey-4, ey]
            covered_years = set()
            for ey in g["end_year"]:
                for yr in range(int(ey) - 4, int(ey) + 1):
                    covered_years.add(yr)
            unique_months = len(covered_years) * 12
            nominal_window_months = n_win * 60
            overlap_redundancy_ratio = nominal_window_months / max(unique_months, 1)
            # Adjacent-window month overlap (when end_years are consecutive)
            consec_pairs = int(np.sum(np.diff(g["end_year"].values) == 1))
            nonoverlap_5yr_blocks = unique_months / 60.0

            for m_lbl, col in audit_cols:
                vals = g[col].values.astype(float)
                acfs = sample_acf(vals, max_lag=5)
                neff_ar1, neff_bart, r1 = compute_neff_bartlett_and_ar1(vals)
                a1_rows.append(
                    dict(
                        stratum=s_lbl,
                        outcome_label=int(lbl),
                        episode=ep,
                        n_windows=n_win,
                        year_span=f"{y_min}-{y_max}",
                        unique_months_covered=unique_months,
                        nominal_window_months=nominal_window_months,
                        overlap_redundancy_x=round(overlap_redundancy_ratio, 2),
                        consec_80pct_overlap_pairs=consec_pairs,
                        nonoverlap_5yr_equiv=round(nonoverlap_5yr_blocks, 2),
                        metric=m_lbl,
                        ep_mean=round(float(np.nanmean(vals)), 4),
                        ep_median=round(float(np.nanmedian(vals)), 4),
                        ep_sd=round(float(np.nanstd(vals, ddof=1)), 4) if n_win > 1 else np.nan,
                        acf_lag1=round(acfs[0], 4) if np.isfinite(acfs[0]) else np.nan,
                        acf_lag2=round(acfs[1], 4) if np.isfinite(acfs[1]) else np.nan,
                        acf_lag3=round(acfs[2], 4) if np.isfinite(acfs[2]) else np.nan,
                        acf_lag4=round(acfs[3], 4) if np.isfinite(acfs[3]) else np.nan,
                        acf_lag5=round(acfs[4], 4) if np.isfinite(acfs[4]) else np.nan,
                        neff_ar1=round(neff_ar1, 2),
                        neff_bartlett=round(neff_bart, 2),
                    )
                )

    df_a1 = pd.DataFrame(a1_rows)
    df_a1.to_csv(OUT_DIR / "audit_a1_episode_overlap_neff.csv", index=False)

    print("\n--- A1 Summary: Nominal Windows vs Effective Sample Size (Spearman_AR1_Orig & CausalWithinGauss) ---")
    for s_lbl in ["All_Suppression_<=15k", "Matched_Volume_1k_10k", "Strictly_PreSurge_vs_MatchedElim"]:
        sub = df_a1[(df_a1.stratum == s_lbl) & (df_a1.metric == "Spearman_AR1_Orig")]
        pos_s = sub[sub.outcome_label == 1]
        neg_s = sub[sub.outcome_label == 0]
        print(
            f"  {s_lbl:32s} | POS: K={len(pos_s)} eps, n_win={pos_s.n_windows.sum()}, "
            f"5yr_eq={pos_s.nonoverlap_5yr_equiv.sum():.1f}, Neff_AR1={pos_s.neff_ar1.sum():.1f}, Neff_Bart={pos_s.neff_bartlett.sum():.1f} | "
            f"NEG: K={len(neg_s)} eps, n_win={neg_s.n_windows.sum()}, "
            f"5yr_eq={neg_s.nonoverlap_5yr_equiv.sum():.1f}, Neff_AR1={neg_s.neff_ar1.sum():.1f}, Neff_Bart={neg_s.neff_bartlett.sum():.1f}"
        )

    # ------------------------------------------------------------------
    # A2: Episode-Collapsed AUC (2 pos vs 4 neg episodes), Equal-Episode-Weighted AUC,
    #     Obuchowski Clustered-ROC SE, and Exact 1,024-Combo Episode-Cluster Bootstrap
    # ------------------------------------------------------------------
    a2_rows = []
    key_models = [
        ("Naive_Annual_Cases", "ann_mean"),
        ("Farrington_Exceedance_Z", "farrington_z"),
        ("TSIR_Susceptible_Drift", "tsir_susc_drift"),
        ("Cori_Renewal_Rt", "cori_rt_level"),
        ("Spearman_AR1_Orig", "ar1_orig"),
        ("Spectral_Reddening_Orig", "red_orig"),
        ("Hybrid_Orig", "hybrid_orig"),
        ("Spearman_AR1_CausalWithinGauss", "ar1_withingauss"),
        ("Spectral_Reddening_CausalWithinGauss", "red_withingauss"),
        ("Hybrid_CausalWithinGauss", "hybrid_withingauss"),
        ("Spearman_AR1_CausalWithinLin", "ar1_withinlin"),
        ("Hybrid_CausalWithinLin", "hybrid_withinlin"),
        ("Spearman_AR1_CausalOneSided", "ar1_causal1s"),
    ]

    for s_lbl, df_s in strata:
        pos_ep_names = sorted(df_s[df_s.outcome_label == 1]["episode"].unique())
        neg_ep_names = sorted(df_s[df_s.outcome_label == 0]["episode"].unique())

        # Reference groups for exact paired comparison
        cases_pos = [df_s[(df_s.outcome_label == 1) & (df_s.episode == e)]["ann_mean"].values.astype(float) for e in pos_ep_names]
        cases_neg = [df_s[(df_s.outcome_label == 0) & (df_s.episode == e)]["ann_mean"].values.astype(float) for e in neg_ep_names]
        rt_pos = [df_s[(df_s.outcome_label == 1) & (df_s.episode == e)]["cori_rt_level"].values.astype(float) for e in pos_ep_names]
        rt_neg = [df_s[(df_s.outcome_label == 0) & (df_s.episode == e)]["cori_rt_level"].values.astype(float) for e in neg_ep_names]

        for m_lbl, col in key_models:
            pos_g = [df_s[(df_s.outcome_label == 1) & (df_s.episode == e)][col].values.astype(float) for e in pos_ep_names]
            neg_g = [df_s[(df_s.outcome_label == 0) & (df_s.episode == e)][col].values.astype(float) for e in neg_ep_names]

            # Pooled AUC + Obuchowski SE
            auc_pool, se_ob, ob_lo, ob_hi = obuchowski_clustered_auc_se(pos_g, neg_g)
            auc_eq = weighted_auc(pos_g, neg_g)

            # Collapsed to 1 summary per episode (n_pos=2, n_neg=4)
            pos_means = np.array([np.nanmean(g) for g in pos_g])
            neg_means = np.array([np.nanmean(g) for g in neg_g])
            pos_meds = np.array([np.nanmedian(g) for g in pos_g])
            neg_meds = np.array([np.nanmedian(g) for g in neg_g])
            u_m, p_ep_mean = stats.mannwhitneyu(pos_means, neg_means, alternative="two-sided", method="exact")
            auc_ep_mean = float(u_m / (len(pos_means) * len(neg_means)))
            u_md, p_ep_med = stats.mannwhitneyu(pos_meds, neg_meds, alternative="two-sided", method="exact")
            auc_ep_med = float(u_md / (len(pos_meds) * len(neg_meds)))

            # Exact 1,024-combo episode-cluster bootstrap vs Cases and vs Cori Rt
            ex_cases = exact_episode_cluster_bootstrap(pos_g, neg_g, cases_pos, cases_neg)
            ex_rt = exact_episode_cluster_bootstrap(pos_g, neg_g, rt_pos, rt_neg)

            a2_rows.append(
                dict(
                    stratum=s_lbl,
                    k_pos_ep=len(pos_ep_names),
                    k_neg_ep=len(neg_ep_names),
                    n_pos_win=int((df_s.outcome_label == 1).sum()),
                    n_neg_win=int((df_s.outcome_label == 0).sum()),
                    model=m_lbl,
                    auc_pooled=round(auc_pool, 4),
                    auc_equal_ep_wt=round(auc_eq, 4),
                    obuchowski_se=round(se_ob, 4),
                    obuchowski_ci_lo=round(ob_lo, 4),
                    obuchowski_ci_hi=round(ob_hi, 4),
                    exact_ep_boot_pool_ci_lo=round(ex_cases["exact_boot_pool_lo"], 4),
                    exact_ep_boot_pool_ci_hi=round(ex_cases["exact_boot_pool_hi"], 4),
                    exact_ep_boot_pool_range=f"[{ex_cases['exact_boot_pool_min']:.4f}, {ex_cases['exact_boot_pool_max']:.4f}]",
                    exact_ep_boot_eqwt_ci_lo=round(ex_cases["exact_boot_eqwt_lo"], 4),
                    exact_ep_boot_eqwt_ci_hi=round(ex_cases["exact_boot_eqwt_hi"], 4),
                    exact_ep_boot_p_vs_cases=round(ex_cases["exact_p_vs_ref_pool"], 4),
                    exact_ep_boot_p_vs_cori_rt=round(ex_rt["exact_p_vs_ref_pool"], 4),
                    exact_ep_boot_eqwt_p_vs_cori_rt=round(ex_rt["exact_p_vs_ref_eqwt"], 4),
                    ep_collapsed_mean_auc=round(auc_ep_mean, 4),
                    ep_collapsed_mean_exact_mw_p=round(float(p_ep_mean), 4),
                    ep_collapsed_median_auc=round(auc_ep_med, 4),
                    ep_collapsed_median_exact_mw_p=round(float(p_ep_med), 4),
                )
            )

    df_a2 = pd.DataFrame(a2_rows)
    df_a2.to_csv(OUT_DIR / "audit_a2_episode_collapsed_and_clustered_auc.csv", index=False)

    print("\n--- A2 Summary: Matched_Volume_1k_10k Episode-Level & Exact Episode-Clustered AUC ---")
    cols_show = [
        "model", "auc_pooled", "auc_equal_ep_wt", "obuchowski_se",
        "exact_ep_boot_pool_ci_lo", "exact_ep_boot_pool_ci_hi",
        "exact_ep_boot_p_vs_cases", "exact_ep_boot_p_vs_cori_rt",
        "ep_collapsed_mean_auc", "ep_collapsed_mean_exact_mw_p",
    ]
    print(df_a2[df_a2.stratum == "Matched_Volume_1k_10k"][cols_show].to_string(index=False))

    # ------------------------------------------------------------------
    # A3: Leave-One-Episode-Out (LOEO) AUC & CIs (Stratified + Circular Block L=5)
    # ------------------------------------------------------------------
    rng = np.random.default_rng(20261203)
    a3_rows = []
    for s_lbl, df_s in strata:
        all_eps = sorted(df_s["episode"].unique())
        for drop_ep in ["NONE_FULL"] + all_eps:
            sub = df_s if drop_ep == "NONE_FULL" else df_s[df_s["episode"] != drop_ep].copy()
            sub = sub.sort_values(["disease", "outcome_label", "end_year"]).reset_index(drop=True)
            y = sub["outcome_label"].values.astype(int)
            n_p = int((y == 1).sum())
            n_n = int((y == 0).sum())
            k_p = int(sub[sub.outcome_label == 1]["episode"].nunique())
            k_n = int(sub[sub.outcome_label == 0]["episode"].nunique())
            if n_p < 2 or n_n < 2:
                continue

            # Build circular blocks (L=5) for dependence-adjusted CI inside each LOEO fold
            pos_eps_idx = [g.sort_values("end_year").index.values for _, g in sub[sub.outcome_label == 1].groupby("episode")]
            neg_eps_idx = [g.sort_values("end_year").index.values for _, g in sub[sub.outcome_label == 0].groupby("episode")]
            pos_blk = mod8.build_class_circular_blocks(pos_eps_idx, 5)
            neg_blk = mod8.build_class_circular_blocks(neg_eps_idx, 5)

            n_boot = 2000
            boot_indices = [mod8.draw_cbb_indices(pos_blk, neg_blk, n_p, n_n, rng) for _ in range(n_boot)]

            pos_ep_names = sorted(sub[sub.outcome_label == 1]["episode"].unique())
            neg_ep_names = sorted(sub[sub.outcome_label == 0]["episode"].unique())

            for m_lbl, col in key_models:
                sc = sub[col].values.astype(float)
                auc, p_mw, tpr10, _, _ = mod8.exact_auc_mw(y, sc)
                s_lo, s_hi = mod8.stratified_boot_auc_ci(y, sc, rng, n_boot=1000)

                # Equal-episode-weighted AUC
                pg = [sub[(sub.outcome_label == 1) & (sub.episode == e)][col].values.astype(float) for e in pos_ep_names]
                ng = [sub[(sub.outcome_label == 0) & (sub.episode == e)][col].values.astype(float) for e in neg_ep_names]
                auc_eq = weighted_auc(pg, ng)

                # Circular block bootstrap (L=5) CI
                b_aucs = np.full(n_boot, np.nan)
                for b, idx in enumerate(boot_indices):
                    yb = y[idx]
                    sb = sc[idx]
                    sp = sb[(yb == 1) & np.isfinite(sb)]
                    sn = sb[(yb == 0) & np.isfinite(sb)]
                    if len(sp) > 0 and len(sn) > 0:
                        b_aucs[b] = mod8.fast_auc_from_arrays(sp, sn)
                b_ok = b_aucs[np.isfinite(b_aucs)]
                cbb_lo = float(np.percentile(b_ok, 2.5)) if len(b_ok) > 0 else np.nan
                cbb_hi = float(np.percentile(b_ok, 97.5)) if len(b_ok) > 0 else np.nan

                a3_rows.append(
                    dict(
                        stratum=s_lbl,
                        dropped_episode=drop_ep,
                        k_pos_ep=k_p,
                        k_neg_ep=k_n,
                        n_pos_win=n_p,
                        n_neg_win=n_n,
                        model=m_lbl,
                        auc_pooled=round(auc, 4),
                        auc_equal_ep_wt=round(auc_eq, 4),
                        strat_ci_lo=round(s_lo, 4),
                        strat_ci_hi=round(s_hi, 4),
                        cbb_L5_ci_lo=round(cbb_lo, 4),
                        cbb_L5_ci_hi=round(cbb_hi, 4),
                        tpr_at_10fpr=round(tpr10, 4),
                    )
                )

    df_a3 = pd.DataFrame(a3_rows)
    df_a3.to_csv(OUT_DIR / "audit_a3_leave_one_episode_out_auc.csv", index=False)

    print("\n--- A3 Summary: Leave-One-Episode-Out AUC (Matched_Volume_1k_10k) ---")
    focus_m = ["Naive_Annual_Cases", "Cori_Renewal_Rt", "Spearman_AR1_Orig", "Spearman_AR1_CausalWithinGauss", "Spearman_AR1_CausalWithinLin", "Hybrid_Orig", "Hybrid_CausalWithinGauss"]
    piv_loeo = df_a3[(df_a3.stratum == "Matched_Volume_1k_10k") & (df_a3.model.isin(focus_m))].pivot(index="dropped_episode", columns="model", values="auc_pooled")
    print(piv_loeo[focus_m].to_string())

    print("\n--- A3 Detailed LOEO when dropping Pertussis (Polio-only positive) vs dropping Polio (Pertussis-only positive) ---")
    sub_pp = df_a3[(df_a3.stratum == "Matched_Volume_1k_10k") & (df_a3.dropped_episode.isin(["Pertussis_LatentResurg_2004_2019", "Polio_PreResurg_1984_1990"])) & (df_a3.model.isin(focus_m))]
    print(sub_pp[["dropped_episode", "model", "n_pos_win", "n_neg_win", "auc_pooled", "cbb_L5_ci_lo", "cbb_L5_ci_hi", "tpr_at_10fpr"]].to_string(index=False))


if __name__ == "__main__":
    run_audit_a()
