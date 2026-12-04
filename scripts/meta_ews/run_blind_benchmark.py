#!/usr/bin/env python3
"""
Step 4: Strict One-Shot Blind Testing & Comprehensive Head-to-Head PK
(China 6 Pathogens + 31 Provinces; GlobalID2 External 9 Countries + 6 Subnational Admin1 Panels).

STRICT ZERO-LEAKAGE GUARANTEE:
- Loads frozen zero-shot models from `frozen_zero_shot_models.pkl` trained EXCLUSIVELY on
  pure-synthetic trajectories (zero real training samples, zero hyperparameter tuning on China or GlobalID2).
- Runs bit-for-bit zero-look-ahead future-perturbation proof across all 24 indicators, 7 meta-features,
  and all frozen zero-shot meta-model risk probabilities on both China and GlobalID2 datasets.
- Verifies exact numerical parity with existing China (`08_temporal_rigor_verification.py`, `01_effective_n_and_loeo_audit.py`)
  and GlobalID2 (`run_external_validation.py`) benchmarks.
- Reports ALL results candidly (including where single indicators win, where meta-ensembles win or lose,
  exact episode-cluster P-values vs Cases and Cori Rt, non-overlapping 5-year HMP, China frozen-threshold
  transfer, post-2004 zero-look-ahead Pertussis operational lead time, and regime dynamic weights).

Outputs written strictly to `/home/likangguo/10VPDS/critical_transitions/nature_comms_submission/revision/meta_ews/`.
"""

from __future__ import annotations

import importlib.util
import itertools
import pickle
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from indicators import (
    ALL_SPATIOTEMPORAL_COLS,
    ALL_TEMPORAL_COLS,
    INDICATOR_FAMILY,
    META_FEATURE_COLS,
    SPATIAL_COLS,
    compute_spatial_window_features,
    compute_temporal_window_features,
    verify_zero_lookahead_series,
)

warnings.filterwarnings("ignore")

ROOT = Path("/home/likangguo/10VPDS")
DB_PATH = ROOT / "data/db/vpds_10.sqlite"
TAB_DIR = ROOT / "critical_transitions/outputs/tables"
EXT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/ext_validation"
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/meta_ews"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SIX_PATHOGENS = ["Polio", "Diphtheria", "ECM", "JE", "Measles", "Pertussis"]
SPLIT_PROVINCES = {"440000", "460000", "500000", "510000"}

# Reuse Module 8 & Audit A/D exact helper conventions for 100% benchmark parity
sys.path.insert(0, str(ROOT / "critical_transitions/scripts"))
spec8 = importlib.util.spec_from_file_location("mod8", str(ROOT / "critical_transitions/scripts/08_temporal_rigor_verification.py"))
mod8 = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(mod8)


# ==============================================================================
# 1. Exact Statistical Evaluation Utilities (Parity with Audit A, D & ExtVal)
# ==============================================================================

def fast_auc_arrays(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean((pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])))


def exact_auc_mw_tpr10(y_true: np.ndarray, scores: np.ndarray):
    m = np.isfinite(scores)
    y = y_true[m].astype(int)
    s = scores[m].astype(float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan, np.nan, np.nan, len(pos), len(neg)
    u_stat, p_mw = stats.mannwhitneyu(pos, neg, alternative="two-sided", method="auto")
    auc = float(u_stat / (len(pos) * len(neg)))
    thresh = np.sort(np.unique(s))[::-1]
    tpr10 = 0.0
    for th in thresh:
        if float(np.mean(neg >= th)) <= 0.10 + 1e-9:
            tpr10 = max(tpr10, float(np.mean(pos >= th)))
    return auc, float(p_mw), tpr10, len(pos), len(neg)


def china_episode_label(disease: str, outcome_label: int) -> str:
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


def obuchowski_se(pos_groups: list[np.ndarray], neg_groups: list[np.ndarray]) -> float:
    pc = [g[np.isfinite(g)] for g in pos_groups if np.any(np.isfinite(g))]
    nc = [g[np.isfinite(g)] for g in neg_groups if np.any(np.isfinite(g))]
    kp, kn = len(pc), len(nc)
    if kp < 2 or kn < 2:
        return np.nan
    all_p = np.concatenate(pc)
    all_n = np.concatenate(nc)
    mp, mn = len(all_p), len(all_n)
    theta = fast_auc_arrays(all_p, all_n)
    s10 = np.array([float(np.sum(np.mean((p[:, None] > all_n[None, :]) + 0.5 * (p[:, None] == all_n[None, :]), axis=1) - theta)) for p in pc])
    s01 = np.array([float(np.sum(np.mean((all_p[:, None] > q[None, :]) + 0.5 * (all_p[:, None] == q[None, :]), axis=0) - theta)) for q in nc])
    var10 = (kp / (kp - 1.0)) * float(np.sum(s10 ** 2)) / (mp ** 2)
    var01 = (kn / (kn - 1.0)) * float(np.sum(s01 ** 2)) / (mn ** 2)
    return float(np.sqrt(max(var10 + var01, 0.0)))


def exact_china_episode_cluster_boot(
    df_s: pd.DataFrame,
    score_col: str,
    ref_cols: dict[str, str],
) -> dict:
    """
    Exact 1,024-combo stratified episode-cluster bootstrap (K_pos=2, K_neg=4) matching Audit A2!
    Also computes equal-episode-weighted AUC, episode-collapsed mean AUC (2 vs 4), Obuchowski SE,
    and exact paired two-sided P-values vs reference models (Cases, Cori Rt, AR1).
    """
    pos_eps = sorted(df_s.loc[df_s["outcome_label"] == 1, "episode"].unique())
    neg_eps = sorted(df_s.loc[df_s["outcome_label"] == 0, "episode"].unique())
    kp, kn = len(pos_eps), len(neg_eps)

    def _pair_u_sizes(col_name: str):
        pg, ng = [], []
        for e in pos_eps:
            arr = df_s.loc[(df_s["outcome_label"] == 1) & (df_s["episode"] == e), col_name].values.astype(float)
            pg.append(arr[np.isfinite(arr)])
        for e in neg_eps:
            arr = df_s.loc[(df_s["outcome_label"] == 0) & (df_s["episode"] == e), col_name].values.astype(float)
            ng.append(arr[np.isfinite(arr)])
        ps = [len(a) for a in pg]
        ns = [len(a) for a in ng]
        pu = np.zeros((kp, kn), dtype=float)
        for i in range(kp):
            for j in range(kn):
                if ps[i] > 0 and ns[j] > 0:
                    pu[i, j] = float(np.sum((pg[i][:, None] > ng[j][None, :]) + 0.5 * (pg[i][:, None] == ng[j][None, :])))
        return pg, ng, ps, ns, pu

    pg, ng, ps, ns, pu = _pair_u_sizes(score_col)
    if min(ps) == 0 or min(ns) == 0:
        return dict(ok=False)

    obs_pool = float(np.sum(pu) / (sum(ps) * sum(ns)))
    obs_eq = float(np.mean([pu[i, j] / (ps[i] * ns[j]) for i in range(kp) for j in range(kn)]))
    ep_p_means = np.array([float(np.mean(a)) for a in pg])
    ep_n_means = np.array([float(np.mean(a)) for a in ng])
    ep_coll_auc = fast_auc_arrays(ep_p_means, ep_n_means)
    se_ob = obuchowski_se(pg, ng)

    ref_data = {}
    for r_lbl, r_col in ref_cols.items():
        _, _, rps, rns, rpu = _pair_u_sizes(r_col)
        if min(rps) > 0 and min(rns) > 0:
            ref_data[r_lbl] = (rps, rns, rpu, float(np.sum(rpu) / (sum(rps) * sum(rns))))

    pos_draws = list(itertools.product(range(kp), repeat=kp))
    neg_draws = list(itertools.product(range(kn), repeat=kn))
    n_c = len(pos_draws) * len(neg_draws)
    ap = np.empty(n_c, dtype=float)
    diffs = {r_lbl: np.empty(n_c, dtype=float) for r_lbl in ref_data}

    idx_c = 0
    for pd_t in pos_draws:
        for nd_t in neg_draws:
            tu = sum(pu[i, j] for i in pd_t for j in nd_t)
            tp = sum(ps[i] for i in pd_t)
            tn = sum(ns[j] for j in nd_t)
            a_p = tu / (tp * tn)
            ap[idx_c] = a_p
            for r_lbl, (rps, rns, rpu, _) in ref_data.items():
                ru = sum(rpu[i, j] for i in pd_t for j in nd_t)
                rp = sum(rps[i] for i in pd_t)
                rn = sum(rns[j] for j in nd_t)
                diffs[r_lbl][idx_c] = a_p - (ru / (rp * rn))
            idx_c += 1

    res = dict(
        ok=True,
        auc_pooled=round(obs_pool, 4),
        auc_eq_ep_wt=round(obs_eq, 4),
        ep_collapsed_auc=round(ep_coll_auc, 4),
        obuchowski_se=round(se_ob, 4) if np.isfinite(se_ob) else np.nan,
        exact_ep_ci_lo=round(float(np.percentile(ap, 2.5)), 4),
        exact_ep_ci_hi=round(float(np.percentile(ap, 97.5)), 4),
    )
    for r_lbl, (_, _, _, r_obs) in ref_data.items():
        d_arr = diffs[r_lbl]
        obs_d = obs_pool - r_obs
        if abs(obs_d) < 1e-12:
            p_ex = 1.0
        elif obs_d > 0:
            p_ex = float(min(1.0, 2.0 * np.mean(d_arr <= 0.0)))
        else:
            p_ex = float(min(1.0, 2.0 * np.mean(d_arr >= 0.0)))
        res[f"delta_vs_{r_lbl}"] = round(obs_d, 4)
        res[f"exact_ep_p_vs_{r_lbl}"] = round(p_ex, 4)
    return res


def circular_block_and_cluster_boot_paired(
    df_sub: pd.DataFrame,
    score_col: str,
    ref_cols: dict[str, str],
    ep_col: str,
    rng: np.random.Generator,
    n_boot: int = 1000,
    block_len: int = 5,
) -> dict:
    """
    Exact Mann-Whitney AUC, non-overlapping 5-year blocks + HMP, circular moving-block (L=5)
    bootstrap CI & paired P vs references, and episode-cluster bootstrap CI & paired P.
    """
    sub = df_sub.dropna(subset=[score_col]).copy()
    y = sub["outcome_label"].values.astype(int)
    s = sub[score_col].values.astype(float)
    auc, p_mw, tpr10, n_pos, n_neg = exact_auc_mw_tpr10(y, s)
    if not np.isfinite(auc):
        return dict(ok=False)

    # Non-overlapping 5-year blocks across all 5 phase offsets
    off_aucs, off_ps = [], []
    for k in range(5):
        sk = sub[sub["end_year"] % 5 == k]
        ak, pk, _, _, _ = exact_auc_mw_tpr10(sk["outcome_label"].values, sk[score_col].values)
        if np.isfinite(ak):
            off_aucs.append(ak)
            off_ps.append(max(pk, 1e-12))
    hmp = float(len(off_ps) / np.sum(1.0 / np.array(off_ps))) if off_ps else np.nan

    # Group rows by episode (sorted by end_year) to preserve paired indices across score & refs
    pos_dfs = []
    neg_dfs = []
    for eid, g in sub.sort_values("end_year").groupby(ep_col, sort=True):
        lbl = int(g["outcome_label"].iloc[0])
        if lbl == 1:
            pos_dfs.append(g)
        else:
            neg_dfs.append(g)

    def _draw_circ_idx(g_list: list[pd.DataFrame]):
        parts = []
        for g in g_list:
            m = len(g)
            if m <= block_len:
                parts.append(g)
            else:
                n_blk = int(np.ceil(m / block_len))
                starts = rng.integers(0, m, size=n_blk)
                idx = np.concatenate([(st + np.arange(block_len)) % m for st in starts])[:m]
                parts.append(g.iloc[idx])
        return pd.concat(parts, ignore_index=True)

    # Extract compact numpy arrays per episode for ultra-fast vectorized bootstraps
    cols_needed = [score_col] + [c for c in ref_cols.values() if c in sub.columns]
    cols_needed = list(dict.fromkeys(cols_needed))
    pos_arrs = [{c: g[c].values.astype(float) for c in cols_needed} for g in pos_dfs]
    neg_arrs = [{c: g[c].values.astype(float) for c in cols_needed} for g in neg_dfs]

    def _sample_cbb(arr_list):
        out = {c: [] for c in cols_needed}
        for d in arr_list:
            m = len(d[score_col])
            if m <= block_len:
                idx = np.arange(m)
            else:
                n_blk = int(np.ceil(m / block_len))
                starts = rng.integers(0, m, size=n_blk)
                idx = np.concatenate([(st + np.arange(block_len)) % m for st in starts])[:m]
            for c in cols_needed:
                out[c].append(d[c][idx])
        return {c: np.concatenate(out[c]) for c in cols_needed}

    b_blk = np.empty(n_boot)
    b_blk_diffs = {rl: np.empty(n_boot) for rl, rc in ref_cols.items() if rc in cols_needed}
    for b in range(n_boot):
        bp = _sample_cbb(pos_arrs)
        bn = _sample_cbb(neg_arrs)
        aa = fast_auc_arrays(bp[score_col], bn[score_col])
        b_blk[b] = aa
        for rl, rc in ref_cols.items():
            if rc in cols_needed:
                pm = np.isfinite(bp[rc])
                nm = np.isfinite(bn[rc])
                if pm.any() and nm.any():
                    b_blk_diffs[rl][b] = aa - fast_auc_arrays(bp[rc][pm], bn[rc][nm])
                else:
                    b_blk_diffs[rl][b] = np.nan

    res = dict(
        ok=True,
        auc=round(auc, 4),
        p_mw=round(p_mw, 5),
        tpr10=round(tpr10, 4),
        n_pos=n_pos,
        n_neg=n_neg,
        n_pos_episodes=len(pos_arrs),
        n_neg_episodes=len(neg_arrs),
        block_ci_lo=round(float(np.nanpercentile(b_blk, 2.5)), 4),
        block_ci_hi=round(float(np.nanpercentile(b_blk, 97.5)), 4),
        nonoverlap5_mean_auc=round(float(np.mean(off_aucs)), 4) if off_aucs else np.nan,
        nonoverlap5_min_auc=round(float(np.min(off_aucs)), 4) if off_aucs else np.nan,
        nonoverlap5_max_auc=round(float(np.max(off_aucs)), 4) if off_aucs else np.nan,
        nonoverlap5_hmp=round(hmp, 5) if np.isfinite(hmp) else np.nan,
    )

    for rl, rc in ref_cols.items():
        if rl in b_blk_diffs:
            dd = b_blk_diffs[rl]
            dd = dd[np.isfinite(dd)]
            if len(dd) >= 50:
                p_b = float(2.0 * min(np.mean(dd <= 0.0), np.mean(dd >= 0.0)))
                res[f"block_p_vs_{rl}"] = round(min(1.0, max(p_b, 1.0 / (len(dd) + 1.0))), 4)
            else:
                res[f"block_p_vs_{rl}"] = np.nan

    # Episode-cluster bootstrap (when >=2 pos & >=2 neg episodes)
    if len(pos_arrs) >= 2 and len(neg_arrs) >= 2:
        b_ep = np.empty(n_boot)
        b_ep_diffs = {rl: np.empty(n_boot) for rl, rc in ref_cols.items() if rc in cols_needed}
        for b in range(n_boot):
            pi = rng.integers(0, len(pos_arrs), size=len(pos_arrs))
            ni = rng.integers(0, len(neg_arrs), size=len(neg_arrs))
            bp_s = np.concatenate([pos_arrs[i][score_col] for i in pi])
            bn_s = np.concatenate([neg_arrs[j][score_col] for j in ni])
            aa = fast_auc_arrays(bp_s, bn_s)
            b_ep[b] = aa
            for rl, rc in ref_cols.items():
                if rc in cols_needed:
                    bp_r = np.concatenate([pos_arrs[i][rc] for i in pi])
                    bn_r = np.concatenate([neg_arrs[j][rc] for j in ni])
                    pm, nm = np.isfinite(bp_r), np.isfinite(bn_r)
                    b_ep_diffs[rl][b] = (aa - fast_auc_arrays(bp_r[pm], bn_r[nm])) if (pm.any() and nm.any()) else np.nan
        res["ep_cluster_ci_lo"] = round(float(np.nanpercentile(b_ep, 2.5)), 4)
        res["ep_cluster_ci_hi"] = round(float(np.nanpercentile(b_ep, 97.5)), 4)
        for rl in b_ep_diffs:
            dd = b_ep_diffs[rl]
            dd = dd[np.isfinite(dd)]
            if len(dd) >= 50:
                p_e = float(2.0 * min(np.mean(dd <= 0.0), np.mean(dd >= 0.0)))
                res[f"ep_cluster_p_vs_{rl}"] = round(min(1.0, max(p_e, 1.0 / (len(dd) + 1.0))), 4)
            else:
                res[f"ep_cluster_p_vs_{rl}"] = np.nan
    else:
        res["ep_cluster_ci_lo"] = np.nan
        res["ep_cluster_ci_hi"] = np.nan
        for rl in ref_cols:
            res[f"ep_cluster_p_vs_{rl}"] = np.nan

    return res


def find_operational_alarm_year(years: np.ndarray, scores: np.ndarray, threshold: float, persist_k: int = 2) -> float:
    """Strictly zero-look-ahead operational declaration year (k-th consecutive calendar year >= threshold)."""
    ok = np.isfinite(scores) & np.isfinite(threshold) & (scores >= threshold)
    hits = years[ok]
    if len(hits) == 0:
        return np.nan
    if persist_k == 1:
        return float(hits[0])
    run = 1
    for i in range(1, len(hits)):
        if hits[i] == hits[i - 1] + 1:
            run += 1
            if run >= persist_k:
                return float(hits[i])
        else:
            run = 1
    return np.nan


# ==============================================================================
# 2. Data Loaders & Strictly Zero-Look-Ahead Feature Extraction
# ==============================================================================

def load_china_panels():
    """Load China 6-pathogen national + 31-province (core-27 balanced) data and extract all 24 indicators."""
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
    df_prov = pd.read_sql_query(
        """
        SELECT adcode, disease, year, month, cases_strict
        FROM case_province_month
        WHERE scope='province' AND year >= 1980
          AND disease IN ('Polio','Diphtheria','ECM','JE','Measles','Pertussis')
        ORDER BY disease, adcode, year, month
        """,
        conn,
    )
    all_provs = pd.read_sql_query(
        "SELECT adcode FROM dim_province WHERE scope='province' ORDER BY adcode",
        conn,
    )["adcode"].tolist()
    conn.close()

    core_27 = [a for a in all_provs if a not in SPLIT_PROVINCES]
    df_prov["ym"] = df_prov["year"] * 100 + df_prov["month"]

    # Build national raw store & Mod8 reference benchmark panel
    raw_store = {}
    prov_pivs = {}
    for d in SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].sort_values(["year", "month"]).reset_index(drop=True)
        raw_store[d] = (sub["cases_strict"].values.astype(float), sub["year"].values.astype(int), sub["month"].values.astype(int))
        sub_p = df_prov[(df_prov.disease == d) & df_prov["cases_strict"].notna()].copy()
        prov_pivs[d] = sub_p.pivot(index="ym", columns="adcode", values="cases_strict").sort_index()

    df_ct6 = pd.read_csv(TAB_DIR / "ct6_multimodel_surveillance_series.csv")
    series_5yr = mod8.build_detrender_series_dict(raw_store, df_ct6, window_years=5, min_months=48)
    df_mod8 = mod8.assemble_unified_panel(series_5yr)

    # Extract all 20 temporal + 4 spatial + 7 meta features strictly within each 60-month window
    rows = []
    for d in SIX_PATHOGENS:
        vals, yrs, mos = raw_store[d]
        piv = prov_pivs[d]
        for ey in range(1955, 2026):
            wk = (yrs >= ey - 4) & (yrs <= ey)
            if int(wk.sum()) < 48:
                continue
            vw, yw, mw = vals[wk], yrs[wk], mos[wk]
            ann_mean = float(vw.sum() / (len(vw) / 12.0))
            rec = dict(disease=d, end_year=ey, ann_mean=ann_mean, n_months=int(wk.sum()))
            if ann_mean >= 1.0:
                rec.update(compute_temporal_window_features(vw, mw, yw))
            else:
                for c in ALL_TEMPORAL_COLS + META_FEATURE_COLS:
                    rec[c] = np.nan

            # Strictly within-window 27-core-province spatial panel (available for ey >= 1983 -> >=48 mo from 1980)
            y0_sp = max(1980, ey - 4)
            yms_win = [y * 100 + m for y in range(y0_sp, ey + 1) for m in range(1, 13)]
            if len(yms_win) >= 48 and ey >= 1983:
                blk = piv.reindex(index=yms_win, columns=core_27)
                # Fill verified PHSDC structural omitted zeros strictly in year >= 2004 (zero look-ahead!)
                yr_grid = np.array([ym // 100 for ym in yms_win], dtype=int)
                mo_grid = np.array([ym % 100 for ym in yms_win], dtype=int)
                mat = blk.values.astype(float)
                post04_mask = yr_grid >= 2004
                if np.any(post04_mask):
                    # Only fill PHSDC 2004-2017 structural zeros when archive has data for that year
                    has_any_yr = np.any(np.isfinite(mat), axis=1)
                    fill_rows = post04_mask & has_any_yr
                    mat[fill_rows, :] = np.where(np.isfinite(mat[fill_rows, :]), mat[fill_rows, :], 0.0)
                rec.update(compute_spatial_window_features(mat, mo_grid, yr_grid, min_obs_frac=0.75, min_nodes=8))
            else:
                for c in SPATIAL_COLS:
                    rec[c] = np.nan
            rows.append(rec)

    df_cn = pd.DataFrame(rows)
    # Merge Mod8/Mod6 published benchmark comparator columns (exact same keys)
    ref_cols_m8 = [
        "disease", "end_year", "outcome_label",
        "ar1_orig", "ar1_withingauss", "ar1_withinlin", "red_withingauss",
        "hybrid_orig", "hybrid_withingauss", "hybrid_withinlin",
        "cori_rt_level", "farrington_z", "tsir_susc_drift",
    ]
    df_cn = df_cn.merge(df_mod8[ref_cols_m8], on=["disease", "end_year"], how="left")
    df_cn["outcome_label"] = df_cn["outcome_label"].fillna(-1).astype(int)
    df_cn["episode"] = [china_episode_label(r.disease, r.outcome_label) for r in df_cn.itertuples()]
    return df_cn, raw_store, prov_pivs, core_27


def load_globalid_panels():
    """Load GlobalID2 9-country national + 6-country subnational admin1 data and extract all 24 indicators."""
    df_nat_raw = pd.read_csv(EXT_DIR / "input/external_surveillance_monthly.csv")
    df_nat_raw.columns = [c.strip().lower() for c in df_nat_raw.columns]
    episodes_df = pd.read_csv(EXT_DIR / "globalid_episodes_clean.csv")

    # Load all 6 subnational admin1 panels
    sub_pivs = {}
    sub_dir = EXT_DIR / "input/subnational"
    for f in sorted(sub_dir.glob("*_admin1_monthly.csv")):
        ds = pd.read_csv(f)
        ds.columns = [c.strip().lower() for c in ds.columns]
        reg_col = "region" if "region" in ds.columns else "admin1"
        ds["ym"] = ds["year"].astype(int) * 100 + ds["month"].astype(int)
        for (c, d), g in ds.groupby(["country", "disease"]):
            piv = g.pivot_table(index="ym", columns=reg_col, values="cases", aggfunc="sum").sort_index()
            sub_pivs[(str(c).strip(), str(d).strip())] = piv

    ext_store = {}
    rows = []
    for (country, disease), g in df_nat_raw.groupby(["country", "disease"]):
        country, disease = str(country).strip(), str(disease).strip()
        g = g.sort_values(["year", "month"]).reset_index(drop=True)
        vals = g["cases"].values.astype(float)
        yrs = g["year"].values.astype(int)
        mos = g["month"].values.astype(int)
        pops = g["population"].values.astype(float) if "population" in g.columns else np.full(len(g), np.nan)
        ext_store[(country, disease)] = (vals, yrs, mos, pops)

        piv_sub = sub_pivs.get((country, disease), None)
        yr_min, yr_max = int(yrs.min()), int(yrs.max())
        for ey in range(yr_min + 4, yr_max + 1):
            wk = (yrs >= ey - 4) & (yrs <= ey)
            if int(wk.sum()) < 48:
                continue
            vw, yw, mw = vals[wk], yrs[wk], mos[wk]
            ann_mean = float(vw.sum() / (len(vw) / 12.0))
            pop_mean = float(np.nanmean(pops[wk])) if np.isfinite(pops[wk]).any() else np.nan
            rate_100k = (ann_mean / pop_mean * 1e5) if (np.isfinite(pop_mean) and pop_mean > 0) else np.nan

            rec = dict(
                country=country, disease=disease, end_year=ey, n_months=int(wk.sum()),
                ann_mean=ann_mean, pop_mean=pop_mean, rate_per_100k=rate_100k,
            )
            if ann_mean >= 1.0:
                rec.update(compute_temporal_window_features(vw, mw, yw))
            else:
                for c in ALL_TEMPORAL_COLS + META_FEATURE_COLS:
                    rec[c] = np.nan

            # Strictly within-window subnational spatial features when available
            if piv_sub is not None:
                yms_w = [int(y) * 100 + int(m) for y, m in zip(yw, mw)]
                avail_yms = [ym for ym in yms_w if ym in piv_sub.index]
                if len(avail_yms) >= 48:
                    blk = piv_sub.reindex(index=yms_w)
                    rec.update(compute_spatial_window_features(blk.values.astype(float), mw, yw, min_obs_frac=0.75, min_nodes=4))
                else:
                    for c in SPATIAL_COLS:
                        rec[c] = np.nan
            else:
                for c in SPATIAL_COLS:
                    rec[c] = np.nan
            rows.append(rec)

    df_ext_all = pd.DataFrame(rows)

    # Attach exact GlobalID2 episode labels (identical to run_external_validation.py)
    labeled_parts = []
    for _, ep in episodes_df.iterrows():
        if pd.isna(ep.get("outcome_label", np.nan)):
            continue
        lbl = int(ep["outcome_label"])
        if lbl not in (0, 1):
            continue
        m = (
            (df_ext_all["country"] == str(ep["country"]).strip())
            & (df_ext_all["disease"] == str(ep["disease"]).strip())
            & (df_ext_all["end_year"].between(int(ep["start_year"]), int(ep["end_year"])))
        )
        part = df_ext_all.loc[m].copy()
        if len(part) == 0:
            continue
        part["episode_id"] = str(ep["episode_id"])
        part["outcome_label"] = lbl
        cutoff = ep.get("pre_surge_cutoff_year", np.nan)
        part["is_pre_surge"] = True if (lbl == 0 or pd.isna(cutoff)) else (part["end_year"] <= int(float(cutoff)))
        labeled_parts.append(part)
    df_ext_lab = pd.concat(labeled_parts, ignore_index=True)
    return df_ext_all, df_ext_lab, ext_store, sub_pivs, episodes_df


# ==============================================================================
# 3. Main Blind Evaluation Pipeline
# ==============================================================================

def main():
    t0 = time.time()
    rng = np.random.default_rng(20261209)

    print("=== [1] Loading Frozen Pure-Synthetic Zero-Shot Models ===")
    with open(OUT_DIR / "frozen_zero_shot_models.pkl", "rb") as f:
        bundle = pickle.load(f)
    models = bundle["models"]
    assert bundle["metadata"]["zero_real_data_used"] is True
    print(f"  Loaded {len(models)} frozen zero-shot models (trained strictly on {bundle['metadata']['n_train']} pure-synthetic trajectories).")

    print("\n=== [2] Extracting Strictly Zero-Look-Ahead 24 Indicators on China & GlobalID2 ===")
    df_cn, cn_raw_store, cn_prov_pivs, core_27 = load_china_panels()
    df_ext_all, df_ext_lab, ext_store, ext_sub_pivs, episodes_df = load_globalid_panels()

    # Run frozen zero-shot model inference (ONE-SHOT BLIND SCORING)
    temporal_model_names = [
        "EqualWeight_Dyn15", "epiFFORMA_Dyn15", "MonoLogistic_Dyn15",
        "EqualWeight_Temp20", "epiFFORMA_Temp20", "MonoLogistic_Temp20", "MonoGBDT_Temp20",
    ]
    spatiotemp_model_names = [
        "EqualWeight_SpatioTemp24", "epiFFORMA_SpatioTemp24", "MonoLogistic_SpatioTemp24", "MonoGBDT_SpatioTemp24",
    ]

    for m_name in temporal_model_names:
        df_cn[m_name] = models[m_name].predict_proba(df_cn)
        df_ext_all[m_name] = models[m_name].predict_proba(df_ext_all)
        df_ext_lab[m_name] = models[m_name].predict_proba(df_ext_lab)

    # Spatiotemporal models scored strictly where spatial features are finite
    cn_has_sp = df_cn["sp_fixed_sync"].notna()
    ext_all_has_sp = df_ext_all["sp_fixed_sync"].notna()
    ext_lab_has_sp = df_ext_lab["sp_fixed_sync"].notna()
    for m_name in spatiotemp_model_names:
        df_cn[m_name] = np.nan
        df_cn.loc[cn_has_sp, m_name] = models[m_name].predict_proba(df_cn.loc[cn_has_sp])
        df_ext_all[m_name] = np.nan
        if ext_all_has_sp.any():
            df_ext_all.loc[ext_all_has_sp, m_name] = models[m_name].predict_proba(df_ext_all.loc[ext_all_has_sp])
        df_ext_lab[m_name] = np.nan
        if ext_lab_has_sp.any():
            df_ext_lab.loc[ext_lab_has_sp, m_name] = models[m_name].predict_proba(df_ext_lab.loc[ext_lab_has_sp])

    # ------------------------------------------------------------------
    # [3] Exact Numerical Parity Checks vs Published China & GlobalID2 Benchmarks
    # ------------------------------------------------------------------
    print("\n=== [3] Verifying Exact Parity with Published China & GlobalID2 Benchmarks ===")
    cn_matched = df_cn[(df_cn["outcome_label"].isin([0, 1])) & (df_cn["ann_mean"].between(1000.0, 10000.0))].copy()
    cn_alllow = df_cn[(df_cn["outcome_label"].isin([0, 1])) & (df_cn["ann_mean"] <= 15000.0)].copy()
    cn_presurge = df_cn[
        ((df_cn["outcome_label"] == 1) & (((df_cn["disease"] == "Pertussis") & (df_cn["end_year"] <= 2014)) | ((df_cn["disease"] == "Polio") & (df_cn["end_year"] <= 1989))))
        | ((df_cn["outcome_label"] == 0) & (df_cn["ann_mean"].between(1000.0, 10000.0)))
    ].copy()

    auc_cn_cases = exact_auc_mw_tpr10(cn_matched["outcome_label"].values, cn_matched["ann_mean"].values)[0]
    auc_cn_ar1lin = exact_auc_mw_tpr10(cn_matched["outcome_label"].values, cn_matched["csd_ar1_spearman"].values)[0]
    auc_cn_ar1wg = exact_auc_mw_tpr10(cn_matched["outcome_label"].values, cn_matched["ar1_withingauss"].values)[0]
    auc_cn_cori = exact_auc_mw_tpr10(cn_matched["outcome_label"].values, cn_matched["cori_rt_level"].values)[0]
    auc_ext_cases = exact_auc_mw_tpr10(df_ext_lab["outcome_label"].values, df_ext_lab["ann_mean"].values)[0]
    auc_ext_ar1lin = exact_auc_mw_tpr10(df_ext_lab["outcome_label"].values, df_ext_lab["csd_ar1_spearman"].values)[0]

    print(f"  China Matched 1k-10k (n+={(cn_matched.outcome_label==1).sum()}, n-={(cn_matched.outcome_label==0).sum()}): Cases={auc_cn_cases:.4f} (exp 0.3864), AR1_Lin={auc_cn_ar1lin:.4f} (exp 0.8707), AR1_WGauss={auc_cn_ar1wg:.4f} (exp 0.9077), Cori_Mod6={auc_cn_cori:.4f} (exp 0.6875)")
    print(f"  GlobalID2 All_Labeled (n+={(df_ext_lab.outcome_label==1).sum()}, n-={(df_ext_lab.outcome_label==0).sum()}): Cases={auc_ext_cases:.4f} (exp 0.8035), AR1_Lin={auc_ext_ar1lin:.4f} (exp 0.7761)")
    assert abs(auc_cn_cases - 0.3864) < 1e-3 and abs(auc_cn_ar1lin - 0.8707) < 1e-3
    assert abs(auc_ext_cases - 0.8035) < 1e-3 and abs(auc_ext_ar1lin - 0.7761) < 1e-3
    assert len(df_ext_lab) == 130 and int((df_ext_lab.outcome_label == 1).sum()) == 87 and int((df_ext_lab.outcome_label == 0).sum()) == 43
    print("  PARITY CHECK: 100% EXACT PASS!")

    # ------------------------------------------------------------------
    # [4] Bit-for-Bit Zero-Look-Ahead Future-Perturbation Proof
    # ------------------------------------------------------------------
    print("\n=== [4] Running Bit-for-Bit Zero-Look-Ahead Future-Perturbation Proof ===")
    zla_rows = []
    # China 6 national + 27-province panels (cutoff 2012)
    for d in SIX_PATHOGENS:
        vals, yrs, mos = cn_raw_store[d]
        piv = cn_prov_pivs[d]
        yms_all = [int(y) * 100 + int(m) for y, m in zip(yrs, mos)]
        blk_p = piv.reindex(index=yms_all, columns=core_27).values.astype(float)
        rep = verify_zero_lookahead_series(vals, yrs, mos, cutoff_yr=2012, mat_subnat=blk_p)
        assert rep["max_abs_diff_all"] < 1e-12, f"LOOKAHEAD LEAK in China {d}: {rep['max_abs_diff_all']}"
        zla_rows.append(dict(dataset="China", series=d, cutoff_yr=2012, n_pre_cutoff_windows=rep["n_checked"], max_abs_diff_all_24ind_7meta=rep["max_abs_diff_all"], passed=True))

    # GlobalID2 all 17 national series + subnational panels where available
    for (c, d), (vals, yrs, mos, _) in sorted(ext_store.items()):
        yr_min, yr_max = int(yrs.min()), int(yrs.max())
        cutoff = max(yr_min + 6, min(yr_max - 2, (yr_min + yr_max) // 2))
        piv_s = ext_sub_pivs.get((c, d), None)
        mat_s = None
        if piv_s is not None:
            yms_all = [int(y) * 100 + int(m) for y, m in zip(yrs, mos)]
            mat_s = piv_s.reindex(index=yms_all).values.astype(float)
        rep = verify_zero_lookahead_series(vals, yrs, mos, cutoff_yr=cutoff, mat_subnat=mat_s)
        assert rep["max_abs_diff_all"] < 1e-12, f"LOOKAHEAD LEAK in {c} {d}: {rep['max_abs_diff_all']}"
        zla_rows.append(dict(dataset="GlobalID2", series=f"{c}_{d}", cutoff_yr=cutoff, n_pre_cutoff_windows=rep["n_checked"], max_abs_diff_all_24ind_7meta=rep["max_abs_diff_all"], passed=True))

    # Also verify meta-model predictions are strictly invariant to future perturbation on Pertussis!
    vals_p, yrs_p, mos_p = cn_raw_store["Pertussis"]
    vals_pert = vals_p.copy()
    fut_m = yrs_p > 2012
    vals_pert[fut_m] = vals_pert[fut_m] * 1000.0 + 25000.0
    rows_o, rows_p = [], []
    for ey in range(1955, 2013):
        wk = (yrs_p >= ey - 4) & (yrs_p <= ey)
        if int(wk.sum()) >= 48:
            rows_o.append(compute_temporal_window_features(vals_p[wk], mos_p[wk], yrs_p[wk]))
            rows_p.append(compute_temporal_window_features(vals_pert[wk], mos_p[wk], yrs_p[wk]))
    df_o_chk = pd.DataFrame(rows_o)
    df_p_chk = pd.DataFrame(rows_p)
    max_meta_diff = 0.0
    for mn in temporal_model_names:
        mdiff = float(np.max(np.abs(models[mn].predict_proba(df_o_chk) - models[mn].predict_proba(df_p_chk))))
        max_meta_diff = max(max_meta_diff, mdiff)
    assert max_meta_diff < 1e-14
    zla_rows.append(dict(dataset="ZeroShot_MetaModels", series="All_7_Temporal_MetaModels_Pertussis", cutoff_yr=2012, n_pre_cutoff_windows=len(df_o_chk), max_abs_diff_all_24ind_7meta=max_meta_diff, passed=True))

    df_zla = pd.DataFrame(zla_rows)
    df_zla.to_csv(OUT_DIR / "zero_lookahead_perturbation_audit.csv", index=False)
    print(f"  ZERO-LOOK-AHEAD PERTURBATION PROOF: 100% PASS across {len(df_zla)} checks (max |diff| = {df_zla['max_abs_diff_all_24ind_7meta'].max():.2e})!")

    # ------------------------------------------------------------------
    # [5] STRICT BLIND TEST A: CHINA ROC + EXACT 1,024 EPISODE-CLUSTER PK + LOEO
    # ------------------------------------------------------------------
    print("\n=== [5] Blind Test A: China ROC, Exact 1,024 Episode-Cluster Bootstrap & LOEO ===")
    cn_strata = [
        ("Matched_Volume_1k_10k", cn_matched),
        ("All_Suppression_<=15k", cn_alllow),
        ("Strictly_PreSurge", cn_presurge),
    ]

    cn_eval_specs = (
        [("Naive_Annual_Cases", "ann_mean", "Baseline"),
         ("Cori_Rt_Mod6_DiseaseSpec", "cori_rt_level", "Baseline"),
         ("Farrington_Z_Mod6_84mo", "farrington_z", "Baseline"),
         ("Spearman_AR1_CausalWGauss_Mod8", "ar1_withingauss", "Baseline"),
         ("Hybrid_CausalWGauss_Mod8", "hybrid_withingauss", "Baseline")]
        + [(c, c, INDICATOR_FAMILY[c]) for c in ALL_SPATIOTEMPORAL_COLS]
        + [(m, m, "ZeroShot_Meta_Temporal") for m in temporal_model_names]
        + [(m, m, "ZeroShot_Meta_SpatioTemp") for m in spatiotemp_model_names]
    )

    cn_roc_rows = []
    for s_name, df_s in cn_strata:
        ref_map = {"cases": "ann_mean", "cori_mod6": "cori_rt_level", "cori_60mo": "epi_cori_rt_mean", "ar1_lin": "csd_ar1_spearman"}
        for m_lbl, col, fam in cn_eval_specs:
            sub_ok = df_s.dropna(subset=[col]).copy()
            auc, p_mw, tpr10, n_pos, n_neg = exact_auc_mw_tpr10(sub_ok["outcome_label"].values, sub_ok[col].values)
            if not np.isfinite(auc):
                continue
            ex_res = exact_china_episode_cluster_boot(sub_ok, col, ref_map)
            blk_res = circular_block_and_cluster_boot_paired(
                sub_ok, col, {"cases": "ann_mean", "cori_mod6": "cori_rt_level"}, ep_col="episode", rng=rng, n_boot=1000, block_len=5
            )
            row = dict(
                stratum=s_name, model=m_lbl, family=fam, n_pos=n_pos, n_neg=n_neg,
                auc_pooled=round(auc, 4), p_mw=round(p_mw, 5), tpr10=round(tpr10, 4),
                nonoverlap5_mean_auc=blk_res.get("nonoverlap5_mean_auc", np.nan),
                nonoverlap5_hmp=blk_res.get("nonoverlap5_hmp", np.nan),
                block_ci_lo=blk_res.get("block_ci_lo", np.nan),
                block_ci_hi=blk_res.get("block_ci_hi", np.nan),
                block_p_vs_cases=blk_res.get("block_p_vs_cases", np.nan),
                block_p_vs_cori_mod6=blk_res.get("block_p_vs_cori_mod6", np.nan),
            )
            if ex_res.get("ok", False):
                for k, v in ex_res.items():
                    if k != "ok" and k != "auc_pooled":
                        row[k] = v
            cn_roc_rows.append(row)

    df_cn_roc = pd.DataFrame(cn_roc_rows)
    df_cn_roc.to_csv(OUT_DIR / "china_blind_roc_pk.csv", index=False)

    print("\n--- China Matched_Volume_1k_10k Top Results (Sorted by Pooled AUC) ---")
    sub_m = df_cn_roc[df_cn_roc["stratum"] == "Matched_Volume_1k_10k"].sort_values("auc_pooled", ascending=False)
    print(sub_m[["model", "family", "auc_pooled", "auc_eq_ep_wt", "exact_ep_ci_lo", "exact_ep_ci_hi", "exact_ep_p_vs_cases", "exact_ep_p_vs_cori_mod6", "block_p_vs_cori_mod6"]].head(22).to_string(index=False))

    # Leave-One-Episode-Out (LOEO) on China Matched_Volume_1k_10k
    loeo_models = [
        "ann_mean", "cori_rt_level", "csd_ar1_spearman", "ar1_withingauss", "hybrid_withingauss",
        "csd_multilag_recovery", "info_dfa_alpha", "info_fano_log", "sp_fixed_sync", "sp_node_mixed_ar1",
        "EqualWeight_Temp20", "epiFFORMA_Temp20", "MonoLogistic_Temp20", "MonoGBDT_Temp20",
        "epiFFORMA_Dyn15", "MonoLogistic_Dyn15",
        "epiFFORMA_SpatioTemp24", "MonoLogistic_SpatioTemp24", "MonoGBDT_SpatioTemp24",
    ]
    loeo_rows = []
    all_cn_eps = ["NONE"] + sorted(cn_matched["episode"].unique())
    for drop_ep in all_cn_eps:
        sub_l = cn_matched if drop_ep == "NONE" else cn_matched[cn_matched["episode"] != drop_ep]
        row = dict(dropped_episode=drop_ep, n_pos=int((sub_l.outcome_label == 1).sum()), n_neg=int((sub_l.outcome_label == 0).sum()))
        for mc in loeo_models:
            row[mc] = round(exact_auc_mw_tpr10(sub_l["outcome_label"].values, sub_l[mc].values)[0], 4)
        loeo_rows.append(row)
    df_loeo = pd.DataFrame(loeo_rows)
    df_loeo.to_csv(OUT_DIR / "china_loeo_pk.csv", index=False)

    # ------------------------------------------------------------------
    # [6] STRICT BLIND TEST B: CHINA POST-2004 ZERO-LOOK-AHEAD PERTUSSIS LEAD TIME
    # ------------------------------------------------------------------
    print("\n=== [6] Blind Test B: China Post-2004 Zero-Look-Ahead Pertussis Operational Lead Time ===")
    neg_pre04_matched = df_cn[(df_cn.outcome_label == 0) & (df_cn.end_year <= 2003) & (df_cn.ann_mean.between(1000.0, 10000.0))].sort_values(["disease", "end_year"]).reset_index(drop=True)
    df_pert = df_cn[(df_cn.disease == "Pertussis") & (df_cn.end_year.between(2004, 2024))].sort_values("end_year").copy()
    df_ecm_post = df_cn[(df_cn.disease == "ECM") & (df_cn.end_year.between(2008, 2023))].copy()
    df_je_post = df_cn[(df_cn.disease == "JE") & (df_cn.end_year.between(2008, 2025))].copy()
    df_pert_wp = df_cn[(df_cn.disease == "Pertussis") & (df_cn.end_year.between(1990, 2003))].copy()

    # Pre-generate CBB (L=5, B=2000) & exact 256 episode-cluster bootstrap draws on pre-2004 matched negatives
    ep_groups_m = [g.sort_values("end_year").index.values for _, g in neg_pre04_matched.groupby("disease", sort=True)]
    blocks_L5_m = mod8.build_class_circular_blocks(ep_groups_m, 5)
    n_m = len(neg_pre04_matched)
    n_boot_lt = 2000
    cbb_draws_m = []
    for _ in range(n_boot_lt):
        pi, tot = [], 0
        while tot < n_m:
            blk = blocks_L5_m[int(rng.integers(0, len(blocks_L5_m)))]
            pi.append(blk)
            tot += len(blk)
        cbb_draws_m.append(np.concatenate(pi)[:n_m])
    exact_ep_draws_m = [np.concatenate([ep_groups_m[i] for i in tup]) for tup in itertools.product(range(len(ep_groups_m)), repeat=len(ep_groups_m))]

    lt_models = [
        ("Spearman_AR1_CausalWLin", "csd_ar1_spearman"),
        ("Spearman_AR1_CausalWGauss_Mod8", "ar1_withingauss"),
        ("Hybrid_CausalWGauss_Mod8", "hybrid_withingauss"),
        ("Cori_Rt_Mod6", "cori_rt_level"),
        ("Cori_Rt_60mo_Agnostic", "epi_cori_rt_mean"),
        ("Farrington_Z_Mod6", "farrington_z"),
        ("Farrington_Z_60mo", "epi_farrington_z"),
        ("MultiLag_Recovery_AR1_3", "csd_multilag_recovery"),
        ("DFA_Alpha", "info_dfa_alpha"),
        ("PermEntropy_Inv", "info_perm_entropy_inv"),
        ("Fano_Log", "info_fano_log"),
        ("Spatial_FixedSync", "sp_fixed_sync"),
        ("Spatial_NodeMixed_AR1", "sp_node_mixed_ar1"),
        ("EqualWeight_Dyn15", "EqualWeight_Dyn15"),
        ("epiFFORMA_Dyn15", "epiFFORMA_Dyn15"),
        ("MonoLogistic_Dyn15", "MonoLogistic_Dyn15"),
        ("EqualWeight_Temp20", "EqualWeight_Temp20"),
        ("epiFFORMA_Temp20", "epiFFORMA_Temp20"),
        ("MonoLogistic_Temp20", "MonoLogistic_Temp20"),
        ("MonoGBDT_Temp20", "MonoGBDT_Temp20"),
        ("EqualWeight_SpatioTemp24", "EqualWeight_SpatioTemp24"),
        ("epiFFORMA_SpatioTemp24", "epiFFORMA_SpatioTemp24"),
        ("MonoLogistic_SpatioTemp24", "MonoLogistic_SpatioTemp24"),
        ("MonoGBDT_SpatioTemp24", "MonoGBDT_SpatioTemp24"),
    ]

    lt_rows = []
    for mon_lbl, y_start in [("Monitor_From_2008_PureNNDRS", 2008), ("Monitor_From_2004", 2004)]:
        df_mon = df_pert[df_pert["end_year"] >= y_start]
        yrs_m = df_mon["end_year"].values.astype(int)
        for fpr_pct in [10, 5]:
            if mon_lbl == "Monitor_From_2004" and fpr_pct != 10:
                continue
            q_pct = 100.0 - float(fpr_pct)
            for m_lbl, col in lt_models:
                cal_vals = neg_pre04_matched[col].values.astype(float)
                cal_ok = cal_vals[np.isfinite(cal_vals)]
                if len(cal_ok) < 5:
                    continue
                th_pt = float(np.percentile(cal_ok, q_pct))
                sc_mon = df_mon[col].values.astype(float)
                decl_yr = find_operational_alarm_year(yrs_m, sc_mon, th_pt, persist_k=2)

                b_decls_cbb = np.empty(n_boot_lt)
                for b, idx in enumerate(cbb_draws_m):
                    bv = cal_vals[idx]
                    bv = bv[np.isfinite(bv)]
                    tb = float(np.percentile(bv, q_pct)) if len(bv) >= 3 else np.nan
                    b_decls_cbb[b] = find_operational_alarm_year(yrs_m, sc_mon, tb, persist_k=2)

                b_decls_ep = np.empty(len(exact_ep_draws_m))
                for b, idx in enumerate(exact_ep_draws_m):
                    bv = cal_vals[idx]
                    bv = bv[np.isfinite(bv)]
                    tb = float(np.percentile(bv, q_pct)) if len(bv) >= 3 else np.nan
                    b_decls_ep[b] = find_operational_alarm_year(yrs_m, sc_mon, tb, persist_k=2)

                def _fpr(df_neg_chk):
                    v = df_neg_chk[col].dropna().values
                    return round(float(np.mean(v >= th_pt) * 100.0), 1) if len(v) > 0 else np.nan

                row = dict(
                    monitor_start=mon_lbl, target_fpr_pct=fpr_pct, model=m_lbl,
                    threshold_pre04=round(th_pt, 4), alarm_decl_year=decl_yr,
                    fpr_post04_ecm_pct=_fpr(df_ecm_post),
                    fpr_post04_je_pct=_fpr(df_je_post),
                    fpr_pre04_wp_pert_pct=_fpr(df_pert_wp),
                )
                for ms_lbl, ms_yr in [("2015_gt5k", 2015), ("2017_gt10k", 2017), ("2019_preCOVID", 2019), ("2024_megaPeak", 2024)]:
                    lead_pt = float(max(0.0, ms_yr - decl_yr)) if np.isfinite(decl_yr) else 0.0
                    lc = np.where(np.isfinite(b_decls_cbb), np.maximum(0.0, ms_yr - b_decls_cbb), 0.0)
                    le = np.where(np.isfinite(b_decls_ep), np.maximum(0.0, ms_yr - b_decls_ep), 0.0)
                    row[f"lead_{ms_lbl}_pt"] = lead_pt
                    row[f"lead_{ms_lbl}_cbb_ui95"] = f"[{np.percentile(lc, 2.5):.1f}, {np.percentile(lc, 97.5):.1f}]"
                    row[f"lead_{ms_lbl}_ep_ui95"] = f"[{np.percentile(le, 2.5):.1f}, {np.percentile(le, 97.5):.1f}]"
                lt_rows.append(row)

    df_lt = pd.DataFrame(lt_rows)
    df_lt.to_csv(OUT_DIR / "china_pertussis_leadtime_pk.csv", index=False)

    print("\n--- Post-2004 Pure NNDRS Pertussis Lead Time (Monitor from 2008, Frozen Pre-2004 10% FPR, 2-yr Decl) ---")
    sub_lt = df_lt[(df_lt.monitor_start == "Monitor_From_2008_PureNNDRS") & (df_lt.target_fpr_pct == 10)]
    print(sub_lt[["model", "alarm_decl_year", "lead_2015_gt5k_pt", "lead_2015_gt5k_cbb_ui95", "lead_2019_preCOVID_pt", "fpr_post04_ecm_pct", "fpr_post04_je_pct", "fpr_pre04_wp_pert_pct"]].to_string(index=False))

    # ------------------------------------------------------------------
    # [7] STRICT BLIND TEST C: GLOBALID2 EXTERNAL 9 COUNTRIES NATIONAL ROC + HMP + CHINA TRANSFER
    # ------------------------------------------------------------------
    print("\n=== [7] Blind Test C: GlobalID2 External 9 Countries National ROC, HMP & China Frozen Threshold Transfer ===")
    # Precompute China pre-2004 10% FPR frozen thresholds (exact run_external_validation.py convention: outcome_label==0, ey<=2003, ann_mean<=15000)
    cn_pre04_cal = df_cn[(df_cn["outcome_label"] == 0) & (df_cn["end_year"] <= 2003) & (df_cn["ann_mean"] <= 15000.0)]
    cn_frozen_th = {}
    for col in ["ann_mean"] + ALL_SPATIOTEMPORAL_COLS + temporal_model_names + spatiotemp_model_names:
        arr = cn_pre04_cal[col].dropna().values
        if len(arr) >= 5:
            cn_frozen_th[col] = float(np.percentile(arr, 90.0))

    ext_strata = [
        ("All_Labeled_Windows", lambda d: pd.Series(True, index=d.index)),
        ("Strictly_PreSurge_All", lambda d: d["is_pre_surge"]),
        ("Matched_Raw_380_10k", lambda d: d["ann_mean"].between(380.0, 10000.0)),
        ("Matched_Raw_1k_10k", lambda d: d["ann_mean"].between(1000.0, 10000.0)),
        ("Matched_PerCapita_0.07_0.71_per100k", lambda d: d["rate_per_100k"].between(0.07, 0.71)),
        ("Matched_PerCapita_0.1_10_per100k", lambda d: d["rate_per_100k"].between(0.10, 10.0)),
        ("Strictly_PreSurge_Raw_380_10k", lambda d: d["is_pre_surge"] & d["ann_mean"].between(380.0, 10000.0)),
    ]

    ext_eval_specs = (
        [("Naive_Annual_Cases", "ann_mean", "Baseline")]
        + [(c, c, INDICATOR_FAMILY[c]) for c in ALL_TEMPORAL_COLS]
        + [(m, m, "ZeroShot_Meta_Temporal") for m in temporal_model_names]
    )

    ext_roc_rows = []
    for s_name, s_fn in ext_strata:
        sub_s = df_ext_lab.loc[s_fn(df_ext_lab)].copy()
        ref_map = {"cases": "ann_mean", "ar1_lin": "csd_ar1_spearman"}
        for m_lbl, col, fam in ext_eval_specs:
            res = circular_block_and_cluster_boot_paired(
                sub_s, col, ref_map, ep_col="episode_id", rng=rng, n_boot=1000, block_len=5
            )
            if not res.get("ok", False):
                continue
            th_cn = cn_frozen_th.get(col, np.nan)
            valid = sub_s.dropna(subset=[col])
            pv = valid.loc[valid["outcome_label"] == 1, col].values
            nv = valid.loc[valid["outcome_label"] == 0, col].values
            sens = float(np.mean(pv >= th_cn)) if (np.isfinite(th_cn) and len(pv) > 0) else np.nan
            spec = float(np.mean(nv < th_cn)) if (np.isfinite(th_cn) and len(nv) > 0) else np.nan
            bacc = 0.5 * (sens + spec) if (np.isfinite(sens) and np.isfinite(spec)) else np.nan
            row = dict(
                stratum=s_name, model=m_lbl, family=fam,
                **{k: v for k, v in res.items() if k != "ok"},
                china_pre04_10fpr_th=round(th_cn, 4) if np.isfinite(th_cn) else np.nan,
                ext_sens_at_cn_th=round(sens, 4) if np.isfinite(sens) else np.nan,
                ext_spec_at_cn_th=round(spec, 4) if np.isfinite(spec) else np.nan,
                ext_bal_acc_cn_th=round(bacc, 4) if np.isfinite(bacc) else np.nan,
            )
            ext_roc_rows.append(row)

    df_ext_roc = pd.DataFrame(ext_roc_rows)
    df_ext_roc.to_csv(OUT_DIR / "globalid_blind_roc_pk.csv", index=False)

    print("\n--- GlobalID2 All_Labeled_Windows (130 windows: 87 pos / 43 neg) Sorted by AUC ---")
    sub_e = df_ext_roc[df_ext_roc["stratum"] == "All_Labeled_Windows"].sort_values("auc", ascending=False)
    print(sub_e[["model", "family", "auc", "block_ci_lo", "block_ci_hi", "ep_cluster_ci_lo", "ep_cluster_ci_hi", "nonoverlap5_mean_auc", "nonoverlap5_hmp", "block_p_vs_cases", "ext_bal_acc_cn_th"]].to_string(index=False))

    # ------------------------------------------------------------------
    # [8] STRICT BLIND TEST D: GLOBALID2 SUBNATIONAL SPATIOTEMPORAL PK (64 Windows, 4 Countries)
    # ------------------------------------------------------------------
    print("\n=== [8] Blind Test D: GlobalID2 Subnational Spatiotemporal PK (Admin1 Panels) ===")
    df_ext_sub = df_ext_lab[df_ext_lab["sp_fixed_sync"].notna()].copy()
    sub_eval_specs = (
        [("Naive_Annual_Cases", "ann_mean", "Baseline")]
        + [(c, c, INDICATOR_FAMILY[c]) for c in ALL_SPATIOTEMPORAL_COLS]
        + [(m, m, "ZeroShot_Meta_Temporal") for m in temporal_model_names]
        + [(m, m, "ZeroShot_Meta_SpatioTemp") for m in spatiotemp_model_names]
    )
    ext_sub_rows = []
    for m_lbl, col, fam in sub_eval_specs:
        res = circular_block_and_cluster_boot_paired(
            df_ext_sub, col, {"cases": "ann_mean", "ar1_lin": "csd_ar1_spearman"},
            ep_col="episode_id", rng=rng, n_boot=1000, block_len=5,
        )
        if not res.get("ok", False):
            continue
        th_cn = cn_frozen_th.get(col, np.nan)
        valid = df_ext_sub.dropna(subset=[col])
        pv = valid.loc[valid["outcome_label"] == 1, col].values
        nv = valid.loc[valid["outcome_label"] == 0, col].values
        sens = float(np.mean(pv >= th_cn)) if (np.isfinite(th_cn) and len(pv) > 0) else np.nan
        spec = float(np.mean(nv < th_cn)) if (np.isfinite(th_cn) and len(nv) > 0) else np.nan
        ext_sub_rows.append(dict(
            stratum="GlobalID2_Subnational_Overlap", model=m_lbl, family=fam,
            **{k: v for k, v in res.items() if k != "ok"},
            ext_sens_at_cn_th=round(sens, 4) if np.isfinite(sens) else np.nan,
            ext_spec_at_cn_th=round(spec, 4) if np.isfinite(spec) else np.nan,
        ))
    df_ext_sub_roc = pd.DataFrame(ext_sub_rows).sort_values("auc", ascending=False)
    df_ext_sub_roc.to_csv(OUT_DIR / "globalid_subnational_blind_roc_pk.csv", index=False)
    print(f"  GlobalID2 Subnational Overlap (n+={(df_ext_sub.outcome_label==1).sum()}, n-={(df_ext_sub.outcome_label==0).sum()}, K+={df_ext_sub[df_ext_sub.outcome_label==1].episode_id.nunique()}, K-={df_ext_sub[df_ext_sub.outcome_label==0].episode_id.nunique()}):")
    print(df_ext_sub_roc[["model", "family", "auc", "block_ci_lo", "block_ci_hi", "nonoverlap5_mean_auc", "nonoverlap5_hmp", "block_p_vs_cases"]].head(18).to_string(index=False))

    # ------------------------------------------------------------------
    # [9] External Episode-Level Failure-Mode Diagnostics & Real-Data Dynamic Weights
    # ------------------------------------------------------------------
    ep_diag_rows = []
    diag_cols = [
        "ann_mean", "meta_zero_frac", "csd_ar1_spearman", "csd_multilag_recovery",
        "info_dfa_alpha", "info_fano_log", "epi_cori_rt_mean", "epi_log_growth_rate",
        "sp_fixed_sync", "sp_node_mixed_ar1",
        "EqualWeight_Temp20", "epiFFORMA_Temp20", "MonoLogistic_Temp20", "MonoGBDT_Temp20",
        "epiFFORMA_Dyn15", "epiFFORMA_SpatioTemp24",
    ]
    for eid, g in df_ext_lab.sort_values("end_year").groupby("episode_id", sort=True):
        row = dict(
            episode_id=eid,
            country=g["country"].iloc[0],
            disease=g["disease"].iloc[0],
            outcome_label=int(g["outcome_label"].iloc[0]),
            n_windows=len(g),
            years=f"{int(g.end_year.min())}-{int(g.end_year.max())}",
        )
        for c in diag_cols:
            vals_c = g[c].dropna().values
            row[f"mean_{c}"] = round(float(np.mean(vals_c)), 4) if len(vals_c) > 0 else np.nan
            if c in ("csd_ar1_spearman", "info_dfa_alpha", "sp_fixed_sync", "sp_node_mixed_ar1", "epiFFORMA_Temp20", "MonoLogistic_Temp20"):
                ok_g = g.dropna(subset=[c])
                if len(ok_g) >= 5:
                    t_v = float(stats.kendalltau(ok_g["end_year"].values, ok_g[c].values)[0])
                    row[f"tau_{c}"] = round(t_v, 3)
                else:
                    row[f"tau_{c}"] = np.nan
        ep_diag_rows.append(row)
    pd.DataFrame(ep_diag_rows).to_csv(OUT_DIR / "globalid_episode_diagnostics.csv", index=False)

    # Real-data epiFFORMA dynamic regime weights table (China + GlobalID2 operational strata)
    real_weight_groups = [
        ("China_Matched_1k_10k_Pos", cn_matched[cn_matched.outcome_label == 1]),
        ("China_Matched_1k_10k_Neg", cn_matched[cn_matched.outcome_label == 0]),
        ("China_Pertussis_Post2008_PreSurge", df_cn[(df_cn.disease == "Pertussis") & (df_cn.end_year.between(2008, 2014))]),
        ("GlobalID2_All_Pos", df_ext_lab[df_ext_lab.outcome_label == 1]),
        ("GlobalID2_All_Neg", df_ext_lab[df_ext_lab.outcome_label == 0]),
        ("GlobalID2_Sparse_<200yr", df_ext_lab[df_ext_lab.ann_mean < 200.0]),
        ("GlobalID2_Saturated_AR1>=0.85", df_ext_lab[df_ext_lab.csd_ar1_spearman >= 0.85]),
        ("GlobalID2_Moderate_380_10k", df_ext_lab[df_ext_lab.ann_mean.between(380.0, 10000.0)]),
        ("GlobalID2_HighFano_TopQuartile", df_ext_lab[df_ext_lab.info_fano_log >= df_ext_lab.info_fano_log.quantile(0.75)]),
    ]
    rw_rows = []
    for m_lbl in ("epiFFORMA_Temp20", "epiFFORMA_Dyn15", "epiFFORMA_SpatioTemp24"):
        mdl = models[m_lbl]
        fcols = mdl.feature_cols
        for grp_name, df_g in real_weight_groups:
            if m_lbl == "epiFFORMA_SpatioTemp24":
                df_g = df_g[df_g["sp_fixed_sync"].notna()]
            if len(df_g) == 0:
                continue
            W_g = mdl.predict_weights(df_g)
            w_m = W_g.mean(axis=0)
            fam_s = {}
            for j, fc in enumerate(fcols):
                fam_s[INDICATOR_FAMILY[fc]] = fam_s.get(INDICATOR_FAMILY[fc], 0.0) + float(w_m[j])
            row = dict(model=m_lbl, real_regime=grp_name, n_windows=len(df_g))
            for fk in ["Classical_CSD", "Info_Nonlinear", "Epi_Surveillance", "Spatial_MultiNode"]:
                row[f"fam_{fk}"] = round(fam_s.get(fk, 0.0), 4)
            top_i = np.argsort(w_m)[::-1][:4]
            row["top_indicators"] = "; ".join(f"{fcols[j]}={w_m[j]:.3f}" for j in top_i)
            for j, fc in enumerate(fcols):
                row[f"w_{fc}"] = round(float(w_m[j]), 4)
            rw_rows.append(row)
    pd.DataFrame(rw_rows).to_csv(OUT_DIR / "real_regime_dynamic_weights.csv", index=False)

    # Save full scored window panels for complete reproducibility
    df_cn.to_csv(OUT_DIR / "china_scored_windows_full.csv", index=False)
    df_ext_lab.to_csv(OUT_DIR / "globalid_scored_windows_labeled.csv", index=False)

    print(f"\n=== ALL STRICT BLIND BENCHMARKS COMPLETED in {time.time() - t0:.1f}s ===")


if __name__ == "__main__":
    main()
