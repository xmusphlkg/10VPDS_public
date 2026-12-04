"""
High-Precision IAAFT Reconciliation Check (n_surr = 2,000, MC SE ~ 0.005 at P=0.05)
Resolves the 500-surrogate RNG-seed flip between Module 2 (Diphtheria reddening P=0.0539)
and Module 8 (P=0.0439) across all 10 episodes, plus Holm/BH-FDR adjusted P-values.

Output: audit_b4_iaaft_2000_reconciliation.csv
"""

from __future__ import annotations

import importlib.util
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
OUT_DIR = ROOT / "critical_transitions/nature_comms_submission/revision/stats_audit"

sys.path.insert(0, str(ROOT / "critical_transitions/scripts"))
spec8 = importlib.util.spec_from_file_location("mod8", str(ROOT / "critical_transitions/scripts/08_temporal_rigor_verification.py"))
mod8 = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(mod8)

spec_b = importlib.util.spec_from_file_location("modb", str(OUT_DIR / "02_multiple_testing_audit.py"))
modb = importlib.util.module_from_spec(spec_b)
spec_b.loader.exec_module(modb)


def run_check():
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

    resid_store = {}
    for d in mod8.SIX_PATHOGENS:
        sub = df_nat[df_nat.disease == d].sort_values(["year", "month"]).reset_index(drop=True)
        vals = sub["cases_strict"].values.astype(float)
        yrs = sub["year"].values.astype(int)
        mos = sub["month"].values.astype(int)
        resid_store[d] = (mod8.detrend_original_twosided(np.log1p(vals), mos, yrs, sigma_mo=18.0), yrs)

    rng = np.random.default_rng(20262000)
    n_surr = 2000
    rows = []
    for elbl, d, y0, y1, cat in mod8.EPISODES:
        r_all, yrs = resid_store[d]
        sub_mask = (yrs >= y0 - 4) & (yrs <= y1)
        r_sub, y_sub = r_all[sub_mask], yrs[sub_mask]
        end_years = np.arange(y0, y1 + 1)
        window_slices, ey_valid = [], []
        for ey in end_years:
            wk = np.where((y_sub >= ey - 4) & (y_sub <= ey))[0]
            if len(wk) >= 48:
                window_slices.append(wk)
                ey_valid.append(ey)
        ey_valid = np.array(ey_valid, dtype=int)
        ar1_obs = np.array([mod8.fast_spearman_ar1(r_sub[sl]) for sl in window_slices])
        red_obs = np.array([mod8.spectral_reddening(r_sub[sl]) for sl in window_slices])
        tau_a = float(stats.kendalltau(ey_valid, ar1_obs)[0])
        tau_r = float(stats.kendalltau(ey_valid, red_obs)[0])

        x_c = r_sub - np.mean(r_sub)
        x_sorted = np.sort(x_c)
        target_amp = np.abs(np.fft.rfft(x_c))
        amp_norm = float(np.linalg.norm(target_amp) + 1e-12)

        null_a = np.empty(n_surr)
        null_r = np.empty(n_surr)
        for s in range(n_surr):
            s_ia, _, _, _ = mod8.generate_iaaft_surrogate(x_c, x_sorted, target_amp, amp_norm, rng, max_iter=200)
            null_a[s], null_r[s] = mod8.compute_window_taus_on_series(s_ia, window_slices, ey_valid)

        for m_lbl, obs_t, nl in [("ar1_spearman", tau_a, null_a), ("reddening", tau_r, null_r)]:
            p2 = float((np.sum(np.abs(nl) >= abs(obs_t)) + 1.0) / (n_surr + 1.0))
            mc_se = float(np.sqrt(p2 * (1.0 - p2) / n_surr))
            rows.append(dict(
                episode=elbl,
                disease=d,
                years=f"{y0}-{y1}",
                metric=m_lbl,
                obs_tau=round(obs_t, 4),
                p_iaaft_2000=round(p2, 4),
                mc_se_2000=round(mc_se, 4),
                n_surr=n_surr,
            ))

    df = pd.DataFrame(rows)
    df["q_bh_all20"] = np.round(modb.bh_fdr_adjust(df["p_iaaft_2000"].values), 4)
    df["p_holm_all20"] = np.round(modb.holm_adjust(df["p_iaaft_2000"].values), 4)
    df.to_csv(OUT_DIR / "audit_b4_iaaft_2000_reconciliation.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_check()
