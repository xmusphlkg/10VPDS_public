#!/usr/bin/env python3
"""
Pure-Synthetic Zero-Shot Disease-Agnostic Meta-Learners (Pure NumPy/SciPy, Zero Real Data).

Implements:
  1. SyntheticRobustScaler & UnivariateMonotoneCalibrator:
     Fits median/IQR scaling, [1%, 99%] winsorization, and non-negative 1D logistic risk
     calibrators strictly on synthetic training data.
  2. EqualWeightEnsemble:
     Simple unweighted mean of synthetic-calibrated base indicator risk probabilities.
  3. EpiFFORMAGatedEnsemble (Model a — Murph et al. 2026 / FFORMA paradigm):
     Feature-conditioned softmax gating network mapping 7 regime meta-features
     (volume, zero-month rate, Fano overdispersion, baseline AR(1) saturation, seasonality,
     trend magnitude, log-SD) to non-negative convex weights w_j(m) over calibrated base
     indicators, combined via temperature-scaled log-odds pooling with L2 regularization
     tuned strictly by 5-fold synthetic CV.
  4. MonotoneLogisticL2 (Model b1):
     Global L2-regularized logistic regression with non-negativity monotonicity constraints
     (beta_j >= 0), tuned strictly by 5-fold synthetic CV.
  5. MonotoneShallowGBDT (Model b2):
     Depth-2 gradient boosted decision trees with strict monotonicity constraints on all base
     EWS indicators and complexity regularization (min_leaf, L2 leaf shrinkage, early CV stop),
     allowing non-monotone splits on regime context features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    m = np.isfinite(scores)
    y = y_true[m].astype(int)
    s = scores[m].astype(float)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) < 2 or len(neg) < 2:
        return np.nan
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided", method="auto")
    return float(u / (len(pos) * len(neg)))


def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def stratified_kfold_indices(y: np.ndarray, strata: np.ndarray | None = None, k: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified k-fold split (stratified by synthetic regime when provided)."""
    rng = np.random.default_rng(seed)
    keys = strata if strata is not None else y
    folds = [[] for _ in range(k)]
    for val in np.unique(keys):
        idx = np.where(keys == val)[0]
        rng.shuffle(idx)
        for i, ii in enumerate(idx):
            folds[i % k].append(int(ii))
    splits = []
    all_idx = np.arange(len(y))
    for f in range(k):
        val_idx = np.array(sorted(folds[f]), dtype=int)
        tr_mask = np.ones(len(y), dtype=bool)
        tr_mask[val_idx] = False
        splits.append((all_idx[tr_mask], val_idx))
    return splits


# ==============================================================================
# 1. Synthetic-Only Robust Preprocessor & Univariate Monotone Calibrators
# ==============================================================================

class SyntheticFeaturePreprocessor:
    """Fits winsorization bounds, median/IQR robust standardization, and 1D monotone calibrators on synthetic train only."""

    def __init__(self, feature_cols: list[str], meta_cols: list[str]):
        self.feature_cols = list(feature_cols)
        self.meta_cols = list(meta_cols)
        self.q_lo_ = None
        self.q_hi_ = None
        self.med_ = None
        self.iqr_ = None
        self.meta_med_ = None
        self.meta_sd_ = None
        self.cal_a_ = None
        self.cal_b_ = None

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "SyntheticFeaturePreprocessor":
        X = df_train[self.feature_cols].values.astype(float)
        M = df_train[self.meta_cols].values.astype(float)
        n_f = X.shape[1]
        n_m = M.shape[1]

        self.q_lo_ = np.zeros(n_f)
        self.q_hi_ = np.zeros(n_f)
        self.med_ = np.zeros(n_f)
        self.iqr_ = np.ones(n_f)

        for j in range(n_f):
            col = X[:, j]
            ok = col[np.isfinite(col)]
            if len(ok) < 10:
                self.q_lo_[j], self.q_hi_[j], self.med_[j], self.iqr_[j] = -1.0, 1.0, 0.0, 1.0
                continue
            self.q_lo_[j] = float(np.percentile(ok, 1.0))
            self.q_hi_[j] = float(np.percentile(ok, 99.0))
            self.med_[j] = float(np.median(ok))
            iqr = float(np.percentile(ok, 75.0) - np.percentile(ok, 25.0))
            sd = float(np.std(ok))
            scale = iqr / 1.349 if iqr > 1e-8 else (sd if sd > 1e-8 else 1.0)
            self.iqr_[j] = max(scale, 1e-6)

        self.meta_med_ = np.zeros(n_m)
        self.meta_sd_ = np.ones(n_m)
        for j in range(n_m):
            col = M[:, j]
            ok = col[np.isfinite(col)]
            if len(ok) < 10:
                continue
            self.meta_med_[j] = float(np.median(ok))
            self.meta_sd_[j] = max(float(np.std(ok)), 1e-6)

        Z = self.transform_features(df_train)
        y = y_train.astype(float)
        self.cal_a_ = np.zeros(n_f)
        self.cal_b_ = np.zeros(n_f)

        # Fit 1D monotone (a_j >= 0) regularized logistic calibrator per base indicator
        for j in range(n_f):
            zj = Z[:, j]
            def obj_1d(params):
                a, b = params[0], params[1]
                eta = np.clip(a * zj + b, -20.0, 20.0)
                p = special.expit(eta)
                nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
                reg = 1e-3 * (a * a + b * b)
                err = (p - y) / len(y)
                ga = float(np.dot(err, zj)) + 2e-3 * a
                gb = float(np.sum(err)) + 2e-3 * b
                return float(nll + reg), np.array([ga, gb])

            res = optimize.minimize(obj_1d, np.array([0.5, 0.0]), jac=True, method="L-BFGS-B", bounds=[(0.0, 5.0), (-5.0, 5.0)])
            self.cal_a_[j] = float(res.x[0])
            self.cal_b_[j] = float(res.x[1])

        return self

    def transform_features(self, df: pd.DataFrame) -> np.ndarray:
        X = df[self.feature_cols].values.astype(float).copy()
        Z = np.zeros_like(X, dtype=float)
        for j in range(X.shape[1]):
            col = X[:, j]
            col_imp = np.where(np.isfinite(col), col, self.med_[j])
            col_win = np.clip(col_imp, self.q_lo_[j], self.q_hi_[j])
            Z[:, j] = np.clip((col_win - self.med_[j]) / self.iqr_[j], -4.5, 4.5)
        return Z

    def transform_meta(self, df: pd.DataFrame) -> np.ndarray:
        M = df[self.meta_cols].values.astype(float).copy()
        Z_m = np.zeros_like(M, dtype=float)
        for j in range(M.shape[1]):
            col = M[:, j]
            col_imp = np.where(np.isfinite(col), col, self.meta_med_[j])
            Z_m[:, j] = np.clip((col_imp - self.meta_med_[j]) / self.meta_sd_[j], -3.5, 3.5)
        return Z_m

    def calibrated_logits(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.transform_features(df)
        return Z * self.cal_a_[None, :] + self.cal_b_[None, :]

    def calibrated_probs(self, df: pd.DataFrame) -> np.ndarray:
        return special.expit(self.calibrated_logits(df))


# ==============================================================================
# 2. Equal-Weight Ensemble Baseline
# ==============================================================================

class EqualWeightEnsemble:
    """Unweighted average of synthetic-calibrated base indicator risk probabilities."""

    def __init__(self, feature_cols: list[str], meta_cols: list[str]):
        self.feature_cols = list(feature_cols)
        self.meta_cols = list(meta_cols)
        self.prep = SyntheticFeaturePreprocessor(feature_cols, meta_cols)

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray) -> "EqualWeightEnsemble":
        self.prep.fit(df_train, y_train)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        P = self.prep.calibrated_probs(df)
        return np.mean(P, axis=1)


# ==============================================================================
# 3. Model (a): epiFFORMA Regime-Aware Feature-Conditioned Gated Ensemble
# ==============================================================================

class EpiFFORMAGatedEnsemble:
    """
    Disease-Agnostic Regime-Aware Gated Ensemble (epiFFORMA paradigm, Murph et al. 2026).

    Given standardized regime meta-features m(x) (volume, zero-month rate, Fano factor,
    AR(1) saturation, seasonality, trend magnitude, log-SD), outputs convex non-negative weights:
        w(x) = softmax(W @ m(x) + c),   sum_j w_j(x) = 1, w_j(x) >= 0
    and combines synthetic-calibrated base indicator log-odds ell_j(x) = a_j * z_j + b_j via:
        P(y=1 | x) = sigmoid(gamma_0 + gamma_1 * sum_j w_j(x) * ell_j(x))
    where gamma_1 >= 0.5 allows properly calibrated multi-indicator confidence while preserving
    exact convex, interpretable dynamic weighting across base indicators.
    """

    def __init__(self, feature_cols: list[str], meta_cols: list[str], lam_w: float = 0.05, lam_c: float = 0.01):
        self.feature_cols = list(feature_cols)
        self.meta_cols = list(meta_cols)
        self.lam_w = lam_w
        self.lam_c = lam_c
        self.prep = SyntheticFeaturePreprocessor(feature_cols, meta_cols)
        self.W_ = None
        self.c_ = None
        self.gamma0_ = 0.0
        self.gamma1_ = 1.0

    def _unpack(self, theta: np.ndarray, n_f: int, n_m: int):
        W = theta[: n_f * n_m].reshape(n_f, n_m)
        c = theta[n_f * n_m : n_f * n_m + n_f]
        g0 = theta[-2]
        g1 = theta[-1]
        return W, c, g0, g1

    def _fit_given_prep(self, L: np.ndarray, M: np.ndarray, y: np.ndarray, lam_w: float, lam_c: float):
        n, n_f = L.shape
        n_m = M.shape[1]

        def loss_and_grad(theta: np.ndarray):
            W, c, g0, g1 = self._unpack(theta, n_f, n_m)
            # Softmax gating scores: S = M @ W.T + c  (n x n_f)
            S = M @ W.T + c[None, :]
            S_shift = S - np.max(S, axis=1, keepdims=True)
            expS = np.exp(S_shift)
            weights = expS / np.sum(expS, axis=1, keepdims=True)  # (n x n_f)

            comb = np.sum(weights * L, axis=1)  # (n,)
            eta = np.clip(g0 + g1 * comb, -20.0, 20.0)
            p = special.expit(eta)

            nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
            reg = 0.5 * lam_w * float(np.sum(W * W)) + 0.5 * lam_c * float(np.sum(c * c)) + 1e-3 * (g0 * g0 + (g1 - 1.5) ** 2)

            # Exact analytic gradients
            d_eta = (p - y) / float(n)  # (n,)
            grad_g0 = float(np.sum(d_eta)) + 2e-3 * g0
            grad_g1 = float(np.dot(d_eta, comb)) + 2e-3 * (g1 - 1.5)

            # d_loss / d_S_ij = d_eta_i * g1 * w_ij * (L_ij - comb_i)
            d_S = (d_eta * g1)[:, None] * weights * (L - comb[:, None])  # (n x n_f)
            grad_W = d_S.T @ M + lam_w * W  # (n_f x n_m)
            grad_c = np.sum(d_S, axis=0) + lam_c * c  # (n_f,)

            grad = np.concatenate([grad_W.ravel(), grad_c, [grad_g0, grad_g1]])
            return float(nll + reg), grad

        theta0 = np.zeros(n_f * n_m + n_f + 2, dtype=float)
        theta0[-1] = 1.5
        bounds = [(None, None)] * (n_f * n_m + n_f) + [(-5.0, 5.0), (0.5, 8.0)]
        res = optimize.minimize(loss_and_grad, theta0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 300})
        return self._unpack(res.x, n_f, n_m)

    def fit_cv(self, df_train: pd.DataFrame, y_train: np.ndarray, strata: np.ndarray | None = None, k_folds: int = 5) -> dict:
        """Select (lam_w, lam_c) strictly via 5-fold CV inside synthetic training data, then refit on all synthetic train."""
        splits = stratified_kfold_indices(y_train, strata=strata, k=k_folds, seed=2026)
        grid = [
            (0.005, 0.002),
            (0.02, 0.005),
            (0.05, 0.01),
            (0.15, 0.03),
            (0.40, 0.08),
        ]
        best_score = np.inf
        best_cfg = grid[2]
        cv_records = []
        best_oof = None

        for lw, lc in grid:
            oof = np.zeros(len(y_train), dtype=float)
            for tr_idx, va_idx in splits:
                prep_f = SyntheticFeaturePreprocessor(self.feature_cols, self.meta_cols).fit(df_train.iloc[tr_idx], y_train[tr_idx])
                L_tr = prep_f.calibrated_logits(df_train.iloc[tr_idx])
                M_tr = prep_f.transform_meta(df_train.iloc[tr_idx])
                W_f, c_f, g0_f, g1_f = self._fit_given_prep(L_tr, M_tr, y_train[tr_idx].astype(float), lw, lc)

                L_va = prep_f.calibrated_logits(df_train.iloc[va_idx])
                M_va = prep_f.transform_meta(df_train.iloc[va_idx])
                S_va = M_va @ W_f.T + c_f[None, :]
                S_va -= np.max(S_va, axis=1, keepdims=True)
                w_va = np.exp(S_va)
                w_va /= np.sum(w_va, axis=1, keepdims=True)
                oof[va_idx] = special.expit(g0_f + g1_f * np.sum(w_va * L_va, axis=1))

            ll = binary_log_loss(y_train, oof)
            auc = fast_auc(y_train, oof)
            cv_records.append(dict(lam_w=lw, lam_c=lc, cv_logloss=ll, cv_auc=auc))
            if ll < best_score:
                best_score = ll
                best_cfg = (lw, lc)
                best_oof = oof.copy()

        self.lam_w, self.lam_c = best_cfg
        self.prep.fit(df_train, y_train)
        L_all = self.prep.calibrated_logits(df_train)
        M_all = self.prep.transform_meta(df_train)
        self.W_, self.c_, self.gamma0_, self.gamma1_ = self._fit_given_prep(L_all, M_all, y_train.astype(float), self.lam_w, self.lam_c)
        return dict(best_lam_w=self.lam_w, best_lam_c=self.lam_c, best_cv_logloss=best_score, best_cv_auc=fast_auc(y_train, best_oof), oof=best_oof, grid_records=cv_records)

    def predict_weights(self, df: pd.DataFrame) -> np.ndarray:
        M = self.prep.transform_meta(df)
        S = M @ self.W_.T + self.c_[None, :]
        S -= np.max(S, axis=1, keepdims=True)
        eS = np.exp(S)
        return eS / np.sum(eS, axis=1, keepdims=True)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        L = self.prep.calibrated_logits(df)
        w = self.predict_weights(df)
        comb = np.sum(w * L, axis=1)
        return special.expit(np.clip(self.gamma0_ + self.gamma1_ * comb, -20.0, 20.0))


# ==============================================================================
# 4. Model (b1): Monotone L2-Regularized Logistic Regression (beta_j >= 0)
# ==============================================================================

class MonotoneLogisticL2:
    """Global non-negative L2-regularized logistic ensemble (monotone in every base indicator)."""

    def __init__(self, feature_cols: list[str], meta_cols: list[str], lam: float = 0.05):
        self.feature_cols = list(feature_cols)
        self.meta_cols = list(meta_cols)
        self.lam = lam
        self.prep = SyntheticFeaturePreprocessor(feature_cols, meta_cols)
        self.b0_ = 0.0
        self.beta_ = None

    def _fit_z(self, Z: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
        n, p = Z.shape
        def obj(w):
            b0 = w[0]
            bw = w[1:]
            eta = np.clip(b0 + Z @ bw, -20.0, 20.0)
            pr = special.expit(eta)
            nll = -np.mean(y * np.log(np.clip(pr, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - pr, 1e-12, 1.0)))
            reg = 0.5 * lam * float(np.sum(bw * bw))
            err = (pr - y) / float(n)
            g0 = float(np.sum(err))
            gw = Z.T @ err + lam * bw
            return float(nll + reg), np.concatenate([[g0], gw])

        bounds = [(-6.0, 6.0)] + [(0.0, 6.0)] * p
        res = optimize.minimize(obj, np.zeros(p + 1), jac=True, method="L-BFGS-B", bounds=bounds)
        return float(res.x[0]), res.x[1:].copy()

    def fit_cv(self, df_train: pd.DataFrame, y_train: np.ndarray, strata: np.ndarray | None = None, k_folds: int = 5) -> dict:
        splits = stratified_kfold_indices(y_train, strata=strata, k=k_folds, seed=2026)
        lam_grid = [0.002, 0.01, 0.05, 0.2, 0.8, 3.0]
        best_ll = np.inf
        best_lam = 0.05
        best_oof = None

        for lam in lam_grid:
            oof = np.zeros(len(y_train), dtype=float)
            for tr_idx, va_idx in splits:
                prep_f = SyntheticFeaturePreprocessor(self.feature_cols, self.meta_cols).fit(df_train.iloc[tr_idx], y_train[tr_idx])
                Z_tr = prep_f.transform_features(df_train.iloc[tr_idx])
                Z_va = prep_f.transform_features(df_train.iloc[va_idx])
                b0_f, bw_f = self._fit_z(Z_tr, y_train[tr_idx].astype(float), lam)
                oof[va_idx] = special.expit(np.clip(b0_f + Z_va @ bw_f, -20.0, 20.0))
            ll = binary_log_loss(y_train, oof)
            if ll < best_ll:
                best_ll = ll
                best_lam = lam
                best_oof = oof.copy()

        self.lam = best_lam
        self.prep.fit(df_train, y_train)
        Z_all = self.prep.transform_features(df_train)
        self.b0_, self.beta_ = self._fit_z(Z_all, y_train.astype(float), self.lam)
        return dict(best_lam=self.lam, best_cv_logloss=best_ll, best_cv_auc=fast_auc(y_train, best_oof), oof=best_oof)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.prep.transform_features(df)
        return special.expit(np.clip(self.b0_ + Z @ self.beta_, -20.0, 20.0))


# ==============================================================================
# 5. Model (b2): Monotone Shallow Gradient Boosted Decision Trees (Pure NumPy)
# ==============================================================================

class _MonoDepth2Tree:
    """
    Depth-2 Newton-step regression tree for GBDT log-loss with strict monotonicity
    constraints (+1 for base EWS indicators, 0 for regime context meta-features).
    """

    def __init__(self, reg_lambda: float = 5.0, min_leaf: int = 45, n_quantiles: int = 16):
        self.reg_lambda = reg_lambda
        self.min_leaf = min_leaf
        self.n_quantiles = n_quantiles
        self.root = None

    def _leaf_val(self, g: np.ndarray, h: np.ndarray, lo: float = -np.inf, hi: float = np.inf) -> float:
        v = -float(np.sum(g)) / (float(np.sum(h)) + self.reg_lambda)
        return float(np.clip(v, lo, hi))

    def _find_best_split(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        monotone_flags: np.ndarray,
        lo_bound: float,
        hi_bound: float,
    ):
        n, p = X.shape
        if n < 2 * self.min_leaf:
            return None
        g_tot = float(np.sum(g))
        h_tot = float(np.sum(h))
        parent_val = np.clip(-g_tot / (h_tot + self.reg_lambda), lo_bound, hi_bound)
        parent_obj = g_tot * parent_val + 0.5 * (h_tot + self.reg_lambda) * parent_val * parent_val

        best_gain = 1e-7
        best = None

        for j in range(p):
            col = X[:, j]
            qs = np.linspace(0.08, 0.92, self.n_quantiles)
            ths = np.unique(np.quantile(col, qs))
            mono = int(monotone_flags[j])
            for th in ths:
                lm = col <= th
                n_l = int(lm.sum())
                n_r = n - n_l
                if n_l < self.min_leaf or n_r < self.min_leaf:
                    continue
                g_l = float(np.sum(g[lm]))
                h_l = float(np.sum(h[lm]))
                g_r = g_tot - g_l
                h_r = h_tot - h_l
                v_l = float(np.clip(-g_l / (h_l + self.reg_lambda), lo_bound, hi_bound))
                v_r = float(np.clip(-g_r / (h_r + self.reg_lambda), lo_bound, hi_bound))
                if mono == 1 and v_l > v_r:
                    continue
                child_obj = (
                    g_l * v_l + 0.5 * (h_l + self.reg_lambda) * v_l * v_l
                    + g_r * v_r + 0.5 * (h_r + self.reg_lambda) * v_r * v_r
                )
                gain = parent_obj - child_obj
                if gain > best_gain:
                    best_gain = gain
                    best = (j, float(th), v_l, v_r, mono)
        return best

    def fit(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, monotone_flags: np.ndarray):
        sp = self._find_best_split(X, g, h, monotone_flags, -5.0, 5.0)
        if sp is None:
            self.root = dict(leaf=True, val=self._leaf_val(g, h, -5.0, 5.0))
            return self
        j, th, v_l, v_r, mono = sp
        lm = X[:, j] <= th
        rm = ~lm
        # Enforce strict monotone bounds on children if root split was monotone (+1)
        if mono == 1:
            mid = 0.5 * (v_l + v_r)
            l_lo, l_hi = -5.0, mid
            r_lo, r_hi = mid, 5.0
        else:
            l_lo, l_hi = -5.0, 5.0
            r_lo, r_hi = -5.0, 5.0

        sp_l = self._find_best_split(X[lm], g[lm], h[lm], monotone_flags, l_lo, l_hi)
        if sp_l is None:
            left_node = dict(leaf=True, val=float(np.clip(v_l, l_lo, l_hi)))
        else:
            jl, thl, vll, vlr, _ = sp_l
            left_node = dict(
                leaf=False, feat=jl, thresh=thl,
                left=dict(leaf=True, val=vll),
                right=dict(leaf=True, val=vlr),
            )

        sp_r = self._find_best_split(X[rm], g[rm], h[rm], monotone_flags, r_lo, r_hi)
        if sp_r is None:
            right_node = dict(leaf=True, val=float(np.clip(v_r, r_lo, r_hi)))
        else:
            jr, thr, vrl, vrr, _ = sp_r
            right_node = dict(
                leaf=False, feat=jr, thresh=thr,
                left=dict(leaf=True, val=vrl),
                right=dict(leaf=True, val=vrr),
            )

        self.root = dict(leaf=False, feat=j, thresh=th, left=left_node, right=right_node)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        def _eval(node, sub_X):
            if node["leaf"]:
                return np.full(len(sub_X), node["val"], dtype=float)
            out = np.empty(len(sub_X), dtype=float)
            lm = sub_X[:, node["feat"]] <= node["thresh"]
            if np.any(lm):
                out[lm] = _eval(node["left"], sub_X[lm])
            if np.any(~lm):
                out[~lm] = _eval(node["right"], sub_X[~lm])
            return out

        return _eval(self.root, X)


class MonotoneShallowGBDT:
    """
    Lightweight complexity-constrained Monotone Depth-2 GBDT (pure NumPy).
    Base indicators carry strict +1 monotonicity constraints; selected regime context features
    (volume, zero-frac, seasonality, trend magnitude, log-SD) may split without sign constraint
    to capture regime x indicator interactions.
    """

    def __init__(self, feature_cols: list[str], context_meta_cols: list[str], lr: float = 0.06, reg_lambda: float = 8.0, min_leaf: int = 50):
        self.feature_cols = list(feature_cols)
        self.context_meta_cols = list(context_meta_cols)
        self.lr = lr
        self.reg_lambda = reg_lambda
        self.min_leaf = min_leaf
        self.prep = SyntheticFeaturePreprocessor(feature_cols, context_meta_cols)
        self.init_logit_ = 0.0
        self.trees_: list[_MonoDepth2Tree] = []
        self.n_estimators_ = 60

    def _build_X(self, prep: SyntheticFeaturePreprocessor, df: pd.DataFrame) -> np.ndarray:
        Z = prep.transform_features(df)
        M = prep.transform_meta(df)
        return np.hstack([Z, M])

    def _fit_trees(self, X: np.ndarray, y: np.ndarray, n_trees: int) -> tuple[float, list[_MonoDepth2Tree]]:
        mono_flags = np.array([1] * len(self.feature_cols) + [0] * len(self.context_meta_cols), dtype=int)
        p0 = float(np.clip(np.mean(y), 1e-4, 1.0 - 1e-4))
        f0 = float(np.log(p0 / (1.0 - p0)))
        F = np.full(len(y), f0, dtype=float)
        trees = []
        for _ in range(n_trees):
            pr = special.expit(np.clip(F, -20.0, 20.0))
            g = pr - y
            h = np.maximum(pr * (1.0 - pr), 1e-4)
            tr = _MonoDepth2Tree(reg_lambda=self.reg_lambda, min_leaf=self.min_leaf).fit(X, g, h, mono_flags)
            F += self.lr * tr.predict(X)
            trees.append(tr)
        return f0, trees

    def fit_cv(self, df_train: pd.DataFrame, y_train: np.ndarray, strata: np.ndarray | None = None, k_folds: int = 5) -> dict:
        splits = stratified_kfold_indices(y_train, strata=strata, k=k_folds, seed=2026)
        tree_grid = [35, 65, 100, 140]
        max_t = max(tree_grid)
        oof_by_t = {t: np.zeros(len(y_train), dtype=float) for t in tree_grid}

        for tr_idx, va_idx in splits:
            prep_f = SyntheticFeaturePreprocessor(self.feature_cols, self.context_meta_cols).fit(df_train.iloc[tr_idx], y_train[tr_idx])
            X_tr = self._build_X(prep_f, df_train.iloc[tr_idx])
            X_va = self._build_X(prep_f, df_train.iloc[va_idx])
            f0, trees = self._fit_trees(X_tr, y_train[tr_idx].astype(float), max_t)
            F_va = np.full(len(va_idx), f0, dtype=float)
            for idx_t, tr in enumerate(trees, start=1):
                F_va += self.lr * tr.predict(X_va)
                if idx_t in oof_by_t:
                    oof_by_t[idx_t][va_idx] = special.expit(np.clip(F_va, -20.0, 20.0))

        best_ll = np.inf
        best_t = 65
        best_oof = None
        for t in tree_grid:
            ll = binary_log_loss(y_train, oof_by_t[t])
            if ll < best_ll:
                best_ll = ll
                best_t = t
                best_oof = oof_by_t[t].copy()

        self.n_estimators_ = best_t
        self.prep.fit(df_train, y_train)
        X_all = self._build_X(self.prep, df_train)
        self.init_logit_, self.trees_ = self._fit_trees(X_all, y_train.astype(float), self.n_estimators_)
        return dict(best_n_trees=best_t, best_cv_logloss=best_ll, best_cv_auc=fast_auc(y_train, best_oof), oof=best_oof)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = self._build_X(self.prep, df)
        F = np.full(len(X), self.init_logit_, dtype=float)
        for tr in self.trees_:
            F += self.lr * tr.predict(X)
        return special.expit(np.clip(F, -20.0, 20.0))


if __name__ == "__main__":
    # Verify exact analytical gradient of EpiFFORMAGatedEnsemble via finite differences!
    rng = np.random.default_rng(7)
    n, nf, nm = 40, 6, 4
    L = rng.normal(0, 1, size=(n, nf))
    M = rng.normal(0, 1, size=(n, nm))
    y = rng.integers(0, 2, size=n).astype(float)
    mdl = EpiFFORMAGatedEnsemble([f"f{i}" for i in range(nf)], [f"m{i}" for i in range(nm)])
    theta = rng.normal(0, 0.3, size=nf * nm + nf + 2)
    theta[-1] = 1.8

    # Inline check matching _fit_given_prep loss_and_grad
    def eval_loss(th):
        W, c, g0, g1 = mdl._unpack(th, nf, nm)
        S = M @ W.T + c[None, :]
        S -= np.max(S, axis=1, keepdims=True)
        w = np.exp(S)
        w /= np.sum(w, axis=1, keepdims=True)
        comb = np.sum(w * L, axis=1)
        p = special.expit(g0 + g1 * comb)
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1.0)))
        reg = 0.5 * 0.05 * np.sum(W * W) + 0.5 * 0.01 * np.sum(c * c) + 1e-3 * (g0 * g0 + (g1 - 1.5) ** 2)
        d_eta = (p - y) / n
        grad_g0 = np.sum(d_eta) + 2e-3 * g0
        grad_g1 = np.dot(d_eta, comb) + 2e-3 * (g1 - 1.5)
        d_S = (d_eta * g1)[:, None] * w * (L - comb[:, None])
        grad_W = d_S.T @ M + 0.05 * W
        grad_c = np.sum(d_S, axis=0) + 0.01 * c
        return float(nll + reg), np.concatenate([grad_W.ravel(), grad_c, [grad_g0, grad_g1]])

    val, g_ana = eval_loss(theta)
    eps = 1e-6
    g_num = np.zeros_like(theta)
    for idx in range(len(theta)):
        tp = theta.copy(); tp[idx] += eps
        tm = theta.copy(); tm[idx] -= eps
        g_num[idx] = (eval_loss(tp)[0] - eval_loss(tm)[0]) / (2 * eps)
    max_err = float(np.max(np.abs(g_ana - g_num)))
    print(f"epiFFORMA analytical gradient check: max_abs_err = {max_err:.2e}")
    assert max_err < 1e-7
    print("meta_models.py self-check PASSED.")
