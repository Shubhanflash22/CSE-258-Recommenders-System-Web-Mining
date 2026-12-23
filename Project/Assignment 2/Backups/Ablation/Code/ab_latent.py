"""Latent-factor, SVD and neighbour features (groups I, J, K). Every value for race r is computed from races BEFORE r only.

All three groups predict where a driver finishes (in positions, finishers only are used as observations) from the history of
(driver, car, circuit) interactions, the way a recommender predicts a rating from (user, item) interactions:

  bias model   y = mu + b_driver + b_team + b_car(team x season) + b_circuit      (weighted ridge, closed form)
  I  ALS       residual ~ U_driver . V_circuit  (+ S_car . T_circuit)             (alternating ridge, latent factors)
  J  SVD       residual matrix driver x circuit, completed by soft-impute (low-rank SVD with shrinkage)
  K  neighbours item-item and user-user collaborative filtering on the same residual matrix (cosine similarity, k nearest)

Observation weights decay with the number of races back (lam) and seasons back (cs), so recent form counts more.
The walk-forward is refitted at every race (252 races), results are cached in the built table (work/built.pkl).
"""
import numpy as np, pandas as pd
import scipy.sparse as sp

# decay keys: (lam per race, cs per season, ridge strength of the bias model)
DECAY = {"n": (0.97, 0.80, 8.0), "f": (0.92, 0.60, 8.0), "s": (1.00, 0.95, 8.0), "r": (0.97, 0.80, 30.0)}
# column name -> (kind, decay key, params)
VARIANTS = {
    "I_bias": ("bias", "n", {}),
    "I_als_k2": ("als", "n", {"k": 2}), "I_als_k4": ("als", "n", {"k": 4}), "I_als_k8": ("als", "n", {"k": 8}),
    "I_als_k4_fast": ("als", "f", {"k": 4}), "I_als_k4_slow": ("als", "s", {"k": 4}),
    "I_als_k4_nocar": ("als", "n", {"k": 4, "car": False}), "I_als_k4_reg": ("als", "r", {"k": 4}),
    "J_svd_k1": ("svd", "n", {"k": 1}), "J_svd_k2": ("svd", "n", {"k": 2}), "J_svd_k3": ("svd", "n", {"k": 3}), "J_svd_k5": ("svd", "n", {"k": 5}),
    "J_svd_k2_fast": ("svd", "f", {"k": 2}), "J_svd_k2_shrink": ("svd", "n", {"k": 2, "shrink": 0.15}),
    "K_item_k4": ("item", "n", {"k": 4}), "K_item_k8": ("item", "n", {"k": 8}), "K_item_k16": ("item", "n", {"k": 16}),
    "K_user_k4": ("user", "n", {"k": 4}), "K_user_k8": ("user", "n", {"k": 8}), "K_item_k8_fast": ("item", "f", {"k": 8}),
}
MIN_OBS = 60
ALS_REG = 0.5                  # ridge of the latent factors (the residuals are small, so this is much weaker than the bias ridge)


def _onehot(codes_list, sizes, n):
    rows = np.tile(np.arange(n), len(codes_list)); off = np.cumsum([0] + list(sizes[:-1]))
    cols = np.concatenate([c + o for c, o in zip(codes_list, off)])
    return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, int(sum(sizes))))


def _bias_fit(codes, sizes, y, w, reg):
    """Weighted ridge on one-hot columns (driver, team, car, circuit) after removing the weighted mean."""
    mu = float((w * y).sum() / w.sum()); X = _onehot(codes, sizes, len(y)); W = sp.diags(w)
    A = (X.T @ W @ X).toarray() + reg * np.eye(X.shape[1]); b = np.asarray(X.T @ (w * (y - mu))).ravel()
    return mu, np.linalg.solve(A, b)


def _solve_side(a, b, r, w, B, na, k, reg):
    Bb = B[b]; S = sp.csr_matrix((np.ones(len(a)), (a, np.arange(len(a)))), shape=(na, len(a)))
    outer = (w[:, None, None] * Bb[:, :, None] * Bb[:, None, :]).reshape(len(a), k * k)
    A = np.asarray(S @ outer).reshape(na, k, k) + reg * np.eye(k)
    rhs = np.asarray(S @ ((w * r)[:, None] * Bb))
    return np.linalg.solve(A, rhs[:, :, None])[:, :, 0]


def _als(u, i, r, w, nu, ni, k, reg, rng, iters=6):
    V = rng.normal(0, 0.3, (ni, k)); U = np.zeros((nu, k))
    for _ in range(iters):
        U = _solve_side(u, i, r, w, V, nu, k, reg); V = _solve_side(i, u, r, w, U, ni, k, reg)
    return U, V


def _residual_matrix(d, c, res, w, nd, nc, prior=0.5):
    """Weighted mean residual per (driver, circuit) cell, shrunk toward 0 when the cell has little weight."""
    sw = np.bincount(d * nc + c, weights=w, minlength=nd * nc).reshape(nd, nc)
    sv = np.bincount(d * nc + c, weights=w * res, minlength=nd * nc).reshape(nd, nc)
    M = sw > 1e-9
    R = np.where(M, sv / np.maximum(sw, 1e-9) * (sw / (sw + prior)), 0.0)
    return R, M, sw


def _soft_impute(R, M, k, shrink, iters=15):
    rows = np.where(M.any(1))[0]
    if len(rows) == 0: return np.zeros_like(R)
    Rs, Ms = R[rows], M[rows]; X = np.zeros_like(Rs)
    for _ in range(iters):
        Z = np.where(Ms, Rs, X); U, s, Vt = np.linalg.svd(Z, full_matrices=False)
        s = np.maximum(s[:k] - shrink * 0.0 - shrink, 0.0) if shrink else s[:k]
        X = (U[:, :k] * s) @ Vt[:k]
    out = np.zeros_like(R); out[rows] = X; return out


def _cos_sim(R0, M, shrink=5.0):
    """Cosine similarity of the columns of R0 over the rows both observe, shrunk when the overlap is small."""
    Mf = M.astype(float); num = R0.T @ R0
    den = np.sqrt((R0 ** 2).T @ Mf * (Mf.T @ (R0 ** 2))) + 1e-9
    common = Mf.T @ Mf
    S = num / den * (common / (common + shrink)); np.fill_diagonal(S, 0.0); return S


def _knn_pred(R, M, rows_d, circ, k, mode):
    """Neighbour prediction of the residual for (driver rows_d[j], circuit circ[j])."""
    out = np.zeros(len(rows_d)); R0 = np.where(M, R, 0.0)
    if mode == "item":
        S = _cos_sim(R0, M)                                   # circuit x circuit
        for j, (d, c) in enumerate(zip(rows_d, circ)):
            obs = np.where(M[d])[0]; obs = obs[obs != c]
            if len(obs) == 0: continue
            s = S[c, obs]; top = np.argsort(-s)[:k]; s_top, o_top = s[top], obs[top]; keep = s_top > 0
            if keep.any(): out[j] = (s_top[keep] * R[d, o_top[keep]]).sum() / (s_top[keep].sum() + 1.0)
    else:
        S = _cos_sim(R0.T, M.T)                               # driver x driver
        for j, (d, c) in enumerate(zip(rows_d, circ)):
            obs = np.where(M[:, c])[0]; obs = obs[obs != d]
            if len(obs) == 0: continue
            s = S[d, obs]; top = np.argsort(-s)[:k]; s_top, o_top = s[top], obs[top]; keep = s_top > 0
            if keep.any(): out[j] = (s_top[keep] * R[o_top[keep], c]).sum() / (s_top[keep].sum() + 1.0)
    return out


def latent_columns(df, seed=11):
    """df must be sorted by ord and carry: race_id, ord, season, driver_id, team_key, circuit_id, y_pos, finished.
    Returns a dict name -> array (position units: 1 = winner), aligned with df."""
    n_field = df.groupby("race_id").y_pos.transform("size").values.astype(float)
    frac = (df.y_pos.values - 1.0) / np.maximum(n_field - 1.0, 1.0)
    fin = df.finished.astype(bool).values & np.isfinite(frac)
    code = lambda s: pd.factorize(s)[0].astype(int)
    d, t, k = code(df.driver_id), code(df.team_key), code(df.circuit_id)
    car = code(df.team_key.astype(str) + "|" + df.season.astype(str))
    nd, nt, nc, nk = d.max() + 1, t.max() + 1, car.max() + 1, k.max() + 1
    ordv, seas = df.ord.values.astype(float), df.season.values.astype(float)
    out = {name: np.full(len(df), np.nan) for name in VARIANTS}
    rng = np.random.default_rng(seed); order_races = np.unique(ordv)
    fi = np.where(fin)[0]
    for ro in order_races:
        tgt = np.where(ordv == ro)[0]; past = fi[ordv[fi] < ro]
        if len(past) < MIN_OBS: continue
        sr = seas[tgt[0]]
        for dk, (lam, cs, reg) in DECAY.items():
            w = np.power(lam, ro - ordv[past]) * np.power(cs, np.maximum(sr - seas[past], 0))
            codes_p = [d[past], t[past], car[past], k[past]]; sizes = (nd, nt, nc, nk)
            mu, coef = _bias_fit(codes_p, sizes, frac[past], w, reg)
            off = np.cumsum([0] + list(sizes))
            bd, bt, bc, bk = (coef[off[i]:off[i + 1]] for i in range(4))
            fit_past = mu + bd[d[past]] + bt[t[past]] + bc[car[past]] + bk[k[past]]
            res = frac[past] - fit_past
            base_t = mu + bd[d[tgt]] + bt[t[tgt]] + bc[car[tgt]] + bk[k[tgt]]
            nf = n_field[tgt]
            toPos = lambda f: 1.0 + np.clip(f, 0.0, 1.0) * (nf - 1.0)
            R = M = None
            for name, (kind, key, P) in VARIANTS.items():
                if key != dk: continue
                if kind == "bias": out[name][tgt] = toPos(base_t); continue
                if kind == "als":
                    U, V = _als(d[past], k[past], res, w, nd, nk, P["k"], P.get("reg", ALS_REG), rng)
                    add = (U[d[tgt]] * V[k[tgt]]).sum(1)
                    if P.get("car", True):
                        res2 = res - (U[d[past]] * V[k[past]]).sum(1)
                        S_, T_ = _als(car[past], k[past], res2, w, nc, nk, max(P["k"] // 2, 1), 2 * P.get("reg", ALS_REG), rng)
                        add = add + (S_[car[tgt]] * T_[k[tgt]]).sum(1)
                    out[name][tgt] = toPos(base_t + add); continue
                if R is None: R, M, _ = _residual_matrix(d[past], k[past], res, w, nd, nk)
                if kind == "svd":
                    X = _soft_impute(R, M, P["k"], P.get("shrink", 0.0)); out[name][tgt] = toPos(base_t + X[d[tgt], k[tgt]])
                else:
                    out[name][tgt] = toPos(base_t + _knn_pred(R, M, d[tgt], k[tgt], P["k"], kind))
    return out
