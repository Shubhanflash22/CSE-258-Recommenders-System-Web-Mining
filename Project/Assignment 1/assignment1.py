#!/usr/bin/env python3
"""
CSE 258 - Assignment 1 (Goodreads): solutions to all six tasks.

One command reproduces the six submitted prediction files:

    python assignment1.py --data <folder with the csv files> --out <output folder>

It writes exactly task_1_predictions.csv ... task_6_predictions.csv into the output folder. Every task runs with the
settings of the leaderboard submission (the table PROFILE below). Needs numpy, scipy, pandas, scikit-learn and PyTorch;
a GPU is used when there is one (the neural nets are slow on a CPU). Options:

    --tasks 1 2 ...   only these tasks (default: all six)
    --validate        also print held-out validation scores (slower)
    --baseline        no neural networks at all (numpy / scipy / scikit-learn only); slightly lower scores
    --smoke           3% of the users and one epoch per net: a quick check that the code runs (outputs are meaningless)
    --zero-aware      tasks 1/3: also write task_N_predictions_zeroaware.csv (for the HW3 autograder, never submit it)
    --task6-scale X   change the task 6 calibration factor (default 1.15)

Section map (writeup.txt has the short and the detailed description):
    Task 1  rating prediction           -> task1()   ALS latent factors + item/user kNN residual scores + implicit factors +
                                                       SVD++-style neural net, stacked with gradient boosting
    Task 2  interaction prediction      -> task2()   item/user kNN co-occurrence + latent factors + BPR + two-tower net,
                                                       symmetric pairwise gradient boosting
    Task 3  rating prediction + time    -> task3()   task 1 plus temporal-neighbour features
    Task 4  interaction + time          -> task4()   task 2 plus item popularity at the query time and similarity to the
                                                       items the user touched around that time
    Task 5  next-item prediction        -> task5()   task 2 plus similarity / item-to-item transition counts to the user's
                                                       most recent items, GRU two-tower net
    Task 6  time-delta prediction       -> task6()   L1 gradient boosting on the user's delta history, the dataset end time
                                                       and the timing of the next item

Note on ratings: a rating of 0 means "not rated". Zeros are never used as rating targets (rating models are fit and
validated on rated rows only), but zero rows are kept as implicit interactions (a review without a rating is still an
interaction) and the per-user / per-item fraction of zeros is used as a feature.
"""
import os
import time
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, GroupKFold

# Public-leaderboard scores of the course baseline; only printed next to the validation score of each task.
THRESHOLDS = {"task1": 0.7429, "task2": 0.8716, "task3": 0.9820, "task4": 0.8036, "task5": 0.8189, "task6": 13563799}

TS_LO, TS_HI = 0.0, 2.3e9
# Global switches (set in main(); the per-task neural-net settings are applied by apply_profile())
CFG = {
    "task6_scale": 1.15,   # calibration of the task 6 forecast, see task6()
    "bpr": True,           # tasks 2/4/5: BPR latent-factor models trained with popularity-sampled negatives
    "embed": True,         # tasks 1/3: also give the boosting model the raw user / item factor vectors
    "bag": 16,             # tasks 1/3: number of second-level boosting models to average
    "nn": True,            # neural base models (PyTorch) as extra features of tasks 1-5; False with --baseline
    "nn_seeds": 1,         # number of nets (different seeds) averaged into one feature, set per task by apply_profile()
    "nn_epochs": 0,        # maximum epochs per net, 0 = default (10 for the rating net, 4 for the pair nets)
    "nn_params": {},       # overrides of the rating net hyper-parameters (RATING_NN), set per task
    "smoke": False,        # quick end-to-end check on 3% of the users (outputs are meaningless)
    "zero_aware": False,   # tasks 1/3: also write the HW3 zero-aware file
}
ZERO_AWARE = {}   # only with --zero-aware: expected value of the rating if 'not rated' rows are scored as 0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------
# generic helpers
# ----------------------------------------------------------------------------------------------------------
def clipts(t):
    """Some timestamps in the data are corrupt (negative / far in the future): clip to a sane range."""
    return np.clip(np.asarray(t, dtype=np.float64), TS_LO, TS_HI)


def make_index(series):
    return {k: n for n, k in enumerate(pd.unique(series))}


def to_ids(series, mapping):
    """Map ids to integers; ids never seen in training map to len(mapping) (an always-empty row/column)."""
    return series.map(mapping).fillna(len(mapping)).astype(np.int64).values


def csr(u, i, nU, nI, data=None):
    if data is None:
        data = np.ones(len(u), dtype=np.float32)
    m = sp.csr_matrix((data, (u, i)), shape=(nU, nI), dtype=np.float32)
    m.sum_duplicates()
    return m


def sample_negatives(vu, hist_u, hist_i, nI, rng, pop):
    """Popularity-weighted negative items for each validation user (re-drawn if the user already has the item)."""
    p = pop / pop.sum()
    neg = rng.choice(len(p), size=len(vu), p=p)
    key_hist = np.unique(hist_u.astype(np.int64) * (nI + 1) + hist_i)
    for _ in range(50):
        bad = np.isin(vu.astype(np.int64) * (nI + 1) + neg, key_hist)
        if not bad.any():
            break
        neg[bad] = rng.choice(len(p), size=bad.sum(), p=p)
    return neg


def item_knn_scores(X, pu, pi, ipow=0.75, chunk=1500, Xq=None, gamma=0.0):
    """score(u,i) = sum_{j in I_u} q_uj * co(i,j) / (n_i^a n_j^a)   (item-item cosine-like similarity).
    X: users x items binary csr; Xq: optional matrix of per-(user,item) query weights (e.g. rating residuals)."""
    n_i = np.asarray(X.sum(0)).ravel().clip(1)
    A = X.multiply(1.0 / n_i ** ipow)
    if gamma:  # down-weight co-occurrence evidence coming from very active users (Adamic-Adar style)
        n_u = np.asarray(X.sum(1)).ravel().clip(1)
        A = sp.diags(1.0 / n_u ** (gamma / 2.0)) @ A
    A = A.tocsr().astype(np.float32)
    AT = A.T.tocsr()
    Xu = (X if Xq is None else Xq).tocsr().astype(np.float32)
    out = np.zeros(len(pu), dtype=np.float64)
    order = np.argsort(pu, kind="stable")
    su = pu[order]
    breaks = np.searchsorted(su, np.arange(0, X.shape[0] + chunk, chunk))
    for c in range(len(breaks) - 1):
        a, b = breaks[c], breaks[c + 1]
        if a == b:
            continue
        idx = order[a:b]
        uniq, loc = np.unique(pu[idx], return_inverse=True)
        M = (A @ Xu[uniq].T).toarray()  # users x |uniq|
        S = AT[pi[idx]].tocoo()
        out[idx] = np.bincount(S.row, weights=S.data * M[S.col, loc[S.row]], minlength=len(idx))
    return out


class TimeNeighbors:
    """Interactions grouped by user (or item) and sorted by time; supports nearest-in-time queries."""

    def __init__(self, g, ts, vals_list=()):
        ts = clipts(ts)
        o = np.lexsort((ts, g))
        self.g = g[o]
        self.ts = ts[o]
        self.key = self.g.astype(np.float64) * 4e9 + self.ts
        self.vals = [np.asarray(v)[o] for v in vals_list]

    def nearest(self, qg, qts, K=3):
        qts = clipts(qts)
        qk = qg.astype(np.float64) * 4e9 + qts
        W = 2 * K + 2
        pos = np.searchsorted(self.key, qk)
        idx = pos[:, None] + np.arange(-W, W)[None, :]
        ok = (idx >= 0) & (idx < len(self.key))
        idxc = np.clip(idx, 0, max(len(self.key) - 1, 0))
        ok &= self.g[idxc] == qg[:, None]
        dist = np.where(ok, np.abs(self.ts[idxc] - qts[:, None]), np.inf)
        order = np.argsort(dist, axis=1)[:, :K]
        d = np.take_along_axis(dist, order, 1)
        sel = np.take_along_axis(idxc, order, 1)
        return sel, d, np.isfinite(d)

    def query(self, qg, qts, K=3):
        sel, d, m = self.nearest(qg, qts, K)
        cnt = m.sum(1)
        outs = []
        for v in self.vals:
            vv = np.where(m, v[sel], 0.0)
            outs.append(np.where(cnt > 0, vv.sum(1) / np.maximum(cnt, 1), np.nan))
        dmean = np.where(cnt > 0, np.where(m, d, 0).sum(1) / np.maximum(cnt, 1), np.nan)
        return outs, np.where(m[:, 0], d[:, 0], np.nan), dmean, cnt

    def count_within(self, qg, qts, Wd):
        qts = clipts(qts)
        base = qg.astype(np.float64) * 4e9
        lo = np.searchsorted(self.key, base + np.clip(qts - Wd, 0, None), side="left")
        hi = np.searchsorted(self.key, base + np.minimum(qts + Wd, 3.9e9), side="right")
        return (hi - lo).astype(np.float64)


# ----------------------------------------------------------------------------------------------------------
# latent factor model (ALS with user/item biases), pure numpy
# ----------------------------------------------------------------------------------------------------------
def als_fit(u, i, r, nU, nI, k=16, lam=20.0, lamb=5.0, iters=8, seed=0):
    rng = np.random.default_rng(seed)
    mu = r.mean()
    P = rng.normal(0, 0.1, (nU, k))
    Q = rng.normal(0, 0.1, (nI, k))
    bu = np.zeros(nU)
    bi = np.zeros(nI)
    for _ in range(iters):
        for side in (0, 1):
            if side == 0:
                tgt, oth, othv, both, n = u, i, Q, bi, nU
            else:
                tgt, oth, othv, both, n = i, u, P, bu, nI
            res = r - mu - both[oth]
            F = np.hstack([np.ones((len(r), 1)), othv[oth]])
            kk = F.shape[1]
            A = np.zeros((n, kk, kk))
            for a in range(kk):
                for b in range(a, kk):
                    v = np.bincount(tgt, weights=F[:, a] * F[:, b], minlength=n)
                    A[:, a, b] = v
                    A[:, b, a] = v
            rhs = np.stack([np.bincount(tgt, weights=F[:, a] * res, minlength=n) for a in range(kk)], 1)
            reg = np.full(kk, lam)
            reg[0] = lamb
            A += np.diag(reg)[None]
            sol = np.linalg.solve(A, rhs[..., None])[..., 0]
            if side == 0:
                bu, P = sol[:, 0], sol[:, 1:]
            else:
                bi, Q = sol[:, 0], sol[:, 1:]
    return mu, bu, bi, P, Q


def als_predict(m, u, i):
    mu, bu, bi, P, Q = m
    return np.clip(mu + bu[u] + bi[i] + (P[u] * Q[i]).sum(1), 1, 5)


# ----------------------------------------------------------------------------------------------------------
# Tasks 1 and 3: rating prediction (task 3 additionally uses the timestamp)
# ----------------------------------------------------------------------------------------------------------
def rating_task(train, test, use_time, validate=True, seed=1):
    users, items = make_index(train.user), make_index(train.item)
    nU, nI = len(users) + 1, len(items) + 1
    u, i = to_ids(train.user, users), to_ids(train.item, items)
    r = train.rating.values.astype(np.float64)
    ts = train.timestamp.values.astype(np.float64)
    tu, ti = to_ids(test.user, users), to_ids(test.item, items)
    tts = test.timestamp.values.astype(np.float64) if use_time else None

    # the second-level model is trained on a random 12% hold-out that the base models never see
    stack = np.random.default_rng(seed).random(len(r)) < 0.12
    Fs, ys, Ft = _rating_fold(u, i, r, ts, tu, ti, tts, nU, nI, use_time, stack, 1, 1)
    return _rating_level2(Fs, ys, [Ft], validate)


def _rating_fold(u, i, r, ts, tu, ti, tts, nU, nI, use_time, stack, n, n_folds):
    """Base models fit on the rows outside `stack`; returns features for the stack rows and for the test rows."""
    log("  fold %d of %d (%d held-out rows)" % (n, n_folds, stack.sum()))
    rated = r > 0  # rating 0 == "not rated"
    fit = ~stack & rated
    ua, ia, ra, ta = u[fit], i[fit], r[fit], ts[fit]

    log("  ALS latent factors ...")
    mf = als_fit(ua, ia, ra, nU, nI)
    mu, bu, bi, P, Q = mf
    base = lambda a, b: mu + bu[a] + bi[b]
    res = ra - base(ua, ia)

    allb = ~stack  # implicit interactions: every non-held-out row, including "not rated" ones
    X = csr(u[allb], i[allb], nU, nI)
    R = csr(ua, ia, nU, nI, res.astype(np.float32))
    XT, RT = X.T.tocsr(), R.T.tocsr()
    log("  implicit-feedback factors ...")
    imf = [implicit_als(X, k=64, alpha=80.0, lam=60.0, iters=10, seed=0), implicit_als(X, k=32, alpha=20.0, lam=20.0, iters=10, seed=1)]
    cnt_u, cnt_i = np.bincount(ua, minlength=nU), np.bincount(ia, minlength=nI)
    su, si = np.bincount(ua, weights=ra, minlength=nU), np.bincount(ia, weights=ra, minlength=nI)
    su2, si2 = np.bincount(ua, weights=ra ** 2, minlength=nU), np.bincount(ia, weights=ra ** 2, minlength=nI)
    mu_u, mu_i = su / cnt_u.clip(1), si / cnt_i.clip(1)
    sd_u = np.sqrt((su2 / cnt_u.clip(1) - mu_u ** 2).clip(0))
    sd_i = np.sqrt((si2 / cnt_i.clip(1) - mu_i ** 2).clip(0))
    all_u, all_i = np.bincount(u[allb], minlength=nU), np.bincount(i[allb], minlength=nI)
    hist_u = np.column_stack([np.bincount(ua, weights=(ra == s_).astype(float), minlength=nU) for s_ in (1, 2, 3, 4, 5)]) / cnt_u.clip(1)[:, None]
    hist_i = np.column_stack([np.bincount(ia, weights=(ra == s_).astype(float), minlength=nI) for s_ in (1, 2, 3, 4, 5)]) / cnt_i.clip(1)[:, None]
    # "era" of users and items: when their interactions happened (the training file has timestamps for both tasks)
    tsa = clipts(ts[allb])
    era_u = pd.DataFrame({"g": u[allb], "t": tsa}).groupby("g").t.quantile([0.1, 0.5, 0.9]).unstack()
    era_i = pd.DataFrame({"g": i[allb], "t": tsa}).groupby("g").t.quantile([0.1, 0.5, 0.9]).unstack()
    EU, EI = np.full((nU, 3), np.nan), np.full((nI, 3), np.nan)
    EU[era_u.index.values] = era_u.values
    EI[era_i.index.values] = era_i.values
    zero_u = 1 - cnt_u / all_u.clip(1)  # fraction of the user's / item's interactions without a rating
    zero_i = 1 - cnt_i / all_i.clip(1)
    if use_time:
        tc = clipts(ta)
        tfirst, tlast = np.full(nU, np.inf), np.full(nU, -np.inf)
        np.minimum.at(tfirst, ua, tc)
        np.maximum.at(tlast, ua, tc)
        TNu = TimeNeighbors(ua, ta, [ra, res])
        TNi = TimeNeighbors(ia, ta, [ra, res])

    nn_pred = None
    if CFG["nn"]:
        nets = [rating_nn(u, i, ts, r, allb, fit, nU, nI, seed=sd) for sd in range(CFG["nn_seeds"])]
        log("  averaged %d rating nets: held-out MSE of each %s" % (len(nets), [round(f.best_mse, 4) for f in nets]))
        nn_pred = lambda uu, ii: np.mean([f(uu, ii) for f in nets], axis=0)

    def feats(uu, ii, tt):
        num = item_knn_scores(X, uu, ii, 0.75, Xq=R)
        den = item_knn_scores(X, uu, ii, 0.75)
        num2 = item_knn_scores(X, uu, ii, 0.4, Xq=R)
        den2 = item_knn_scores(X, uu, ii, 0.4)
        unum = item_knn_scores(XT, ii, uu, 0.75, Xq=RT)
        uden = item_knn_scores(XT, ii, uu, 0.75)
        cols = [unum, uden, unum / (uden + 1e-3), num2, den2, num2 / (den2 + 1e-3),
                base(uu, ii), als_predict(mf, uu, ii), mu_u[uu], mu_i[ii], cnt_u[uu], cnt_i[ii], sd_u[uu], sd_i[ii],
                num, den, num / (den + 1e-3), (P[uu] * Q[ii]).sum(1), zero_u[uu], zero_i[ii], all_u[uu], all_i[ii]]
        g_num = item_knn_scores(X, uu, ii, 0.9, Xq=R, gamma=1.0)
        g_den = item_knn_scores(X, uu, ii, 0.9, gamma=1.0)
        gu_num = item_knn_scores(XT, ii, uu, 0.75, Xq=RT, gamma=1.0)
        gu_den = item_knn_scores(XT, ii, uu, 0.75, gamma=1.0)
        cols += [g_num, g_den, g_num / (g_den + 1e-3), gu_num, gu_den, gu_num / (gu_den + 1e-3)]
        for U_, V_ in imf:
            cols.append((U_[uu] * V_[ii]).sum(1))
        if CFG["embed"]:
            cols += [P[uu], Q[ii], imf[1][0][uu][:, :8], imf[1][1][ii][:, :8]]
        cols += [hist_u[uu], hist_i[ii], EU[uu], EI[ii], EI[ii][:, 1] - EU[uu][:, 1]]
        if nn_pred is not None:
            cols.append(nn_pred(uu, ii))
        if use_time:
            ttc = clipts(tt)
            cols += [ttc, ttc - tfirst[uu], tlast[uu] - ttc, (ttc - tfirst[uu]) / (tlast[uu] - tfirst[uu] + 1)]
            for K in (1, 3, 8):
                (a, b), dmin, _, c = TNu.query(uu, tt, K=K)
                cols += [a, b]
                if K == 3:
                    cols += [dmin, c]
            for K in (3, 10):
                (a, b), dmin, _, c = TNi.query(ii, tt, K=K)
                cols += [a, b]
                if K == 3:
                    cols += [dmin]
        return np.column_stack(cols)

    sm = stack  # features for every held-out row (rated or not) so a "not rated" classifier can be trained too
    log("  features for the held-out stacking set (%d rows) ..." % sm.sum())
    Fs = feats(u[sm], i[sm], ts[sm] if use_time else None)
    log("  features for the test set ...")
    Ft = feats(tu, ti, tts)
    return Fs.astype(np.float32), r[sm], Ft.astype(np.float32)


def _rating_level2(Fs, ys, Fts, validate):
    """Second-level boosting model on the out-of-fold features; test prediction = average over the fold models' features."""
    isr = ys > 0
    make = lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                 min_samples_leaf=50, l2_regularization=1.0)
    makec = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                                   min_samples_leaf=50, l2_regularization=1.0)   # only for --zero-aware
    log("  second-level model on %d rows, %d features" % Fs.shape)
    NB = CFG["bag"]

    def fit_bag(X, y):
        """NB boosting models, each on a random 85% of the rows with its own seed; the prediction is their average."""
        if NB <= 1:
            return [make().fit(X, y)]
        models = []
        for s in range(NB):
            sub = np.random.default_rng(100 + s).random(len(y)) < 0.85
            models.append(make().set_params(random_state=s).fit(X[sub], y[sub]))
        return models

    predict_bag = lambda models, X: np.mean([m.predict(X) for m in models], axis=0)
    score = None
    if validate:
        oof = np.zeros(len(ys))
        p0 = np.zeros(len(ys))
        for trn, val in KFold(4, shuffle=True, random_state=0).split(Fs):
            oof[val] = predict_bag(fit_bag(Fs[trn][isr[trn]], ys[trn][isr[trn]]), Fs[val])
            if CFG["zero_aware"]:
                p0[val] = makec().fit(Fs[trn], ~isr[trn]).predict_proba(Fs[val])[:, 1]
        oof = oof.clip(1, 5)
        score = float(np.mean((oof[isr] - ys[isr]) ** 2))
        log("  validation MSE (rated rows only, as on the leaderboard): %.4f" % score)
        if CFG["zero_aware"]:
            log("  validation MSE counting 'not rated' rows as 0:  clipped %.4f | zero-aware %.4f"
                % (np.mean((oof - ys) ** 2), np.mean(((1 - p0) * oof - ys) ** 2)))
    models = fit_bag(Fs[isr], ys[isr])
    pred = np.mean([predict_bag(models, Ft) for Ft in Fts], axis=0).clip(1, 5)
    if CFG["zero_aware"]:
        clf = makec().fit(Fs, ~isr)
        p_zero = np.mean([clf.predict_proba(Ft)[:, 1] for Ft in Fts], axis=0)
        ZERO_AWARE[len(ZERO_AWARE)] = (1 - p_zero) * pred   # for scorers that count unrated rows as 0
    return pred, score


def task1(train, test, validate=True):
    return rating_task(train, test, use_time=False, validate=validate)


def task3(train, test, validate=True):
    return rating_task(train, test, use_time=True, validate=validate)



# ----------------------------------------------------------------------------------------------------------
# implicit-feedback latent factors and "strongest single link" similarity features
# ----------------------------------------------------------------------------------------------------------
def implicit_als(X, k=64, alpha=10.0, lam=10.0, iters=10, cg_steps=3, seed=0):
    """Implicit-feedback ALS (Hu, Koren, Volinsky) with batched conjugate-gradient solves; pure numpy/scipy.
    X: users x items csr (binary). Returns user factors U and item factors V (score = U[u].V[i])."""
    X = X.tocsr().astype(np.float32)
    XT = X.T.tocsr()
    rng = np.random.default_rng(seed)
    U = rng.normal(0, 0.01, (X.shape[0], k)).astype(np.float32)
    V = rng.normal(0, 0.01, (X.shape[1], k)).astype(np.float32)

    def solve(Y, X_, x0):
        """Row r of the result solves (Y^T Y + lam I + alpha * sum_j y_j y_j^T) m_r = (1 + alpha) * sum_j y_j over the
        items j of row r of X_ (a few conjugate-gradient steps starting from x0)."""
        YtY = (Y.T @ Y + lam * np.eye(k, dtype=np.float32)).astype(np.float32)
        rows = np.repeat(np.arange(X_.shape[0]), np.diff(X_.indptr))
        ind = X_.indices
        Yj = Y[ind]

        def matvec(Z):
            d = np.einsum("ij,ij->i", Yj, Z[rows])
            W = sp.csr_matrix((d.astype(np.float32), ind, X_.indptr), shape=X_.shape)
            return Z @ YtY + alpha * (W @ Y)

        b = (1 + alpha) * (X_ @ Y)
        Z = x0.copy()
        r = b - matvec(Z)
        p = r.copy()
        rs = (r * r).sum(1)
        for _ in range(cg_steps):
            Ap = matvec(p)
            a = rs / np.maximum((p * Ap).sum(1), 1e-20)
            Z += a[:, None] * p
            r -= a[:, None] * Ap
            rs_new = (r * r).sum(1)
            p = r + (rs_new / np.maximum(rs, 1e-20))[:, None] * p
            rs = rs_new
        return Z

    for _ in range(iters):
        U = solve(V, X, U)
        V = solve(U, XT, V)
    return U, V


def max_sim_feats(X, qu, qi, ipow=0.9, gamma=1.0, cap=300, chunk=150000):
    """Strongest-link features. For every (user, item) pair, the cosine similarity between the item and each of the
    user's items (at most `cap`, evenly spaced if the history is longer) gives: max, mean of the 3 largest, mean,
    and the number of similarities above 0.05 and above 0.15."""
    n_i = np.asarray(X.sum(0)).ravel().clip(1)
    n_u = np.asarray(X.sum(1)).ravel().clip(1)
    A = X.multiply(1.0 / n_i ** ipow)
    if gamma:
        A = sp.diags(1.0 / n_u ** (gamma / 2.0)) @ A
    AT = A.T.tocsr().astype(np.float32)
    nrm = np.sqrt(np.asarray(AT.multiply(AT).sum(1)).ravel()).clip(1e-9)
    ATn = (sp.diags(1.0 / nrm) @ AT).tocsr()      # one unit-length vector per item, so a row product is a cosine
    Xc = X.tocsr()
    ip, ind = Xc.indptr, Xc.indices
    P = len(qu)
    out = np.zeros((P, 5))
    deg = np.minimum(ip[qu + 1] - ip[qu], cap)
    cum = np.cumsum(deg)
    start = 0
    while start < P:   # process the pairs in chunks of about `chunk` (pair, history item) combinations
        end = np.searchsorted(cum, cum[start - 1] + chunk if start > 0 else chunk, side="right")
        end = min(max(end, start + 1), P)
        idx = np.arange(start, end)
        dg = deg[idx]
        rep = np.repeat(np.arange(len(idx)), dg)
        offs = np.arange(dg.sum()) - np.repeat(np.cumsum(dg) - dg, dg)
        full = ip[qu[idx] + 1] - ip[qu[idx]]
        step = np.where(full > cap, full / np.maximum(dg, 1), 1.0)   # evenly spaced subset of a long history
        pos = ip[qu[idx]][rep] + np.floor(offs * step[rep]).astype(np.int64)
        j = ind[pos]
        ii = qi[idx][rep]
        s = np.asarray(ATn[ii].multiply(ATn[j]).sum(1)).ravel()
        S = np.zeros((len(idx), cap), dtype=np.float32)
        S[rep, offs] = s
        top3 = -np.sort(-S, axis=1)[:, :3]
        out[idx, 0] = top3[:, 0]
        out[idx, 1] = top3.mean(1)
        out[idx, 2] = S.sum(1) / np.maximum(dg, 1)
        out[idx, 3] = (S > 0.05).sum(1)
        out[idx, 4] = (S > 0.15).sum(1)
        start = end
    return out


# ----------------------------------------------------------------------------------------------------------
# Tasks 2, 4, 5: choose which of two items is the true interaction
# ----------------------------------------------------------------------------------------------------------
def bpr_train(u, i, nU, nI, k=64, epochs=20, lr=0.3, reg=0.002, batch=8192, seed=0):
    """BPR matrix factorisation.  Each training interaction (u, i) is compared with the item of a *random interaction*
    (popularity-sampled negative) -- exactly how the test pairs were generated.  Returns user factors, item factors, item bias."""
    rng = np.random.default_rng(seed)
    n = len(u)
    U = rng.normal(0, 0.1, (nU, k)).astype(np.float32)
    V = rng.normal(0, 0.1, (nI, k)).astype(np.float32)
    b = np.zeros(nI, dtype=np.float32)

    def scatter(idx, G, rows):
        S = sp.csr_matrix((np.ones(len(idx), dtype=np.float32), (idx, np.arange(len(idx)))), shape=(rows, len(idx)))
        return S @ G, np.asarray(S.sum(1)).ravel()

    for ep in range(epochs):
        perm = rng.permutation(n)
        step = lr * (0.9 ** ep)
        for s in range(0, n, batch):
            idx = perm[s:s + batch]
            uu, ii = u[idx], i[idx]
            jj = i[rng.integers(0, n, len(idx))]
            du = V[ii] - V[jj]
            x = (U[uu] * du).sum(1) + b[ii] - b[jj]
            g = (1.0 / (1.0 + np.exp(np.clip(x, -30, 30)))).astype(np.float32)[:, None]
            gU = g * du - reg * U[uu]
            gV = np.vstack([g * U[uu] - reg * V[ii], -g * U[uu] - reg * V[jj]])
            for M, ids, G, rows in ((U, uu, gU, nU), (V, np.r_[ii, jj], gV, nI)):
                acc, cnt = scatter(ids, G, rows)
                M += step * acc / np.sqrt(np.maximum(cnt, 1))[:, None]
            accb, cb = scatter(np.r_[ii, jj], np.r_[g[:, 0], -g[:, 0]][:, None], nI)
            b += step * 0.5 * accb[:, 0] / np.sqrt(np.maximum(cb, 1))
    return U, V, b


# ----------------------------------------------------------------------------------------------------------
# optional neural models (--nn): PyTorch, runs on the GPU when one is available
# ----------------------------------------------------------------------------------------------------------
_DEVICE = []


def get_device():
    """The GPU if this PyTorch build can really run on it (new GPUs need a new PyTorch), otherwise the CPU."""
    if not _DEVICE:
        import torch
        dev = torch.device("cpu")
        try:
            if torch.cuda.is_available():
                maj, mnr = torch.cuda.get_device_capability()
                if "sm_%d%d" % (maj, mnr) in torch.cuda.get_arch_list():
                    x = torch.ones(8, 4, device="cuda")
                    nn_ = torch.nn
                    nn_.GRU(4, 4, batch_first=True).cuda()(x.unsqueeze(0))
                    nn_.Embedding(10, 4).cuda()(torch.zeros(3, dtype=torch.long, device="cuda")).sum().item()
                    dev = torch.device("cuda")
                else:
                    log("  GPU capability sm_%d%d is not supported by this PyTorch build: using the CPU" % (maj, mnr))
        except Exception as e:
            log("  GPU test failed (%s): using the CPU" % str(e).splitlines()[0])
        _DEVICE.append(dev)
    return _DEVICE[0]


class UserHistory:
    """Interactions sorted by (user, time) with vectorised history lookups."""

    def __init__(self, u, i, ts, nU):
        o = np.lexsort((clipts(ts), u))
        self.u, self.i = u[o], i[o]
        self.cnt = np.bincount(self.u, minlength=nU)
        self.start = np.cumsum(self.cnt) - self.cnt
        self.pos = np.empty(len(o), dtype=np.int64)
        self.pos[o] = np.arange(len(o))          # sorted position of every input row

    def sample(self, uu, upto, excl, L, rng):
        """L random items per user from sorted positions [start, upto), never position `excl` (-1 = no exclusion)."""
        s = self.start[uu]
        n = np.maximum(upto - s, 0)
        p = s[:, None] + np.minimum((rng.random((len(uu), L)) * n[:, None]).astype(np.int64), np.maximum(n[:, None] - 1, 0))
        valid = (n[:, None] > 0) & (p != excl[:, None])
        return self.i[np.clip(p, 0, len(self.i) - 1)], valid.astype(np.float32)

    def window(self, uu, end, L):
        """The L items before sorted position `end`, left padded."""
        p = end[:, None] - L + np.arange(L)[None, :]
        valid = p >= self.start[uu][:, None]
        return self.i[np.clip(p, 0, len(self.i) - 1)], valid.astype(np.float32)


def _row_norm(X):
    """Binary version of X with every row scaled to sum to 1 (mean pooling as a sparse product)."""
    Xb = X.tocsr().copy()
    Xb.data = np.ones_like(Xb.data, dtype=np.float32)
    return (sp.diags(1.0 / np.maximum(np.asarray(Xb.sum(1)).ravel(), 1)) @ Xb).tocsr().astype(np.float32)


# default hyper-parameters of the rating net; the tuned values used for tasks 1 and 3 are in PROFILE
RATING_NN = dict(k=64, L=50, bs=4096, lam=0.02, lr=2e-3, drop=0.0, decay=0.85, patience=2)


def rating_nn(u, i, ts, r, allb, fit, nU, nI, seed=0):
    """SVD++-style neural rating model. Trained on the rated rows `fit`; a user's implicit history is every row in `allb`
    (the target row itself is excluded while training, because test items are never in the history). Returns predict(users, items)."""
    import torch
    nn = torch.nn
    hp = dict(RATING_NN, **CFG["nn_params"])
    k, L, bs, lam, lr, drop, decay, patience = (hp[x] for x in ("k", "L", "bs", "lam", "lr", "drop", "decay", "patience"))
    dev = get_device()
    log("  rating NN on %s, hyper-parameters %s" % (dev, hp))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    H = UserHistory(u[allb], i[allb], ts[allb], nU)
    sub = (np.cumsum(allb) - 1)[fit]                 # index of each training row inside the allb subset
    tpos, uu_all, ii_all, rr_all = H.pos[sub], u[fit], i[fit], r[fit].astype(np.float32)
    mu = float(rr_all.mean())

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.P, s.Q, s.Y = nn.Embedding(nU, k), nn.Embedding(nI, k), nn.Embedding(nI, k)
            s.bu, s.bi = nn.Embedding(nU, 1), nn.Embedding(nI, 1)
            s.mlp = nn.Sequential(nn.Dropout(drop), nn.Linear(3 * k, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 1))
            for e in (s.P, s.Q, s.Y):
                nn.init.normal_(e.weight, 0, 0.05)
            nn.init.zeros_(s.bu.weight)
            nn.init.zeros_(s.bi.weight)

        def forward(s, uu, ii, imp):
            p, q = s.P(uu) + imp, s.Q(ii)
            dot = (p * q).sum(1) + s.bu(uu)[:, 0] + s.bi(ii)[:, 0]
            return mu + dot + s.mlp(torch.cat([p, q, p * q], 1))[:, 0], p, q

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, decay)
    perm = rng.permutation(len(rr_all))
    va, tr = perm[:len(perm) // 40], perm[len(perm) // 40:]

    def run(idx):
        uu = uu_all[idx]
        items, valid = H.sample(uu, H.start[uu] + H.cnt[uu], tpos[idx], L, rng)
        items, valid = torch.from_numpy(items).to(dev), torch.from_numpy(valid).to(dev)
        imp = (net.Y(items) * valid.unsqueeze(2)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        pred, p, q = net(torch.from_numpy(uu).to(dev), torch.from_numpy(ii_all[idx]).to(dev), imp)
        return pred, torch.from_numpy(rr_all[idx]).to(dev), p, q

    best, best_state, bad = 1e9, None, 0
    for ep in range(CFG["nn_epochs"] or 10):
        net.train()
        order = tr[rng.permutation(len(tr))]
        for a in range(0, len(order), bs):
            pred, y, p, q = run(order[a:a + bs])
            loss = ((pred - y) ** 2).mean() + lam * ((p ** 2).sum(1) + (q ** 2).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        se = 0.0
        with torch.no_grad():
            for a in range(0, len(va), 20000):
                pred, y, _, _ = run(va[a:a + 20000])
                se += float(((pred.clamp(1, 5) - y) ** 2).sum())
        mse = se / len(va)
        log("  rating NN epoch %d: held-out MSE %.4f" % (ep + 1, mse))
        if mse < best - 1e-4:
            best, bad = mse, 0
            best_state = {n_: v.clone() for n_, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        Imp = torch.from_numpy(np.asarray(_row_norm(csr(u[allb], i[allb], nU, nI)) @ net.Y.weight.detach().cpu().numpy())).to(dev)

    def predict(uu, ii):
        out = np.empty(len(uu))
        with torch.no_grad():
            for a in range(0, len(uu), 100000):
                ut = torch.from_numpy(uu[a:a + 100000]).to(dev)
                out[a:a + 100000] = net(ut, torch.from_numpy(ii[a:a + 100000]).to(dev), Imp[ut])[0].cpu().numpy()
        return np.clip(out, 1, 5)

    predict.best_mse = best
    return predict


def fit_pair_nn(u, i, ts, nU, nI, kind, k=64, L=40, W=30, bs=4096, seed=0):
    """Neural user-history model for the pair tasks. Kind 5: predict the next item from a GRU over the last W items plus the
    pooled earlier history. Kinds 2/4: predict a held-out item of the user from the pooled rest of the history. The other items
    in the batch act as negatives, so they are popularity-distributed exactly like the random items in the test pairs.
    Returns score(users, items) (a cosine similarity scaled by a learned temperature)."""
    import torch
    nn = torch.nn
    dev = get_device()
    log("  pair NN on %s" % dev)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    H = UserHistory(u, i, ts, nU)
    seq = kind == 5
    tp_all = np.arange(len(H.i))
    tp_all = tp_all[tp_all > H.start[H.u]] if seq else tp_all[H.cnt[H.u] > 1]
    T = lambda a: torch.from_numpy(a).to(dev)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.Y, s.E = nn.Embedding(nI, k), nn.Embedding(nI, k)
            s.mlp = nn.Sequential(nn.Linear(k, 2 * k), nn.ReLU(), nn.Linear(2 * k, k))
            s.gru = nn.GRU(k, k, batch_first=True) if seq else None
            s.logs = nn.Parameter(torch.tensor(2.3))
            nn.init.normal_(s.Y.weight, 0, 0.1)
            nn.init.normal_(s.E.weight, 0, 0.1)

        def user_vec(s, imp, win=None, wvalid=None):
            v = imp + s.mlp(imp)
            if s.gru is not None:
                _, h = s.gru(s.Y(win) * wvalid.unsqueeze(2))
                v = v + h[0]
            return nn.functional.normalize(v, dim=1)

    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)

    def loss_fn(tp):
        uu = H.u[tp]
        if seq:
            items, valid = H.sample(uu, tp, np.full(len(tp), -1), L, rng)
            win, wvalid = H.window(uu, tp, W)
            win, wvalid = T(win), T(wvalid)
        else:
            items, valid = H.sample(uu, H.start[uu] + H.cnt[uu], tp, L, rng)
            win = wvalid = None
        items, valid = T(items), T(valid)
        imp = (net.Y(items) * valid.unsqueeze(2)).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        v = net.user_vec(imp, win, wvalid)
        tgt, ut = T(H.i[tp]), T(uu)
        logits = (v @ nn.functional.normalize(net.E(tgt), dim=1).T) * net.logs.exp()
        bad = ((tgt[:, None] == tgt[None, :]) | (ut[:, None] == ut[None, :])) & ~torch.eye(len(tp), dtype=torch.bool, device=dev)
        lab = torch.arange(len(tp), device=dev)
        return nn.functional.cross_entropy(logits.masked_fill(bad, -1e4), lab)

    perm = rng.permutation(tp_all)
    nv = min(20000, len(perm) // 10)
    va, tr = perm[:nv], perm[nv:]
    vb = min(bs, nv)
    best, best_state = 1e9, None
    for ep in range(CFG["nn_epochs"] or 4):
        net.train()
        order = tr[rng.permutation(len(tr))]
        for a in range(0, len(order) - bs + 1, bs):
            loss = loss_fn(order[a:a + bs])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (a // bs) % 200 == 0:
                log("  pair NN epoch %d step %d: loss %.4f" % (ep + 1, a // bs, float(loss)))
        net.eval()
        with torch.no_grad():
            vl = float(np.mean([float(loss_fn(va[a:a + vb])) for a in range(0, nv - vb + 1, vb)]))
        log("  pair NN epoch %d: held-out loss %.4f" % (ep + 1, vl))
        if vl < best:
            best, best_state = vl, {n_: v.clone() for n_, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    Xn = _row_norm(csr(u, i, nU, nI))
    V = np.zeros((nU, k), dtype=np.float32)
    with torch.no_grad():
        Yw = net.Y.weight.detach().cpu().numpy()
        for a in range(0, nU, 8192):
            us = np.arange(a, min(a + 8192, nU))
            imp = T(np.asarray(Xn[us] @ Yw))
            if seq:
                win, wvalid = H.window(us, H.start[us] + H.cnt[us], W)
                V[us] = net.user_vec(imp, T(win), T(wvalid)).cpu().numpy()
            else:
                V[us] = net.user_vec(imp).cpu().numpy()
        En = nn.functional.normalize(net.E.weight, dim=1).cpu().numpy()
        scale = float(net.logs.exp())
    return lambda qu, qi: scale * (V[qu] * En[qi]).sum(1)


class PairContext:
    """Everything derived from a set of observed interactions that is needed to score (user, item) pairs."""

    def __init__(self, u, i, ts, nU, nI, kind):
        self.kind, self.nU, self.nI = kind, nU, nI
        self.u, self.i, self.ts = u, i, ts
        self.X = csr(u, i, nU, nI)
        self.pop = np.bincount(i, minlength=nI).astype(np.float64)
        self.factors = []
        als_cfgs = [(64, 80.0, 60.0, 0), (32, 20.0, 20.0, 1)]
        for k_, alpha_, lam_, seed_ in als_cfgs:
            U_, V_ = implicit_als(self.X, k=k_, alpha=alpha_, lam=lam_, iters=10, seed=seed_)
            self.factors.append((U_, V_, V_ / np.linalg.norm(V_, axis=1, keepdims=True).clip(1e-9)))
        self.bpr = []
        if CFG["bpr"]:
            for k_, seed_ in ((64, 0), (32, 1)):
                self.bpr.append(bpr_train(u, i, nU, nI, k=k_, seed=seed_))
        if kind in (2, 4):
            self.XT = self.X.T.tocsr()
        if kind in (4, 5):
            self.TNi = TimeNeighbors(i, ts, [ts])
            n_i = self.pop.clip(1)
            self.AT = self.X.multiply(1.0 / n_i ** 0.75).tocsr().astype(np.float32).T.tocsr()
        if kind in (4, 5):
            n_u = np.asarray(self.X.sum(1)).ravel().clip(1)
            A2 = (sp.diags(1.0 / n_u ** 0.5) @ self.X.multiply(1.0 / self.pop.clip(1) ** 0.9)).tocsr().astype(np.float32)
            AT2 = A2.T.tocsr()
            nrm = np.sqrt(np.asarray(AT2.multiply(AT2).sum(1)).ravel()).clip(1e-9)
            self.AT2 = (sp.diags(1.0 / nrm) @ AT2).tocsr()
        if kind == 4:
            self.TNu = TimeNeighbors(u, ts, [i.astype(np.float64)])
        if kind == 5:  # rows are user-contiguous and time-sorted
            starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
            ends = np.r_[starts[1:], len(u)]
            self.startpos = np.zeros(nU, dtype=np.int64)
            self.endpos = np.zeros(nU, dtype=np.int64)
            self.startpos[u[starts]] = starts
            self.endpos[u[starts]] = ends
            same = u[:-1] == u[1:]
            self.T1 = csr(i[:-1][same], i[1:][same], nI, nI)
            same2 = u[:-2] == u[2:]
            self.T2 = csr(i[:-2][same2], i[2:][same2], nI, nI)
            self.Tn1 = np.asarray(self.T1.sum(1)).ravel().clip(1)
        self.nn_scorer = None
        if CFG["nn"]:
            scorers = [fit_pair_nn(u, i, ts, nU, nI, kind, seed=sd) for sd in range(CFG["nn_seeds"])]
            self.nn_scorer = lambda qu, qi: np.mean([f(qu, qi) for f in scorers], axis=0)

    def sim_to_items(self, qi, nbr, mask):
        """co-occurrence cosine and latent-space cosine between candidates qi and K history items nbr (n x K)"""
        K = nbr.shape[1]
        Vn = self.factors[0][2]
        C, L = np.zeros(nbr.shape), np.zeros(nbr.shape)
        for j in range(K):
            jj = np.where(mask[:, j], nbr[:, j], self.nI - 1)
            C[:, j] = np.where(mask[:, j], np.asarray(self.AT2[qi].multiply(self.AT2[jj]).sum(1)).ravel(), 0)
            L[:, j] = np.where(mask[:, j], (Vn[qi] * Vn[jj]).sum(1), 0)
        return C, L

    def item_time_feats(self, qi, qt):
        """where the query time sits in the candidate item's own interaction history"""
        TN = self.TNi
        qt = clipts(qt)
        base = qi.astype(np.float64) * 4e9
        lo = np.searchsorted(TN.key, base, side="left")
        hi = np.searchsorted(TN.key, base + 4e9 - 1, side="left")
        at = np.searchsorted(TN.key, base + qt, side="left")
        n = (hi - lo).astype(float)
        before = (at - lo).astype(float)
        first = np.where(n > 0, TN.ts[np.clip(lo, 0, len(TN.ts) - 1)], np.nan)
        last = np.where(n > 0, TN.ts[np.clip(hi - 1, 0, len(TN.ts) - 1)], np.nan)
        out = [before / np.maximum(n, 1), before, n - before, qt - first, last - qt, (qt - first) / np.maximum(last - first, 1)]
        for tau in (7 * 86400.0, 60 * 86400.0, 365 * 86400.0):
            w = 3 * tau
            l = np.searchsorted(TN.key, base + np.clip(qt - w, 0, None), side="left")
            h = np.searchsorted(TN.key, base + np.minimum(qt + w, 3.9e9), side="right")
            idx = l[:, None] + np.arange(400)[None, :]
            ok = idx < h[:, None]
            dd = np.abs(TN.ts[np.clip(idx, 0, len(TN.ts) - 1)] - qt[:, None])
            c = np.where(ok, np.exp(-dd / tau), 0).sum(1)
            out += [c, c / np.maximum(n, 1)]
        return np.column_stack(out)

    def cosrows(self, a, b):
        return np.asarray(self.AT[a].multiply(self.AT[b]).sum(1)).ravel()

    def features(self, qu, qi, qt=None):
        k = self.kind
        chunk = 1500 if k != 5 else 600
        cols = [item_knn_scores(self.X, qu, qi, ip, chunk=chunk, gamma=g)
                for ip, g in ((0.6, 0.0), (0.75, 0.0), (0.9, 0.0), (0.9, 1.0), (0.75, 0.5), (1.0, 1.0))]
        cols.append(np.log(self.pop[qi] + 1))
        if k in (2, 4):
            cols += [item_knn_scores(self.XT, qi, qu, ip, gamma=g)
                     for ip, g in ((0.5, 0.0), (0.75, 0.0), (0.75, 1.0), (0.75, 0.5))]
        if k == 4:
            for Wd in (30 * 86400, 180 * 86400, 730 * 86400):
                c = self.TNi.count_within(qi, qt, Wd)
                cols += [c, c / (self.pop[qi] + 1)]
            _, dmin, dmean, _ = self.TNi.query(qi, qt, K=5)
            cols += [dmin, dmean]
            sel, d, m = self.TNu.nearest(qu, qt, 5)  # the user's 5 temporally nearest items ("session")
            nbr = self.TNu.vals[0][sel].astype(np.int64)
            sims = np.zeros((len(qu), 5))
            for j in range(5):
                s = self.cosrows(qi, np.where(m[:, j], nbr[:, j], self.nI - 1))
                sims[:, j] = np.where(m[:, j], s, 0)
            cols += [sims[:, 0], sims[:, :3].sum(1), sims.sum(1), sims.max(1)]
            cols.append(self.item_time_feats(qi, qt))
            sel20, d20, m20 = self.TNu.nearest(qu, qt, 20)
            C, L = self.sim_to_items(qi, self.TNu.vals[0][sel20].astype(np.int64), m20)
            cols += [C[:, :3].sum(1), C[:, :10].sum(1), C.sum(1), C.max(1), L[:, :3].mean(1), L[:, :10].mean(1), L.mean(1), L.max(1)]
            for tau in (86400.0, 30 * 86400.0, 365 * 86400.0):
                w = np.where(m20, np.exp(-np.where(m20, d20, 0) / tau), 0)
                cols += [(w * C).sum(1), (w * L).sum(1), w.sum(1)]
        if k == 5:
            tl = self.ts[self.endpos[qu] - 1]  # time of the user's most recent interaction
            for Wd in (90 * 86400, 365 * 86400, 1095 * 86400):
                c = self.TNi.count_within(qi, tl, Wd)
                cols += [c, c / (self.pop[qi] + 1)]
            _, dmin, dmean, _ = self.TNi.query(qi, tl, K=5)
            cols += [dmin, dmean]
            for j in range(5):
                idx = self.endpos[qu] - 1 - j
                valid = idx >= self.startpos[qu]
                last = np.where(valid, self.i[np.clip(idx, 0, len(self.i) - 1)], self.nI - 1)
                cols.append(self.cosrows(qi, last))
                if j < 3:
                    cols.append(np.asarray(self.T1[last, qi]).ravel() / self.Tn1[last])
                    cols.append(np.asarray(self.T1[qi, last]).ravel() / self.Tn1[qi])
                    cols.append(np.asarray(self.T2[last, qi]).ravel())
            K = 10
            idxs = self.endpos[qu][:, None] - 1 - np.arange(K)[None, :]
            valid = idxs >= self.startpos[qu][:, None]
            nbr = np.where(valid, self.i[np.clip(idxs, 0, len(self.i) - 1)], self.nI - 1)
            C, L = self.sim_to_items(qi, nbr, valid)
            cols += [C[:, :3].sum(1), C.sum(1), C.max(1), L[:, :3].mean(1), L.mean(1), L.max(1)]
            for tau in (2.0, 5.0):
                w = np.exp(-np.arange(K) / tau)[None, :] * valid
                cols += [(w * C).sum(1), (w * L).sum(1)]
        cols.append(max_sim_feats(self.X, qu, qi, 0.9, 1.0))
        for U_, V_, Vn_ in self.factors:
            cols += [(U_[qu] * V_[qi]).sum(1), (U_[qu] * Vn_[qi]).sum(1)]
        for U_, V_, b_ in self.bpr:
            cols += [(U_[qu] * V_[qi]).sum(1) + b_[qi], b_[qi]]
        if self.nn_scorer is not None:
            cols.append(self.nn_scorer(qu, qi))
        return np.nan_to_num(np.column_stack(cols), nan=-1.0)


def _pair_design(F1, F2):
    return np.hstack([F1 - F2, F1, F2])


def fit_pair_model(Fp, Fn, iters=250):
    """Pairwise classifier trained on (positive, negative) feature pairs, with both orders so it is symmetric."""
    Xtr = np.vstack([_pair_design(Fp, Fn), _pair_design(Fn, Fp)])
    ytr = np.r_[np.ones(len(Fp)), np.zeros(len(Fp))]
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40,
                                          l2_regularization=1.0).fit(Xtr, ytr)


def prefer_first(model, F1, F2):
    return model.predict_proba(_pair_design(F1, F2))[:, 1] > model.predict_proba(_pair_design(F2, F1))[:, 1]


def pair_task(train, test, kind, validate=True, seed=0):
    users, items = make_index(train.user), make_index(train.item)
    nU, nI = len(users) + 1, len(items) + 1
    u, i = to_ids(train.user, users), to_ids(train.item, items)
    ts = train.timestamp.values.astype(np.float64)
    tu = to_ids(test.user, users)
    ti1, ti2 = to_ids(test.item1, items), to_ids(test.item2, items)
    rng = np.random.default_rng(seed)

    # The true (held-out) item is never in the user's training history, while the random negative sometimes is
    # (1-5% of the test pairs). So a candidate already in the user's history is always the wrong one.
    hist_key = np.unique(u * (nI + 1) + i)
    in1 = np.isin(tu * (nI + 1) + ti1, hist_key)
    in2 = np.isin(tu * (nI + 1) + ti2, hist_key)
    rule_rate = float(np.mean(in1 ^ in2))
    log("  test pairs decided by the 'already in history' rule: %.1f%%" % (100 * rule_rate))

    # ---- hold out one interaction per user as a labelled positive (the last one for task 5)
    if kind == 5:
        hold = np.r_[u[1:] != u[:-1], True]
    else:
        perm = rng.permutation(len(u))
        hold = np.zeros(len(u), bool)
        hold[pd.Series(perm).groupby(u[perm]).head(1).values] = True
    base = ~hold
    ctx = PairContext(u[base], i[base], ts[base], nU, nI, kind)
    vu, vi, vt = u[hold], i[hold], ts[hold]
    neg = sample_negatives(vu, u[base], i[base], nI, rng, ctx.pop[:])
    log("  features for %d validation pairs ..." % len(vu))
    Fp, Fn = ctx.features(vu, vi, vt), ctx.features(vu, neg, vt)
    score = None
    if validate:
        accs = []
        for trn, val in KFold(3, shuffle=True, random_state=0).split(Fp):
            m = fit_pair_model(Fp[trn], Fn[trn])
            accs.append(np.mean(prefer_first(m, Fp[val], Fn[val])))
        raw = float(np.mean(accs))
        score = raw * (1 - rule_rate) + rule_rate   # the rule is always right on its share of the test pairs
        log("  validation accuracy on pairs the rule does not decide: %.4f  -> expected test accuracy %.4f" % (raw, score))
    model = fit_pair_model(Fp, Fn)

    # ---- score the test pairs with the context built from ALL training interactions
    log("  features for the test pairs ...")
    ctx = PairContext(u, i, ts, nU, nI, kind)
    tt = test.timestamp.values.astype(np.float64) if kind == 4 else None
    F1, F2 = ctx.features(tu, ti1, tt), ctx.features(tu, ti2, tt)
    first = prefer_first(model, F1, F2)
    first = np.where(in1 & ~in2, False, np.where(in2 & ~in1, True, first))
    # An item that never occurs in the training data (task 5: ~4% of the pairs) is the held-out true item: the random
    # negatives are drawn from items that do occur.
    new1, new2 = ti1 == nI - 1, ti2 == nI - 1
    first = np.where(new1 & ~new2, True, np.where(new2 & ~new1, False, first))
    pred = np.where(first, test.item1.values, test.item2.values)
    return pred, score


def task2(train, test, validate=True):
    return pair_task(train, test, 2, validate)


def task4(train, test, validate=True):
    return pair_task(train, test, 4, validate)


def task5(train, test, validate=True):
    return pair_task(train, test, 5, validate)


# ----------------------------------------------------------------------------------------------------------
# Task 6: time delta until the user's next interaction  (metric: absolute error -> predict conditional median)
# ----------------------------------------------------------------------------------------------------------
def task6(train, test, validate=True, seed=0):
    users, items = make_index(train.user), make_index(train.item)
    nU, nI = len(users), len(items)
    u, i = to_ids(train.user, users), to_ids(train.item, items)
    ts, r = clipts(train.timestamp.values), train.rating.values.astype(float)
    T_END = np.quantile(ts, 0.999)  # the dataset ends here, so the next interaction cannot be later
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    ends = np.r_[starts[1:], len(u)]
    pos = np.arange(len(u)) - starts[u]
    cnt = (ends - starts)[u]

    # per-row history features (history = this row and everything before it)
    dl = np.full(len(u), np.nan)
    dl[1:] = ts[1:] - ts[:-1]
    dl[pos == 0] = np.nan

    def lag(a, k):
        out = np.full(len(a), np.nan)
        out[k:] = a[:-k] if k > 0 else a
        return np.where(pos >= k, out, np.nan)

    Lm = np.column_stack([lag(dl, k) for k in range(5)])
    ld = np.log1p(np.nan_to_num(dl))
    valid = (~np.isnan(dl)).astype(float)
    cs = pd.Series(ld).groupby(u).cumsum().values
    cv = pd.Series(valid).groupby(u).cumsum().values
    cs2 = pd.Series(ld ** 2).groupby(u).cumsum().values
    mean_ld = cs / np.maximum(cv, 1)
    std_ld = np.sqrt(np.maximum(cs2 / np.maximum(cv, 1) - mean_ld ** 2, 0))
    cmax = pd.Series(dl).groupby(u).cummax().values
    cmin = pd.Series(dl).groupby(u).cummin().values
    rmean = pd.Series(r).groupby(u).cumsum().values / (pos + 1)
    tfirst = ts[starts][u]
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        med3, med5 = np.nanmedian(Lm[:, :3], 1), np.nanmedian(Lm, 1)
    with np.errstate(all="ignore"):
        ll = np.log1p(Lm)
        mll3, mll5, sll5 = np.nanmean(ll[:, :3], 1), np.nanmean(ll, 1), np.nanstd(ll, 1)
    hist = np.column_stack([ts, T_END - ts, pos + 1, ts - tfirst, (ts - tfirst) / np.maximum(pos, 1), Lm[:, 0], Lm[:, 1],
                            Lm[:, 2], med3, med5, mean_ld, std_ld, cmax, cmin, rmean, r,
                            Lm[:, 3], Lm[:, 4], mll3, mll5, sll5, ll[:, 0] - mean_ld, mll3 - mean_ld,
                            (ts / 86400.0) % 7, (ts / 3600.0) % 24, (ts / 86400.0) % 365.25])

    # item timing statistics, computed from the *other* half of the users so a row never sees itself
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, nU)

    def item_stats(mask):
        d = pd.DataFrame({"i": i[mask], "t": ts[mask]}).groupby("i").t
        q = d.quantile([0.1, 0.5, 0.9]).unstack()
        n = d.size()
        S = np.full((nI, 4), np.nan)
        S[q.index.values, :3] = q.values
        S[n.index.values, 3] = n.values / max(len(np.unique(u[mask])), 1) * 1e4
        inc = pd.DataFrame({"i": i[mask], "ld": np.where(np.isnan(dl), np.nan, ld)[mask]}).dropna().groupby("i").ld.agg(["mean", "median"])
        M = np.full((nI, 2), np.nan)
        M[inc.index.values] = inc.values
        return TimeNeighbors(i[mask], ts[mask]), S, M

    IS = {f: item_stats(fold[u] != f) for f in (0, 1)}
    IS["all"] = item_stats(np.ones(len(u), bool))

    def pair_stats(mask):
        """item->next-item transition counts and co-occurrence similarity, from the users selected by mask only"""
        Xm = csr(u[mask], i[mask], nU, nI)
        n_i = np.asarray(Xm.sum(0)).ravel().clip(1)
        ATm = Xm.multiply(1.0 / n_i ** 0.75).tocsr().astype(np.float32).T.tocsr()
        idx = np.flatnonzero(mask)
        a_, b_ = idx[:-1], idx[:-1] + 1
        okp = (u[a_] == u[np.minimum(b_, len(u) - 1)]) & mask[np.minimum(b_, len(u) - 1)]
        T = csr(i[a_[okp]], i[b_[okp]], nI, nI)
        return ATm, T, np.asarray(T.sum(1)).ravel().clip(1), n_i

    PS = {f: pair_stats(fold[u] != f) for f in (0, 1)}
    PS["all"] = pair_stats(np.ones(len(u), bool))

    def link_feats(last_item, nxt_item, which):
        ATm, T, Tn, n_i = PS[which]
        ok = (nxt_item >= 0) & (nxt_item < nI) & (last_item >= 0)
        a, b = np.where(ok, last_item, 0), np.where(ok, nxt_item, 0)
        cos = np.asarray(ATm[a].multiply(ATm[b]).sum(1)).ravel()
        t_ab = np.asarray(T[a, b]).ravel()
        t_ba = np.asarray(T[b, a]).ravel()
        F = np.column_stack([cos, t_ab, t_ab / Tn[a], t_ba, t_ba / Tn[b], np.log(n_i[a]), np.log(n_i[b])])
        F[~ok] = np.nan
        return F

    def item_feats(nxt_item, tk, which):
        TN, S, M = IS[which]
        ok = (nxt_item >= 0) & (nxt_item < nI)
        it_ = np.where(ok, nxt_item, 0)
        F = np.column_stack([S[it_, :3] - tk[:, None], S[it_, 3], M[it_]])
        key = it_.astype(np.float64) * 4e9 + tk
        p = np.searchsorted(TN.key, key)
        pc = np.clip(p, 0, len(TN.key) - 1)
        nxt = np.where((p < len(TN.key)) & (TN.g[pc] == it_), TN.ts[pc] - tk, np.nan)
        pm = np.clip(p - 1, 0, len(TN.key) - 1)
        prv = np.where((p > 0) & (TN.g[pm] == it_), tk - TN.ts[pm], np.nan)
        F = np.column_stack([F, nxt, prv])
        F[~ok] = np.nan
        return F

    nxt_item_all = np.r_[i[1:], -1]
    nxt_t_all = np.r_[ts[1:], np.nan]

    def make_examples(offset):  # history ends at row n-1-offset, target is the following delta
        rows = np.flatnonzero((pos == cnt - 1 - offset) & (pos >= 1))
        y = nxt_t_all[rows] - ts[rows]
        IF = np.zeros((len(rows), 15))
        fo = fold[u[rows]]
        for f in (0, 1):
            m = fo == f
            IF[m] = np.column_stack([item_feats(nxt_item_all[rows[m]], ts[rows[m]], f),
                                     link_feats(i[rows[m]], nxt_item_all[rows[m]], f)])
        return rows, np.column_stack([hist[rows], IF, np.full(len(rows), float(offset == 1))]), y

    parts = [make_examples(o) for o in (1, 2, 3)]  # offset 1 == the most recent delta in the training data
    Fall = np.vstack([p[1] for p in parts])
    yall = np.log1p(np.r_[tuple(p[2] for p in parts)])
    uall = np.r_[tuple(u[p[0]] for p in parts)]
    islast = np.r_[np.ones(len(parts[0][0])), np.zeros(len(Fall) - len(parts[0][0]))] == 1
    make = lambda: HistGradientBoostingRegressor(loss="absolute_error", max_iter=300, learning_rate=0.06,
                                                 max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0)
    score = None
    if validate:
        pred = np.zeros(len(yall))
        for trn, val in GroupKFold(4).split(Fall, yall, uall):
            pred[val] = make().fit(Fall[trn], yall[trn]).predict(Fall[val])
        score = float(np.mean(np.abs(np.expm1(pred[islast]) - np.expm1(yall[islast]))))
        log("  validation MAE on the most recent delta: %.0f" % score)
    model = make().fit(Fall, yall)

    # test rows: history = the whole training sequence of the user, next item given in the test file
    tu = to_ids(test.user, users)
    ti = to_ids(test.item, items)
    ti = np.where(ti >= nI, -1, ti)
    last_row = (ends - 1)[tu]
    IF = np.column_stack([item_feats(ti, ts[last_row], "all"), link_feats(i[last_row], ti, "all")])
    Ft = np.column_stack([hist[last_row], IF, np.ones(len(tu))])
    # The test target (gap after the user's LAST training interaction) is typically longer than the gaps the model is
    # trained on: gaps keep growing towards the end of a user's sequence, and the baseline's error on the real test
    # set is ~12% above its error on my held-out split. With an absolute-error metric a small upward calibration of the
    # median forecast therefore helps (it is nearly free if the shift is absent: +0.05M MAE on the held-out split).
    return np.expm1(model.predict(Ft)).clip(0, None) * CFG["task6_scale"], score


# ----------------------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------------------
TASKS = {
    1: ("tasks_1_2_train.csv", "task_1_test.csv", task1, "rating"),
    2: ("tasks_1_2_train.csv", "task_2_test.csv", task2, "which"),
    3: ("tasks_3_4_train.csv", "task_3_test.csv", task3, "rating"),
    4: ("tasks_3_4_train.csv", "task_4_test.csv", task4, "which"),
    5: ("task_5_train.csv", "task_5_test.csv", task5, "which"),
    6: ("task_6_train.csv", "task_6_test.csv", task6, "delta"),
}

# Neural-network settings of the submitted files: how many nets (different random seeds) are averaged into one feature
# ("seeds"), the maximum number of epochs ("epochs", 0 = default) and the rating net hyper-parameters ("params", the
# remaining ones are RATING_NN). Tasks 1 and 3 use values found by a random search over the rating net alone (held-out
# MSE of the net, then re-checked in the full pipeline); the pair tasks use the defaults. Task 6 uses no network.
# Held-out scores of the full pipeline with these settings: task 1 MSE 0.5382, task 2 accuracy 0.949, task 3 MSE 0.6823,
# task 4 accuracy 0.934, task 5 accuracy 0.927.
PROFILE = {
    1: dict(seeds=8, epochs=25, params=dict(lr=0.00056, lam=0.1527, drop=0.2, k=16, L=50, bs=4096, decay=0.9, patience=3)),
    2: dict(seeds=5),
    3: dict(seeds=3, epochs=25, params=dict(lr=0.00046, lam=0.1371, drop=0.5, k=32, L=50, bs=2048, decay=0.8, patience=3)),
    4: dict(seeds=5),
    5: dict(seeds=5),
}


def apply_profile(t):
    """Set the neural-net options of task t (nothing is trained with --baseline or for task 6)."""
    p = PROFILE.get(t, {})
    CFG["nn_seeds"] = p.get("seeds", 1)
    CFG["nn_epochs"] = 1 if CFG["smoke"] else p.get("epochs", 0)
    CFG["nn_params"] = p.get("params", {})
    if CFG["nn"] and t in PROFILE:
        log("  neural nets: %d averaged, up to %s epochs, rating net settings %s"
            % (CFG["nn_seeds"], CFG["nn_epochs"] or "the default number of", CFG["nn_params"] or "default"))


def run_task(t, data_dir, out_dir, validate=True):
    trainf, testf, fn, col = TASKS[t]
    log("Task %d: loading data" % t)
    train = pd.read_csv(os.path.join(data_dir, trainf))
    test = pd.read_csv(os.path.join(data_dir, testf))
    if CFG["smoke"]:   # tiny random sample of users: only checks that the code runs end to end
        keep = pd.Series(pd.unique(train.user)).sample(frac=0.03, random_state=0)
        train, test = train[train.user.isin(keep)], test[test.user.isin(keep)]
        log("  SMOKE TEST: %d training rows, %d test rows (outputs are meaningless)" % (len(train), len(test)))
    apply_profile(t)
    ZERO_AWARE.clear()
    pred, score = fn(train, test, validate)
    out = test.copy()
    out[col] = pred
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "task_%d_predictions.csv" % t)
    out.to_csv(path, index=False)
    if ZERO_AWARE:
        alt = test.copy()
        alt[col] = ZERO_AWARE[0]
        alt.to_csv(os.path.join(out_dir, "task_%d_predictions_zeroaware.csv" % t), index=False)
    log("Task %d done -> %s (validation: %s, course baseline: %s)" % (t, path, score, THRESHOLDS["task%d" % t]))
    return score


def main():
    ap = argparse.ArgumentParser(description="CSE 258 Assignment 1: writes task_1_predictions.csv ... task_6_predictions.csv")
    ap.add_argument("--data", default=".", help="folder with the csv files")
    ap.add_argument("--out", default=".", help="output folder")
    ap.add_argument("--tasks", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--validate", action="store_true", help="also report held-out validation scores")
    ap.add_argument("--baseline", action="store_true", help="no neural networks (no PyTorch needed); slightly lower scores")
    ap.add_argument("--smoke", action="store_true", help="3%% of the users, 1 NN epoch: quick check that everything runs")
    ap.add_argument("--zero-aware", action="store_true", help="tasks 1/3: also write the HW3 zero-aware file (never submit it)")
    ap.add_argument("--task6-scale", type=float, default=CFG["task6_scale"], help="multiplier applied to the task 6 forecast")
    a = ap.parse_args()
    CFG["task6_scale"], CFG["nn"], CFG["smoke"], CFG["zero_aware"] = a.task6_scale, not a.baseline, a.smoke, a.zero_aware
    scores = {}
    for t in a.tasks:
        try:
            scores[t] = run_task(t, a.data, a.out, a.validate)
        except Exception:
            import traceback
            traceback.print_exc()
            log("Task %d FAILED (traceback above); continuing with the next task" % t)
            scores[t] = None
    print(scores)


if __name__ == "__main__":
    main()
