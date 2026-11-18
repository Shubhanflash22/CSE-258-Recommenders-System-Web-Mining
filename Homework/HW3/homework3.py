#!/usr/bin/env python3
"""
CSE 258 - Homework 3 (= Assignment 1 baselines + 2%): solutions to all six Goodreads tasks.
(Identical models to assignment1.py; task1()..task6() each return (predictions, validation_score).)

Run:   python assignment1.py --data <folder with the csv files> --out <output folder> [--tasks 1 2 3 4 5 6] [--validate]

Only numpy / scipy / pandas / scikit-learn are needed (no surprise / implicit).

Section map (see writeup.txt for the short description):
    Task 1  rating prediction           -> task1()   biases + ALS latent factors + item/user kNN residuals,
                                                       stacked with gradient boosting
    Task 2  interaction prediction      -> task2()   item/user kNN co-occurrence scores + popularity, pairwise GBM
    Task 3  rating prediction + time    -> task3()   same as task 1 plus temporal-neighbour features
    Task 4  interaction + time          -> task4()   task 2 features + item popularity at time t +
                                                       similarity to the user's temporally-adjacent items
    Task 5  next-item prediction        -> task5()   co-occurrence + item->item transition counts from the user's
                                                       most recent items + popularity around the last timestamp
    Task 6  time-delta prediction       -> task6()   L1 gradient boosting on the user's delta history, the
                                                       dataset end-time (censoring) and the next item's timing

Note on ratings: a rating of 0 means "not rated". Zeros are never used as rating targets (rating models are fit and
validated on rated rows only), but zero rows are kept as implicit interactions (a review without a rating is still an
interaction) and the per-user / per-item fraction of zeros is used as a feature.
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import KFold, GroupKFold

# Baseline performance (public leaderboard) used for the "+2%" homework-3 check
THRESHOLDS = {"task1": 0.7429, "task2": 0.8716, "task3": 0.9820, "task4": 0.8036, "task5": 0.7837, "task6": 13563799}

TS_LO, TS_HI = 0.0, 2.3e9
ZERO_AWARE = {}   # optional alternative rating predictions: expected value if 'not rated' rows are scored as 0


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


def item_knn_scores(X, pu, pi, ipow=0.75, chunk=1500, Xq=None):
    """score(u,i) = sum_{j in I_u} q_uj * co(i,j) / (n_i^a n_j^a)   (item-item cosine-like similarity).
    X: users x items binary csr; Xq: optional matrix of per-(user,item) query weights (e.g. rating residuals)."""
    n_i = np.asarray(X.sum(0)).ravel().clip(1)
    A = X.multiply(1.0 / n_i ** ipow).tocsr().astype(np.float32)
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

    rng = np.random.default_rng(seed)
    stack = rng.random(len(r)) < 0.12  # held out to train the second-level model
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
    cnt_u, cnt_i = np.bincount(ua, minlength=nU), np.bincount(ia, minlength=nI)
    su, si = np.bincount(ua, weights=ra, minlength=nU), np.bincount(ia, weights=ra, minlength=nI)
    su2, si2 = np.bincount(ua, weights=ra ** 2, minlength=nU), np.bincount(ia, weights=ra ** 2, minlength=nI)
    mu_u, mu_i = su / cnt_u.clip(1), si / cnt_i.clip(1)
    sd_u = np.sqrt((su2 / cnt_u.clip(1) - mu_u ** 2).clip(0))
    sd_i = np.sqrt((si2 / cnt_i.clip(1) - mu_i ** 2).clip(0))
    all_u, all_i = np.bincount(u[allb], minlength=nU), np.bincount(i[allb], minlength=nI)
    zero_u = 1 - cnt_u / all_u.clip(1)  # fraction of the user's / item's interactions without a rating
    zero_i = 1 - cnt_i / all_i.clip(1)
    if use_time:
        tc = clipts(ta)
        tfirst, tlast = np.full(nU, np.inf), np.full(nU, -np.inf)
        np.minimum.at(tfirst, ua, tc)
        np.maximum.at(tlast, ua, tc)
        TNu = TimeNeighbors(ua, ta, [ra, res])
        TNi = TimeNeighbors(ia, ta, [ra, res])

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
    ys = r[sm]
    isr = ys > 0
    make = lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                                 min_samples_leaf=50, l2_regularization=1.0)
    makec = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=31,
                                                   min_samples_leaf=50, l2_regularization=1.0)
    score = None
    if validate:
        oof = np.zeros(len(ys))
        p0 = np.zeros(len(ys))
        for trn, val in KFold(4, shuffle=True, random_state=0).split(Fs):
            oof[val] = make().fit(Fs[trn][isr[trn]], ys[trn][isr[trn]]).predict(Fs[val])
            p0[val] = makec().fit(Fs[trn], ~isr[trn]).predict_proba(Fs[val])[:, 1]
        oof = oof.clip(1, 5)
        score = float(np.mean((oof[isr] - ys[isr]) ** 2))
        log("  validation MSE (rated rows only, as on the leaderboard): %.4f" % score)
        log("  validation MSE counting 'not rated' rows as 0:  clipped %.4f | zero-aware %.4f"
            % (np.mean((oof - ys) ** 2), np.mean(((1 - p0) * oof - ys) ** 2)))
    model = make().fit(Fs[isr], ys[isr])
    clf = makec().fit(Fs, ~isr)
    log("  features for the test set ...")
    Ft = feats(tu, ti, tts)
    pred = model.predict(Ft).clip(1, 5)
    ZERO_AWARE[len(ZERO_AWARE)] = (1 - clf.predict_proba(Ft)[:, 1]) * pred   # for scorers that count unrated rows as 0
    return pred, score


def task1(train, test, validate=True):
    return rating_task(train, test, use_time=False, validate=validate)


def task3(train, test, validate=True):
    return rating_task(train, test, use_time=True, validate=validate)


# ----------------------------------------------------------------------------------------------------------
# Tasks 2, 4, 5: choose which of two items is the true interaction
# ----------------------------------------------------------------------------------------------------------
class PairContext:
    """Everything derived from a set of observed interactions that is needed to score (user, item) pairs."""

    def __init__(self, u, i, ts, nU, nI, kind):
        self.kind, self.nU, self.nI = kind, nU, nI
        self.u, self.i, self.ts = u, i, ts
        self.X = csr(u, i, nU, nI)
        self.pop = np.bincount(i, minlength=nI).astype(np.float64)
        if kind in (2, 4):
            self.XT = self.X.T.tocsr()
        if kind in (4, 5):
            self.TNi = TimeNeighbors(i, ts, [ts])
            n_i = self.pop.clip(1)
            self.AT = self.X.multiply(1.0 / n_i ** 0.75).tocsr().astype(np.float32).T.tocsr()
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

    def cosrows(self, a, b):
        return np.asarray(self.AT[a].multiply(self.AT[b]).sum(1)).ravel()

    def features(self, qu, qi, qt=None):
        k = self.kind
        chunk = 1500 if k != 5 else 600
        cols = [item_knn_scores(self.X, qu, qi, ip, chunk=chunk) for ip in (0.6, 0.75, 0.9)]
        cols.append(np.log(self.pop[qi] + 1))
        if k in (2, 4):
            cols += [item_knn_scores(self.XT, qi, qu, ip) for ip in (0.5, 0.75)]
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
        score = float(np.mean(accs))
        log("  validation accuracy: %.4f" % score)
    model = fit_pair_model(Fp, Fn)

    # ---- score the test pairs with the context built from ALL training interactions
    log("  features for the test pairs ...")
    ctx = PairContext(u, i, ts, nU, nI, kind)
    tt = test.timestamp.values.astype(np.float64) if kind == 4 else None
    F1, F2 = ctx.features(tu, ti1, tt), ctx.features(tu, ti2, tt)
    first = prefer_first(model, F1, F2)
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
    hist = np.column_stack([ts, T_END - ts, pos + 1, ts - tfirst, (ts - tfirst) / np.maximum(pos, 1), Lm[:, 0], Lm[:, 1],
                            Lm[:, 2], med3, med5, mean_ld, std_ld, cmax, cmin, rmean, r])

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
        IF = np.zeros((len(rows), 8))
        fo = fold[u[rows]]
        for f in (0, 1):
            m = fo == f
            IF[m] = item_feats(nxt_item_all[rows[m]], ts[rows[m]], f)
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
    IF = item_feats(ti, ts[last_row], "all")
    Ft = np.column_stack([hist[last_row], IF, np.ones(len(tu))])
    return np.expm1(model.predict(Ft)).clip(0, None), score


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


def run_task(t, data_dir, out_dir, validate=True):
    trainf, testf, fn, col = TASKS[t]
    log("Task %d: loading data" % t)
    train = pd.read_csv(os.path.join(data_dir, trainf))
    test = pd.read_csv(os.path.join(data_dir, testf))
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
    log("Task %d done -> %s (validation: %s, baseline: %s)" % (t, path, score, THRESHOLDS["task%d" % t]))
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=".")
    ap.add_argument("--out", default=".")
    ap.add_argument("--tasks", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--validate", action="store_true", help="also report held-out validation scores")
    a = ap.parse_args()
    scores = {}
    for t in a.tasks:
        scores[t] = run_task(t, a.data, a.out, a.validate)
    print(scores)


if __name__ == "__main__":
    main()
