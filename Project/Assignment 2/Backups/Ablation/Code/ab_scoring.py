"""Score one set of out-of-fold predictions under BOTH objectives (mae and exact), for every search scope.

A scope Y (2021..2024, or 2025 = 'final') uses the validation seasons 2015..Y-1 as 'inner' data: all search decisions and the
anchor parameters use only those. For Y <= 2024 the season Y itself is the nested hold-out: it is scored but never used to choose.
"""
import numpy as np, pandas as pd

K_MAE, W_MAE = (3, 4, 6, 8, 12, 19), tuple(np.round(np.arange(0.1, 1.01, 0.1), 2))
K_EX, W_EX = (6, 12, 19, 40), (0.6, 0.8, 1.0)


def anchor(pred, grid, w1, K):
    w = w1 * np.maximum(0.0, 1.0 - (grid - 1.0) / K)
    return w * grid + (1 - w) * pred


def finalize_exact(pred, race_codes, n_field, grid):
    """Round, then resolve clashes: singles keep their slot; clashing drivers take the nearest free slots in order of the
    unrounded prediction (grid breaks ties). Same rule as Model/exact/objective.py."""
    k = np.clip(np.round(pred), 1, n_field); out = k.copy()
    order = np.argsort(race_codes, kind="stable"); rc = race_codes[order]
    bounds = np.flatnonzero(np.r_[True, rc[1:] != rc[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]; n = len(idx); kk = k[idx]
        if len(np.unique(kk)) == n: continue
        r, g = pred[idx], grid[idx]; used, res = set(), np.zeros(n)
        for slot in sorted(set(kk), key=lambda x: (np.sum(kk == x) > 1, x)):
            mem = np.where(kk == slot)[0]; mem = mem[np.lexsort((g[mem], r[mem]))]
            free = sorted((x for x in range(1, n + 1) if x not in used), key=lambda x: (abs(x - slot), x))[:len(mem)]
            for i, f in zip(mem, sorted(free)): res[i] = f
            used.update(free)
        out[idx] = res
    return out


def _per_race_hits(final, rc, y, fin):
    hit = ((final == y) & fin).astype(float)
    return float(np.bincount(rc, weights=hit).sum() / (np.bincount(rc).clip(min=1) > 0).sum())


def season_tables(P):
    """P: DataFrame [season, race_id, finished, y_pos, grid, pred]. Returns loss matrices per combo x season."""
    seasons = sorted(P.season.unique()); out = {"seasons": seasons}
    fin_all = P.finished.values.astype(bool)
    mae = {}; ex = {}; ex_mae = {}
    idx = {s: np.where(P.season.values == s)[0] for s in seasons}
    raw = {s: float(np.abs(P.pred.values[idx[s]] - P.y_pos.values[idx[s]])[fin_all[idx[s]]].mean()) for s in seasons}
    for K in K_MAE:
        for w1 in W_MAE:
            a = anchor(P.pred.values, P.grid.values.astype(float), w1, K)
            mae[(K, w1)] = {s: float(np.abs(a[idx[s]] - P.y_pos.values[idx[s]])[fin_all[idx[s]]].mean()) for s in seasons}
    rc_all = pd.factorize(P.race_id.values)[0]; nf = P.groupby("race_id").grid.transform("size").values.astype(float)
    for K in K_EX:
        for w1 in W_EX:
            a = anchor(P.pred.values, P.grid.values.astype(float), w1, K)
            ex[(K, w1)], ex_mae[(K, w1)] = {}, {}
            for s in seasons:
                i = idx[s]; f = finalize_exact(a[i], pd.factorize(P.race_id.values[i])[0], nf[i], P.grid.values[i].astype(float))
                y, fi = P.y_pos.values[i], fin_all[i]; rcs = pd.factorize(P.race_id.values[i])[0]
                hits = ((f == y) & fi).astype(float)
                ex[(K, w1)][s] = float(np.bincount(rcs, weights=hits).mean())
                ex_mae[(K, w1)][s] = float(np.abs(f - y)[fi].mean())
    out.update(mae=mae, exact=ex, exact_mae=ex_mae, raw=raw)
    return out


def scope_scores(T, Y, objective):
    """objective 'mae' (lower better) or 'exact' (higher better). Returns dict(inner, holdout, inner_by_season, params)."""
    M = T[objective]; sg = 1.0 if objective == "mae" else -1.0
    inner = [s for s in T["seasons"] if s < Y]
    if len(inner) < 2: return None
    best = lambda S: min(M, key=lambda c: sg * np.mean([M[c][s] for s in S]))
    per = []
    for s in inner:
        c = best([x for x in inner if x != s]); per.append(M[c][s])
    c_all = best(inner)
    res = {"inner": float(np.mean(per)), "inner_by_season": [float(x) for x in per], "params": {"K": int(c_all[0]), "w1": float(c_all[1])}}
    if Y in T["seasons"] and Y <= 2024:
        res["holdout"] = float(M[c_all][Y])
        if objective == "exact": res["holdout_mae"] = float(T["exact_mae"][c_all][Y])
    if objective == "exact": res["inner_mae"] = float(np.mean([T["exact_mae"][best([x for x in inner if x != s])][s] for s in inner]))
    return res


def score_all(P, scopes=(2021, 2022, 2023, 2024, 2025)):
    T = season_tables(P)
    out = {"raw_mae_by_season": {int(s): v for s, v in T["raw"].items()}}
    for obj in ("mae", "exact"):
        out[obj] = {str(Y): scope_scores(T, Y, obj) for Y in scopes}
    return out
