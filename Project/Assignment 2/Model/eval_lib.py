"""Shared evaluation code (imported by 04, 05, 06, 07). Not run directly.

Position task : headline = MAE on FINISHERS (a driver who retires is shown as DNF and is not scored; nobody else is
                re-ranked). Also reported: MAE on all drivers, Spearman pooled, Spearman per race (finishers only).
Binary tasks  : AUC from the predicted position (lower = more likely), and precision/recall of the
                predicted top-k per race (k=3 podium, k=10 points). Predicted and actual sets have equal size k,
                so precision = recall; it is reported once as 'hit_rate_topk'.
Ties in predicted position are broken by grid slot (known before the race).
"""
import numpy as np, pandas as pd


def auc(y, score):
    """AUC via Mann-Whitney U with average ranks. score: higher = more likely positive."""
    y = np.asarray(y, dtype=float); s = pd.Series(np.asarray(score, dtype=float)).rank().values
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    return (s[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _per_race_spearman(d, pred):
    out = d.groupby("race_id").apply(lambda g: g[pred].rank().corr(g.y_pos.rank()), include_groups=False)
    return out.mean()


def _hit_rate(d, pred, y_col, k):
    hits = []
    for _, g in d.groupby("race_id"):
        top = g.sort_values([pred, "grid"]).head(k)
        hits.append(top[y_col].sum() / k)
    return float(np.mean(hits))


def exact_counts(d, pred, finishers_only=True):
    """Per race: how many drivers are predicted to within 0 / 1 / 2 places (prediction rounded to a whole position).
    finishers_only=True scores only drivers who finished (retirements are shown as DNF and not scored).
    Returns the mean over races of the three counts, plus the mean number of scored drivers per race."""
    x = d[d.finished.astype(bool)] if finishers_only else d
    e = (np.round(x[pred].astype(float)) - x.y_pos).abs()
    g = x.assign(h0=e <= 0, h1=e <= 1, h2=e <= 2).groupby("race_id")[["h0", "h1", "h2"]].sum()
    return {"exact": g.h0.mean(), "within1": g.h1.mean(), "within2": g.h2.mean(), "scored_per_race": x.groupby("race_id").size().mean()}


def evaluate(d, pred):
    """d: rows of one split with y_pos, y_podium, y_top10, finished, race_id, grid and a prediction column `pred`."""
    f = d[d.finished]
    return {
        "mae_all": (d[pred] - d.y_pos).abs().mean(),
        "mae_finishers": (f[pred] - f.y_pos).abs().mean(),
        "exact_hits_fin": exact_counts(d, pred)["exact"], "within1_fin": exact_counts(d, pred)["within1"],
        "within2_fin": exact_counts(d, pred)["within2"],
        "spearman_pooled": d[pred].rank().corr(d.y_pos.rank()),
        "spearman_per_race": _per_race_spearman(f, pred),
        "podium_auc": auc(d.y_podium, -d[pred]),
        "podium_hit_rate_top3": _hit_rate(d, pred, "y_podium", 3),
        "top10_auc": auc(d.y_top10, -d[pred]),
        "top10_hit_rate_top10": _hit_rate(d, pred, "y_top10", 10),
    }


def evaluate_splits(feats, preds, splits=("val", "test")):
    """preds: list of prediction column names. Returns a tidy DataFrame (rows: model x split)."""
    rows = []
    for sp in splits:
        d = feats[feats.split == sp]
        for p in preds:
            rows.append({"model": p, "split": sp, **evaluate(d, p)})
    return pd.DataFrame(rows).round(4)
