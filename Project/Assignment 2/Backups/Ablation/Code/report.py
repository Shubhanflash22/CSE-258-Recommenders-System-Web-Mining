"""Build the result files and leaderboards from everything finished so far. Safe to run at any time:  python report.py
Writes (in AB_RESULTS): ablation_mae.csv, ablation_exact.csv, leaderboard_mae.txt, leaderboard_exact.txt, group_effects_*.csv, family_best_*.csv"""
import json, time
import numpy as np, pandas as pd
from ab_config import *
import planner as pl
from ab_eval import BASELINE, cfg_id

SC = (2021, 2022, 2023, 2024, 2025)


def grid_baseline():
    from ab_eval import load_built
    b = load_built(); b = b[(b.season >= 2015) & (b.season <= 2024)]; out = {"mae": {}, "exact": {}}
    for s, g in b.groupby("season"):
        f = g.finished.astype(bool)
        out["mae"][s] = float(np.abs(g.grid - g.y_pos)[f].mean())
        out["exact"][s] = float(((g.grid == g.y_pos) & f).astype(float).groupby(g.race_id).sum().mean())
    return out


def rows_for(res, obj):
    rows = []
    for r in res.values():
        if obj not in r: continue
        c = r["cfg"]
        row = {"id": r["id"], "family": c["fam"], "target": c.get("target", "pos"), "seeds": c.get("seeds", 3), "groups": c["groups"], "dropped": ";".join(c.get("drop", [])),
               "added": ";".join(c.get("add", [])), "topk": c.get("topk"), "colfrac": c.get("colfrac"), "n_features": r.get("n_features"), "params": json.dumps(c.get("params", {}), sort_keys=True), "minutes": round((r.get("seconds") or 0) / 60, 2)}
        for Y in SC:
            s = r[obj].get(str(Y))
            if s:
                row[f"inner_{Y}"] = round(s["inner"], 4)
                if "holdout" in s: row[f"holdout_{Y}"] = round(s["holdout"], 4)
                if obj == "exact" and "inner_mae" in s: row[f"inner_mae_{Y}"] = round(s["inner_mae"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def build_reports(pool=None):
    pool = pool or pl.Pool(); res = {k: v for k, v in pool.refresh().items() if "error" not in v}
    if not res: return
    gb = grid_baseline(); stamp = time.strftime("%Y-%m-%d %H:%M")
    for obj in ("mae", "exact"):
        df = rows_for(res, obj)
        if df.empty: continue
        asc = obj == "mae"; df = df.sort_values("inner_2025", ascending=asc); df.to_csv(RESULTS / f"ablation_{obj}.csv", index=False)
        L = [f"=== {obj.upper()} objective: {len(df)} configurations evaluated, {stamp} ===",
             "(inner = validation seasons before the scope year only; holdout = the scope year itself, never used for choosing)\n", "TOP 15 on the final scope (inner folds 2015-2024):"]
        L.append(df.head(15)[["id", "family", "target", "seeds", "groups", "n_features", "inner_2025", "holdout_2024"]].to_string(index=False))
        fb = df.groupby("family", as_index=False).first().sort_values("inner_2025", ascending=asc)       # best configuration of every model family
        fb[["family", "id", "groups", "target", "inner_2025", "holdout_2024"]].to_csv(RESULTS / f"family_best_{obj}.csv", index=False)
        L.append("\nBEST OF EACH MODEL FAMILY:"); L.append(fb[["family", "groups", "target", "inner_2025", "holdout_2024"]].to_string(index=False))
        L.append("\nNESTED RESULT (winner chosen on the inner folds of each scope, scored on that scope's own year):")
        tab = []
        for Y in (2021, 2022, 2023, 2024):
            d = df.dropna(subset=[f"inner_{Y}", f"holdout_{Y}"]).sort_values(f"inner_{Y}", ascending=asc)
            if d.empty: continue
            w = d.iloc[0]; bs = d[(d.family == "lgbm") & (d.groups == "MPS") & (d.dropped == "") & (d.added == "") & (d.target == "pos") & (d.seeds == 3)
                    & (d.params == json.dumps(BASELINE["params"], sort_keys=True)) & d.topk.isna() & d.colfrac.isna()]
            tab.append({"year": Y, "winner": w["id"], "winner_family": w["family"], "winner_groups": w["groups"], "inner": w[f"inner_{Y}"], "holdout": w[f"holdout_{Y}"],
                        "baseline_holdout": bs[f"holdout_{Y}"].iloc[0] if len(bs) else np.nan, "grid_holdout": round(gb[obj][Y], 4)})
        if tab:
            t = pd.DataFrame(tab); L.append(t.to_string(index=False))
            L.append(f"mean holdout winner {t.holdout.mean():.4f} | baseline {t.baseline_holdout.mean():.4f} | grid {t.grid_holdout.mean():.4f}")
        # effect of every switch (25), from all baseline-LightGBM rows with 3 seeds, no single-feature edits and all columns of the switched-on groups
        f = df[(df.family == "lgbm") & (df.target == "pos") & (df.dropped == "") & (df.added == "") & (df.seeds == 3) & (df.params == json.dumps(BASELINE["params"], sort_keys=True))
               & df.topk.isna() & df.colfrac.isna()]
        if len(f) >= 500:
            X = np.array([[g in s for g in pl.SWITCHES] for s in f.groups], dtype=float); y = f.inner_2025.values.astype(float)
            beta = np.linalg.lstsq(np.c_[np.ones(len(X)), X], y, rcond=None)[0][1:]
            E = pd.DataFrame({"switch": list(pl.SWITCHES), "effect": beta, "mean_with": [y[X[:, i] == 1].mean() if (X[:, i] == 1).any() else np.nan for i in range(X.shape[1])],
                              "mean_without": [y[X[:, i] == 0].mean() if (X[:, i] == 0).any() else np.nan for i in range(X.shape[1])]}).round(4)
            E.to_csv(RESULTS / f"group_effects_{obj}.csv", index=False)
            L.append(f"\nEFFECT OF EACH SWITCH on the final scope (from {len(f)} combinations; "
                     + ("negative = lower MAE" if asc else "positive = more exact hits") + "):"); L.append(E.to_string(index=False))
        # number of columns: top-k by importance and random column fractions (LightGBM rows)
        c = df[(df.family == "lgbm") & df.topk.notna()]
        if len(c) >= 50:
            T = c.groupby("topk").inner_2025.agg(["count", "mean", "min"]).round(4); L.append("\nTOP-K COLUMNS (LightGBM rows; mean and best inner score on the final scope):"); L.append(T.to_string())
        c = df[(df.family == "lgbm") & df.colfrac.notna()]
        if len(c) >= 50:
            T = c.groupby("colfrac").inner_2025.agg(["count", "mean", "min"]).round(4); L.append("\nRANDOM COLUMN FRACTION (LightGBM rows):"); L.append(T.to_string())
        if df.n_features.notna().any():
            q = df[(df.family == "lgbm") & df.topk.isna() & df.colfrac.isna()].copy(); q["bin"] = pd.cut(q.n_features, [0, 40, 60, 80, 110, 150, 200, 300, 500])
            T = q.groupby("bin", observed=True).inner_2025.agg(["count", "mean", "min"]).round(4); L.append("\nBY NUMBER OF COLUMNS (LightGBM rows, all columns of the switched-on groups):"); L.append(T.to_string())
        (RESULTS / f"leaderboard_{obj}.txt").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    build_reports()
