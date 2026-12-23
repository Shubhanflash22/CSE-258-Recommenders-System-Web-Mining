"""08 - Extra experiments that were tried on top of the main model. Most did NOT help; the table is the evidence.

All scores are MAE on finishers over the rolling validation seasons 2019-2024 (train on every earlier season, score on the
next one), averaged over 3 random seeds. 2025 is never used here.

  A. Position inside the race's field: percentile rank (_rk) and difference to the field median (_dm) of the main features.
  B. Wet / unusual-conditions proxy: weekend fastest times vs the circuit's earlier visits (wet_q, wet_fp, q_vs_fp).
  C. Recency weights in training: a season t years older than the validation season counts rho ** t.
  D. Seeds: averaging 1, 3 or 5 seeds.
  E. Calibrating predictions by binned medians (stretch the extremes).
  F. Anchoring to the starting grid: the one change that helped (used in step 09_headline.py).

Run:  python 10_extra_experiments.py      (about 5 minutes; needs 05_tune_features.py to have run)
"""
import warnings
import numpy as np, pandas as pd
from config import *
from feature_lib import FEATURES, EXTRA_COLS, REL_RK, REL_DM, WET_COLS
from model_lib import rows_before, fit_position, fin_mae
warnings.filterwarnings("ignore")

f = pd.read_csv(FEATURE_DIR / "features_tuned.csv")
MODELS = {"LightGBM": ("lgbm", dict(leaves=4, n=200, obj="l1")), "CatBoost": ("catboost", dict(depth=3, n=300)),
          "XGBoost": ("xgb", dict(depth=3, n=200, obj="reg:absoluteerror"))}
rows = []


def cv(fam, hp, cols=FEATURES, seeds=3):
    s = []
    for y in CV_SEASONS:
        tr, va = rows_before(f, y), f[f.season == y]
        p = np.mean([fit_position(fam, tr, hp, features=cols, seed=SEED + k).predict(va) for k in range(seeds)], axis=0)
        s.append(fin_mae(p, va))
    return float(np.mean(s))


def log(group, name, model, score):
    rows.append({"group": group, "variant": name, "model": model, "cv_mae_fin": round(score, 4)}); print(f"  {group:22s} {name:26s} {model:9s} {score:.4f}")


for label, (fam, hp) in MODELS.items():
    if label == "XGBoost":
        for rho in (1.0, 0.9, 0.8, 0.7): log("C recency weights", f"rho = {rho}", label, cv(fam, {**hp, "rho": rho}))
        continue
    log("main model features", "FEATURES (56)", label, cv(fam, hp))
    log("A field position", "+ percentile ranks", label, cv(fam, hp, FEATURES + REL_RK))
    log("A field position", "+ difference to median", label, cv(fam, hp, FEATURES + REL_DM))
    log("A field position", "+ both", label, cv(fam, hp, FEATURES + REL_RK + REL_DM))
    log("B wet proxy", "+ wet_q, wet_fp, q_vs_fp", label, cv(fam, hp, FEATURES + WET_COLS))
    for rho in (0.9, 0.8, 0.7): log("C recency weights", f"rho = {rho}", label, cv(fam, {**hp, "rho": rho}))
    for n in (1, 5): log("D seeds", f"{n} seed(s) (default is 3)", label, cv(fam, hp, seeds=n))

# ---- E / F need out-of-fold predictions of one model (CatBoost) ----
fam, hp = MODELS["CatBoost"]
oof = pd.Series(index=f.index, dtype=float)
for y in CV_SEASONS:
    tr, va = rows_before(f, y), f[f.season == y]
    oof[va.index] = np.mean([fit_position(fam, tr, hp, seed=SEED + k).predict(va) for k in range(3)], axis=0)
f["oof"] = oof; d = f[f.season.isin(CV_SEASONS)]


def fit_cal(p, y, nb=20):
    q = np.unique(np.quantile(p, np.linspace(0, 1, nb + 1))); idx = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
    ok = [i for i in range(len(q) - 1) if (idx == i).any()]
    return np.array([p[idx == i].mean() for i in ok]), np.maximum.accumulate(np.array([np.median(y[idx == i]) for i in ok]))


sc = []
for y in CV_SEASONS[1:]:
    tr, va = d[d.season < y], d[d.season == y]
    c = fit_cal(tr.oof.values, tr.y_pos.values); sc.append((fin_mae(va.oof.values, va), fin_mae(np.interp(va.oof.values, *c), va)))
log("E calibration", "none (2020-24)", "CatBoost", np.mean([a for a, _ in sc])); log("E calibration", "binned-median map (2020-24)", "CatBoost", np.mean([b for _, b in sc]))


def anchor(df, w1, K):
    w = w1 * np.clip(1 - (df.grid.values - 1) / K, 0, 1); return w * df.grid.values + (1 - w) * df.oof.values


log("F grid anchor", "none", "CatBoost", fin_mae(d.oof.values, d))
for K, w1 in ((3, 0.5), (8, 0.7), (12, 0.5)): log("F grid anchor", f"K = {K}, w1 = {w1} (in-sample)", "CatBoost", fin_mae(anchor(d, w1, K), d))

pd.DataFrame(rows).to_csv(TABLE_DIR / "extra_experiments.csv", index=False)
print("\nSaved", TABLE_DIR / "extra_experiments.csv")
