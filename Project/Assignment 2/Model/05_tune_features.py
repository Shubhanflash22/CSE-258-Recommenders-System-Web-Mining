"""05 - Tune the feature settings (half-lives, season discounts) and the ridge penalty with rolling-origin validation.

For each validation season y in 2019..2024, models are fit on every model-era season BEFORE y and scored on y (headline
score: MAE on finishers). The settings with the best average over those six seasons win. One validation year (24 races)
is too noisy to choose among 80+ settings; six years of rolling folds is much steadier. 2025 is never touched.

Ridge is the yardstick here because it is fast; every model in 06 then uses the features built with the winning settings.

Run:  python 05_tune_features.py       (about 10-15 minutes)
Needs: pip install pandas numpy scikit-learn
"""
import itertools, json, time, warnings
import numpy as np, pandas as pd
from config import *
from feature_lib import load_base, build_features, FEATURES, DEFAULT_PARAMS
from model_lib import rows_before, fit_ridge, fin_mae
warnings.filterwarnings("ignore")

base = load_base()
GRID = dict(h_short=[2, 4, 6], h_mid=[8, 12], h_long=[20, 40, 80], c_con=[0.3, 0.5], c_drv=[0.7, 0.9])   # three history windows
ALPHAS = [1, 10, 100, 300]
rows, t0 = [], time.time()
combos = list(itertools.product(*GRID.values()))
print(f"Tuning {len(combos)} feature settings x {len(ALPHAS)} ridge alphas, rolling validation {CV_SEASONS[0]}-{CV_SEASONS[-1]} ...")
for i, vals in enumerate(combos, 1):
    params = dict(zip(GRID, vals))
    f = build_features(base, params)
    folds = [(rows_before(f, y), f[f.season == y]) for y in CV_SEASONS]
    for a in ALPHAS:
        s = [fin_mae(fit_ridge(tr, alpha=a).predict(va[FEATURES]), va) for tr, va in folds]
        rows.append({**params, "alpha": a, "cv_mae_fin": float(np.mean(s)), **{f"mae_{y}": v for y, v in zip(CV_SEASONS, s)}})
    if i % 20 == 0: print(f"  {i}/{len(combos)}  ({time.time() - t0:.0f}s)")
tune = pd.DataFrame(rows).sort_values("cv_mae_fin").reset_index(drop=True)
tune.to_csv(TABLE_DIR / "tuning_results.csv", index=False)
best = tune.iloc[0]
params = {k: float(best[k]) for k in GRID}; alpha = float(best["alpha"])
print(f"done in {time.time() - t0:.0f}s. Mean finishers MAE over {len(CV_SEASONS)} folds: best {best.cv_mae_fin:.3f} | "
      f"median {tune.cv_mae_fin.median():.3f} | worst {tune.cv_mae_fin.max():.3f}")
print("Best settings:", params, "ridge alpha", alpha)
print("Top 5:\n", tune.head(5).round(3).to_string(index=False))
json.dump({**params, "k_prior": DEFAULT_PARAMS["k_prior"], "ridge_alpha": alpha}, open(FEATURE_DIR / "best_params.json", "w"), indent=2)
feats = build_features(base, params)
feats.to_csv(FEATURE_DIR / "features_tuned.csv", index=False)
print("Saved best_params.json and features_tuned.csv", feats.shape)

# ---------- how many past races? one window at a time ----------
# Ridge on  grid + qualifying position + (driver mean finish, team mean finish) over ONE window, rolling validation.
#   plain N : unweighted mean of the last N races (N = 1 ... 30)
#   half-life h : exponentially weighted mean, weight 0.5 ** (races_ago / h), all seasons (no season discount)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
rows = []
def cv_score(f, cols):
    return float(np.mean([fin_mae(fit_ridge(rows_before(f, y), cols, 30).predict(f[f.season == y][cols]), f[f.season == y]) for y in CV_SEASONS]))
b0 = base.sort_values(["ord", "driver_id"]).reset_index(drop=True)
team = b0.groupby(["team_key", "ord"]).pos.mean().reset_index().sort_values(["team_key", "ord"])
ref = build_features(base, params)[["race_id", "driver_id", "team_key", "ord", "season", "y_pos", "finished", "grid", "quali_filled", "split", "warmup"]]
for N in (1, 2, 3, 5, 8, 12, 20, 30):
    d = b0.assign(w=b0.groupby("driver_id").pos.transform(lambda x: x.shift(1).rolling(N, min_periods=1).mean()))[["race_id", "driver_id", "w"]]
    t = team.assign(tw=team.groupby("team_key").pos.transform(lambda x: x.shift(1).rolling(N, min_periods=1).mean()))
    f = ref.merge(d, on=["race_id", "driver_id"]).merge(t[["team_key", "ord", "tw"]], on=["team_key", "ord"], how="left")
    f[["w", "tw"]] = f[["w", "tw"]].fillna(10.5)
    rows.append(dict(kind="plain last-N races", window=N, cv_mae_fin=cv_score(f, ["grid", "w", "tw"])))
for h in (1, 2, 3, 5, 8, 12, 20, 40):
    f = build_features(base, dict(h_short=h, h_mid=h, h_long=h, c_con=1.0, c_drv=1.0))
    rows.append(dict(kind="weighted, half-life (races)", window=h, cv_mae_fin=cv_score(f, ["grid", "drv_fin_s", "con_fin_s"])))
f = build_features(base, params)
rows.append(dict(kind="reference: grid only", window=0, cv_mae_fin=cv_score(f, ["grid"])))
ws = pd.DataFrame(rows).round(4); ws.to_csv(TABLE_DIR / "window_sweep.csv", index=False)
print("\nHow many past races? (ridge, grid + driver + team form over one window, rolling CV finisher MAE)\n", ws.to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4))
for kind, c in (("plain last-N races", "tab:blue"), ("weighted, half-life (races)", "tab:red")):
    d = ws[ws.kind == kind]; ax.plot(d.window, d.cv_mae_fin, "o-", color=c, label=kind)
ax.axhline(ws[ws.kind == "reference: grid only"].cv_mae_fin.iloc[0], color="0.5", ls="--", label="grid only")
ax.set_xscale("log"); ax.set_xlabel("window size (races, log scale)"); ax.set_ylabel("rolling CV MAE on finishers"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("How many past races should the form features use?")
plt.tight_layout(); plt.savefig(FIG_DIR / "window_sweep.png", dpi=160); plt.close(); print("saved window_sweep.png / window_sweep.csv")
