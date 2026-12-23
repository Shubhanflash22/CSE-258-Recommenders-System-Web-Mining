"""07 - Ablations and feature importance (these do not depend on the headline model).

  B.  Ridge ablation: which feature groups help; weighted history vs plain 5-race windows; short vs long windows.
  B2. The same question for LightGBM (absolute-error loss) under rolling validation, and feature importance by group.

Writes to Output/tables and Output/figures.
Run:  python 07_ablation.py      (needs 05_tune_features.py; about 5 minutes)
"""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from feature_lib import FEATURES, PRACTICE_COLS, SPRINT_COLS
from eval_lib import evaluate
from model_lib import train_rows, fit_ridge
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.alpha": .3})

feats = pd.read_csv(FEATURE_DIR / "features_tuned.csv")
alpha = json.load(open(FEATURE_DIR / "best_params.json"))["ridge_alpha"]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
def save(t, name, idx=True): t.to_csv(TABLE_DIR / name, index=idx)
def savefig(name): plt.tight_layout(); plt.savefig(FIG_DIR / name, dpi=160); plt.close(); print("saved figure", name)

# ======================= B. ablations =======================
G = {"known pre-race": ["grid", "quali_filled", "grid_minus_quali", "pit_lane_start"],
     "constructor form": [c for c in FEATURES if c.startswith("con_") and c not in ("con_mech_l", "con_trk_dev")],
     "driver form": [c for c in FEATURES if c.startswith(("drv_fin", "drv_quali"))],
     "teammate gap": [c for c in FEATURES if c.startswith("tm_gap")],
     "racecraft": [c for c in FEATURES if c.startswith("gain")],
     "history / cold start": ["drv_hist_w_l", "n_prior_races_drv", "is_new_to_team", "season_round"],
     "DNF risk": ["drv_dnf_l", "drv_crash_l", "con_mech_l"],
     "circuit": ["trk_street", "trk_overtake", "trk_dnf", "drv_trk_dev", "con_trk_dev"],
     "qualifying pace": ["q1_gap_pct", "q_gap_pct", "q_depth", "team_q1_gap_best", "drv_vs_tm_q1", "gap_ahead_pct", "gap_behind_pct"],
     "practice pace": list(PRACTICE_COLS),
     "sprint weekend": list(SPRINT_COLS)}
assert sorted(sum(G.values(), [])) == sorted(FEATURES)
form = [c for c in FEATURES if c not in G["known pre-race"] + G["history / cold start"] + G["DNF risk"] + G["circuit"] + G["qualifying pace"] + G["practice pace"] + G["sprint weekend"] and c.endswith(("_s", "_m", "_l"))]
E = {"Full model": FEATURES, "Grid only": ["grid"], "Known pre-race only": G["known pre-race"]}
acc = list(G["known pre-race"])
for g in ("constructor form", "driver form", "teammate gap", "racecraft", "DNF risk", "circuit", "qualifying pace", "practice pace", "sprint weekend"):
    acc = acc + G[g]; E[f"Known + ... + {g}"] = list(acc)
for g in G:
    E[f"Full minus {g}"] = [c for c in FEATURES if c not in G[g]]
E["Full minus long-window form"] = [c for c in FEATURES if not (c in form and c.endswith("_l"))]
E["Full minus short-window form"] = [c for c in FEATURES if not (c in form and c.endswith("_s"))]
E["Full minus medium-window form"] = [c for c in FEATURES if not (c in form and c.endswith("_m"))]
E["Known + plain 5-race means (unweighted)"] = G["known pre-race"] + ["bl_drv5", "bl_con5"]
E["Known + weighted constructor & driver form"] = G["known pre-race"] + G["constructor form"] + G["driver form"]

rows = []
for name, cols in E.items():
    r = {"experiment": name, "n_features": len(cols)}
    for sp, fit_on in (("val", ["train"]), ("test", ["train", "val"])):
        m = fit_ridge(train_rows(feats, fit_on), cols, alpha)
        d = feats[feats.split == sp].copy(); d["p"] = m.predict(d[cols])
        e = evaluate(d, "p")
        r.update({f"{sp}_mae": e["mae_all"], f"{sp}_mae_fin": e["mae_finishers"], f"{sp}_spearman": e["spearman_per_race"],
                  f"{sp}_podium_auc": e["podium_auc"]})
    rows.append(r)
abl = pd.DataFrame(rows).round(4); save(abl, "ablation.csv", idx=False)
print("\n=== B. ABLATION (ridge; val = fit 2014-23, test = fit 2014-24) ===")
print(abl[["experiment", "n_features", "val_mae", "test_mae", "val_mae_fin", "test_mae_fin", "test_spearman", "test_podium_auc"]].to_string(index=False))

order = abl.sort_values("test_mae_fin", ascending=False)
fig, ax = plt.subplots(figsize=(9, 7)); y = np.arange(len(order)); h = 0.38
ax.barh(y - h / 2, order.val_mae_fin, h, label="Validation 2024", color="tab:blue")
ax.barh(y + h / 2, order.test_mae_fin, h, label="Test 2025", color="tab:orange")
ax.set_yticks(y); ax.set_yticklabels(order.experiment); ax.set_xlim(order[["val_mae_fin", "test_mae_fin"]].min().min() - 0.15, order[["val_mae_fin", "test_mae_fin"]].max().max() + 0.1)
ax.axvline(feats[(feats.split == "test") & feats.finished.astype(bool)].eval("abs(grid - y_pos)").mean(), color="tab:orange", ls="--", lw=1)
ax.axvline(feats[(feats.split == "val") & feats.finished.astype(bool)].eval("abs(grid - y_pos)").mean(), color="tab:blue", ls="--", lw=1)
ax.set_xlabel("MAE on finishers (dashed = finish = grid baseline)"); ax.set_title("Ablation: what each feature group adds"); ax.legend()
savefig("ablation_mae.png")

# ---- B2. same question for the strongest model family (LightGBM, absolute-error loss), rolling validation 2019-2024 ----
from model_lib import rows_before, fit_position, fin_mae
from config import CV_SEASONS
lg = dict(leaves=8, n=500, obj="l1")
E2 = {"Full model": FEATURES, "Full minus practice pace": [c for c in FEATURES if c not in G["practice pace"]],
      "Full minus sprint weekend": [c for c in FEATURES if c not in G["sprint weekend"]],
      "Full minus practice and sprint": [c for c in FEATURES if c not in G["practice pace"] + G["sprint weekend"]],
      "Full minus qualifying pace": [c for c in FEATURES if c not in G["qualifying pace"]],
      "Full minus qualifying, practice, sprint": [c for c in FEATURES if c not in G["qualifying pace"] + G["practice pace"] + G["sprint weekend"]]}
rows = []
for name, cols in E2.items():
    sc = [fin_mae(fit_position("lgbm", rows_before(feats, y), lg, features=cols).predict(feats[feats.season == y]), feats[feats.season == y]) for y in CV_SEASONS]
    rows.append({"experiment": name, "n_features": len(cols), "cv_mae_fin": np.mean(sc), **{f"mae_{y}": v for y, v in zip(CV_SEASONS, sc)}})
abl2 = pd.DataFrame(rows).round(4); save(abl2, "ablation_lightgbm_rolling.csv", idx=False)
print("\n=== B2. ABLATION, LightGBM L1, rolling validation 2019-2024 (finisher MAE) ===")
print(abl2.to_string(index=False))
# feature importance by group (LightGBM gain, fit on 2014-2024)
import lightgbm as lgb
mdl = lgb.LGBMRegressor(n_estimators=500, num_leaves=8, learning_rate=0.03, objective="l1", subsample=0.8, subsample_freq=1,
                        colsample_bytree=0.8, min_child_samples=30, n_jobs=2, random_state=SEED, verbose=-1,
                        importance_type="gain").fit(feats[feats.season <= 2024][FEATURES], feats[feats.season <= 2024].y_pos)
imp = pd.Series(mdl.feature_importances_, index=FEATURES); imp = imp / imp.sum()
gi = pd.Series({g: imp[c].sum() for g, c in G.items()}).sort_values(ascending=False).round(3)
save(gi.rename("share_of_gain"), "feature_group_importance.csv"); save(imp.sort_values(ascending=False).round(4).rename("share_of_gain"), "feature_importance.csv")
print("\nShare of LightGBM gain by feature group (fit 2014-2024):\n", gi.to_string())
fig, ax = plt.subplots(figsize=(7, 4)); gi.sort_values().plot.barh(ax=ax, color="tab:red"); ax.set_xlabel("share of total gain"); ax.set_title("What the model leans on (LightGBM gain by group)")
savefig("feature_group_importance.png")

