"""09 - Choose the headline model and write its predictions and metrics.

Reads the candidate predictions written by 06_model_sweep.py (every model and ensemble, out-of-fold for 2019-2024 and
refit-on-2014-2024 for 2025) and applies the objective in objective.py:

  1. each candidate is scored on the six rolling validation seasons with the MAE loss
  2. each candidate also gets a grid-anchored variant (w1, K chosen on the other seasons only, so its score is honest;
     for 2025 they are chosen on all six rolling seasons) and a 'ranked' variant (unique 1..N order inside each race)
  3. the headline is the candidate with the best mean rolling score; 2025 is never used to choose anything
  4. hindsight order: the headline predictions of the drivers who finished, re-ranked 1..n with the retirees removed.
     This is NOT a prediction (it uses who retired); it measures what not knowing the retirements costs.

Writes to Output: predictions/model_predictions.csv, tables/position_metrics.csv, model_comparison.csv,
cv_rolling_scores.csv, hindsight_metrics.csv, binary_metrics.csv, headline.json
"""
import json, warnings
import numpy as np, pandas as pd
from config import *
from eval_lib import evaluate_splits, exact_counts
from model_lib import rank_within_race
warnings.filterwarnings("ignore")

import objective as obj
print(f"Objective: {obj.TITLE}")

cand = pd.read_csv(PRED_DIR / "model_candidates.csv")
meta = json.load(open(FEATURE_DIR / "best_models.json"))
names = list(meta["families"]) + list(meta["ensembles"])
cv_mask = cand.season.isin(CV_SEASONS).values
te_mask = (cand.split == "test").values
assert cand.loc[cv_mask | te_mask, [f"pred_{c}" for c in names]].notna().all().all(), "candidate predictions missing"
cv, te = cand[cv_mask], cand[te_mask]


def anchor(pred, grid, w1, K):
    w = w1 * np.clip(1 - (np.asarray(grid, float) - 1) / K, 0, 1)
    return w * np.asarray(grid, float) + (1 - w) * np.asarray(pred, float)


def fit_anchor(pred, rows):
    best = (np.inf, None)
    for K in obj.ANCHOR_K:
        for w1 in obj.ANCHOR_W:
            m = obj.loss(obj.finalize(anchor(pred, rows.grid.values, w1, K), rows), rows)
            if m < best[0] - 1e-12: best = (m, (float(w1), int(K)))
    return best[1]


# ---------------- unrounded predictions of every variant, on the rolling rows and the 2025 rows ----------------
unr = {}                                   # variant -> Series over cand rows (NaN outside the rolling and test seasons)
anchor_params = {}
for c in names:
    raw = cand[f"pred_{c}"].astype(float)
    unr[c] = raw
    a = pd.Series(np.nan, index=cand.index)
    for y in CV_SEASONS:                                              # weights learned on the OTHER rolling seasons
        tr, va = cv[cv.season != y], cv[cv.season == y]
        w1, K = fit_anchor(raw[tr.index].values, tr)
        a[va.index] = anchor(raw[va.index].values, va.grid.values, w1, K)
    w1, K = fit_anchor(raw[cv.index].values, cv); anchor_params[c] = {"w1": w1, "K": K}
    a[te.index] = anchor(raw[te.index].values, te.grid.values, w1, K)
    unr[c + "_anch"] = a
    tmp = cand.assign(_x=raw)
    unr[c + "_ranked"] = rank_within_race(tmp.assign(_x=raw + 1e-6 * cand.grid), "_x")
variants = list(unr)

final = {v: pd.Series(np.nan, index=cand.index) for v in variants}
for v in variants:
    m = cv_mask | te_mask
    final[v][m] = obj.finalize(unr[v][m].values, cand[m])


def per_season(series, fn):
    return [fn(series[cv.season == y].values, cv[cv.season == y]) for y in CV_SEASONS]


mae_fn = lambda p, rows: float(np.abs(p - rows.y_pos.values)[rows.finished.values.astype(bool)].mean())
hit_fn = lambda p, rows: exact_counts(rows.assign(_p=p), "_p")["exact"]
score = {}
for v in variants:
    cv_loss = [obj.loss(final[v].loc[cv[cv.season == y].index].values, cv[cv.season == y]) for y in CV_SEASONS]
    score[v] = dict(loss=float(np.mean(cv_loss)), mae=per_season(final[v][cv_mask], mae_fn), exact=per_season(final[v][cv_mask], hit_fn))
grid_final = pd.Series(cand.grid.astype(float).values, index=cand.index)
grid_cv = dict(mae=per_season(grid_final[cv_mask], mae_fn), exact=per_season(grid_final[cv_mask], hit_fn),
               loss=float(np.mean([obj.loss(grid_final.loc[cv[cv.season == y].index].values, cv[cv.season == y]) for y in CV_SEASONS])))

best = min(variants, key=lambda v: score[v]["loss"])
print(f"\nRolling validation 2019-2024 (mean over seasons; objective = {obj.SHORT}):")
print(f"  {'finish = grid':28s} MAE {np.mean(grid_cv['mae']):.3f} | exact hits per race {np.mean(grid_cv['exact']):.2f}")
for v in sorted(variants, key=lambda v: score[v]["loss"])[:8]:
    print(f"  {v:28s} MAE {np.mean(score[v]['mae']):.3f} | exact hits per race {np.mean(score[v]['exact']):.2f}" + ("   <- HEADLINE" if v == best else ""))

# ---------------- output frame ----------------
out = cand[cv_mask | te_mask].copy()
for v in variants: out[f"pred_{v}"] = final[v][out.index]
out["pred_best"] = out[f"pred_{best}"]
out["pred_best_raw"] = unr[best][out.index].values                      # unrounded value behind the headline prediction
out["pred_hind"] = np.nan
fin = out.finished.astype(bool)
tmp = out[fin].assign(_k=out.loc[fin, "pred_best_raw"] + 1e-6 * out.loc[fin, "grid"])
out.loc[fin, "pred_hind"] = tmp.groupby("race_id")["_k"].rank(method="first")   # finishers only, 1..n with retirees removed
out.to_csv(PRED_DIR / "model_predictions.csv", index=False)

# ---------------- metrics ----------------
pos_models = ["bl_grid", "bl_drv5", "bl_con5"] + [f"pred_{v}" for v in variants] + ["pred_best"]
pm = evaluate_splits(out, pos_models); pm.to_csv(TABLE_DIR / "position_metrics.csv", index=False)
raw_cols = [f"pred_{v}" for v in variants]
cmp_ = pm[pm.model.isin(["bl_grid"] + raw_cols)].pivot(index="model", columns="split", values=["mae_finishers", "exact_hits_fin", "mae_all", "spearman_per_race", "podium_auc"])
cmp_.columns = [f"{b}_{a}" for a, b in cmp_.columns]; cmp_ = cmp_.reset_index()
cmp_["cv_loss"] = cmp_.model.map(lambda m: grid_cv["loss"] if m == "bl_grid" else score[m.replace("pred_", "")]["loss"])
cmp_["cv_mae_fin"] = cmp_.model.map(lambda m: np.mean(grid_cv["mae"]) if m == "bl_grid" else np.mean(score[m.replace("pred_", "")]["mae"]))
cmp_["cv_exact_hits"] = cmp_.model.map(lambda m: np.mean(grid_cv["exact"]) if m == "bl_grid" else np.mean(score[m.replace("pred_", "")]["exact"]))
cmp_.sort_values("cv_loss").to_csv(TABLE_DIR / "model_comparison.csv", index=False)

rows = [{"model": "grid", "cv_loss": grid_cv["loss"], "cv_mae_fin": np.mean(grid_cv["mae"]), "cv_exact_hits": np.mean(grid_cv["exact"]),
         **{f"mae_{y}": grid_cv["mae"][i] for i, y in enumerate(CV_SEASONS)}, **{f"exact_{y}": grid_cv["exact"][i] for i, y in enumerate(CV_SEASONS)}}]
for v in variants:
    s = score[v]
    rows.append({"model": v, "cv_loss": s["loss"], "cv_mae_fin": np.mean(s["mae"]), "cv_exact_hits": np.mean(s["exact"]),
                 **{f"mae_{y}": s["mae"][i] for i, y in enumerate(CV_SEASONS)}, **{f"exact_{y}": s["exact"][i] for i, y in enumerate(CV_SEASONS)}})
pd.DataFrame(rows).sort_values("cv_loss").round(4).to_csv(TABLE_DIR / "cv_rolling_scores.csv", index=False)

# hindsight vs the real prediction vs the grid: finishers only, mean per race
hm = []
for label, d in (("rolling 2019-2024", out[out.season.isin(CV_SEASONS)]), ("2025 test", out[out.split == "test"])):
    for name, col in (("finish = grid", "bl_grid"), (f"headline ({best})", "pred_best"), ("hindsight (retirees removed)", "pred_hind")):
        x = d[d.finished.astype(bool)]
        e = exact_counts(d, col)
        hm.append({"split": label, "predictor": name, "races": d.race_id.nunique(), "scored_per_race": round(e["scored_per_race"], 2),
                   "mae_finishers": round(float((x[col] - x.y_pos).abs().mean()), 4), "exact_hits": round(e["exact"], 3),
                   "within1": round(e["within1"], 3), "within2": round(e["within2"], 3)})
hm = pd.DataFrame(hm); hm.to_csv(TABLE_DIR / "hindsight_metrics.csv", index=False)
print("\nHindsight check (finishers only, per race; hindsight = headline order with the retirees removed, NOT a prediction):")
print(hm.to_string(index=False))

json.dump({"objective": obj.TITLE, "headline": best, "anchor_params": anchor_params,
           "chosen_on": f"mean {obj.SHORT} over rolling validation seasons 2019-2024", "classifier_best": meta["classifier_best"]},
          open(OUTPUT_DIR / "headline.json", "w"), indent=2, default=str)

pd.set_option("display.width", 200)
for sp, yr in (("val", "2024, last rolling fold"), ("test", "2025 one-shot test")):
    print(f"\n=== POSITION, {yr} ===")
    c = ["model", "mae_finishers", "exact_hits_fin", "within1_fin", "within2_fin", "spearman_per_race"]
    d = pm[(pm.split == sp) & pm.model.isin(["bl_grid", "pred_best"] + [f"pred_{n}" for n in names])][c].set_index("model")
    print(d.sort_values("mae_finishers").to_string())
print("\nSaved:", PRED_DIR / "model_predictions.csv", "and tables in", TABLE_DIR)
