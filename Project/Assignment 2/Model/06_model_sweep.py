"""06 - Model sweep with rolling-origin validation and ensembles .

This step trains every model and writes ALL candidate predictions; it does not choose the headline. The headline is chosen
in 09_headline.py.

Protocol (time-based, no peeking):
  1. Rolling origin: for each validation season y in 2019..2024, fit on every model-era season before y, predict y.
     Every family's settings are chosen by the average finisher-MAE over those six seasons.
  2. The out-of-fold predictions of the chosen settings feed the ensembles (median of the top-k families, and a stacked
     non-negative blend). The stack's score is honest: its weights for each fold come from the OTHER folds only.
  3. Each chosen model is refit on 2014-2024 and predicts 2025 once.

  Families: bias model (driver + team + circuit), ridge, gradient boosting, random forest, extra trees, XGBoost, LightGBM,
  CatBoost, MLP, LambdaRank, LSTM (if PyTorch is installed).
  Podium / top 10 / DNF probabilities: logistic regression, gradient boosting, LightGBM, XGBoost (tuned on 2024 only).

Writes (Output): predictions/model_candidates.csv, tables/sweep_all_configs.csv, tables/binary_metrics.csv,
Output/features/best_models.json, models/*.joblib

Run:  python 06_model_sweep.py        (about 15-40 minutes; needs 05_tune_features.py to have run)
Needs: pip install pandas numpy scikit-learn xgboost lightgbm catboost joblib   (+ torch for the LSTM)
"""
import json, time, warnings
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import log_loss, brier_score_loss
from config import *
from feature_lib import load_base, FEATURES, BASELINE_COLS
from eval_lib import evaluate_splits, auc
from model_lib import *
warnings.filterwarnings("ignore")

try:
    import deep_lib
    HAVE_TORCH = True
except Exception as e:
    HAVE_TORCH = False
    print("PyTorch not available -> LSTM skipped:", type(e).__name__)

feats = pd.read_csv(FEATURE_DIR / "features_tuned.csv")
bp = json.load(open(FEATURE_DIR / "best_params.json"))
folds = {y: (rows_before(feats, y).index, feats[feats.season == y].index) for y in CV_SEASONS}
tr_all = rows_before(feats, 2025)                                   # 2014-2024: final refit
te = feats[feats.split == "test"]
cv_rows = feats[feats.season.isin(CV_SEASONS + [2025])]
out = cv_rows[["race_id", "ord", "season", "round", "circuit_id", "driver_id", "team_key", "split", "finished", "grid",
               "y_pos", "y_podium", "y_top10", "y_dnf"] + BASELINE_COLS].copy()
out.loc[out.season.isin(range(2019, 2024)), "split"] = "cv"          # 2019-2023: rolling folds only; 2024 stays 'val'
out["n_field"] = out.groupby("race_id").driver_id.transform("size")
print(f"rolling folds {CV_SEASONS[0]}-{CV_SEASONS[-1]} | refit rows {len(tr_all)} (2014-24) | test {len(te)} (2025)")

cv_idx = feats[feats.season.isin(CV_SEASONS)].index
fold_scores, chosen, sweep, models_final = {}, {}, [], {}
oof = pd.DataFrame(index=cv_idx)                                     # out-of-fold predictions, one column per family


def per_fold(pred_by_fold):
    return [fin_mae(pred_by_fold[y], feats.loc[folds[y][1]]) for y in CV_SEASONS]


# ======================= 1. position models, rolling validation =======================
for fam, hps in POSITION_FAMILIES.items():
    t0 = time.time(); best = (np.inf, None, None)
    for hp in hps:
        preds = {y: fit_position(fam, feats.loc[tri], hp).predict(feats.loc[vai]) for y, (tri, vai) in folds.items()}
        s = per_fold(preds); m = float(np.mean(s))
        sweep.append({"task": "position", "family": fam, "settings": json.dumps(hp, default=str), "cv_mae_fin": m,
                      **{f"mae_{y}": v for y, v in zip(CV_SEASONS, s)}})
        if m < best[0]: best = (m, hp, preds)
    m, hp, preds = best; chosen[fam] = hp; fold_scores[fam] = per_fold(preds)
    oof[fam] = pd.concat([pd.Series(preds[y], index=folds[y][1]) for y in CV_SEASONS])
    mdl = fit_position(fam, tr_all, hp); out.loc[te.index, f"pred_{fam}"] = mdl.predict(te); models_final[fam] = mdl
    print(f"{LABELS[fam]:34s} CV finisher MAE {m:.3f}  settings {hp}  ({time.time() - t0:.0f}s)")

if HAVE_TORCH:
    t0 = time.time(); Xs = deep_lib.build_sequences(load_base(), feats); best = (np.inf, None, None)
    for hp in deep_lib.LSTM_GRID:
        preds = {y: deep_lib.LSTMModel(hp).fit(feats, Xs, tri).predict(feats, Xs, vai) for y, (tri, vai) in folds.items()}
        s = per_fold(preds); m = float(np.mean(s))
        sweep.append({"task": "position", "family": "lstm", "settings": json.dumps(hp), "cv_mae_fin": m,
                      **{f"mae_{y}": v for y, v in zip(CV_SEASONS, s)}})
        if m < best[0]: best = (m, hp, preds)
    m, hp, preds = best; chosen["lstm"] = hp; fold_scores["lstm"] = per_fold(preds)
    oof["lstm"] = pd.concat([pd.Series(preds[y], index=folds[y][1]) for y in CV_SEASONS])
    out.loc[te.index, "pred_lstm"] = deep_lib.LSTMModel(hp).fit(feats, Xs, tr_all.index).predict(feats, Xs, te.index)
    print(f"{LABELS['lstm']:34s} CV finisher MAE {m:.3f}  settings {hp}  ({time.time() - t0:.0f}s)")
fams = list(chosen)

# ======================= 2. ensembles built from out-of-fold predictions =======================
cv_score = {f: float(np.mean(s)) for f, s in fold_scores.items()}
order = sorted(fams, key=cv_score.get)                              # best family first
test_mat = out.loc[te.index, [f"pred_{f}" for f in fams]].copy(); test_mat.columns = fams
ens_oof, ens_test = {}, {}
for k in (3, 5):
    top = order[:k]
    ens_oof[f"median{k}"] = oof[top].median(axis=1); ens_test[f"median{k}"] = test_mat[top].median(axis=1)
    print(f"ensemble median{k}: {top}")
# stacked non-negative blend; weights for each validation season come from the other seasons only (honest CV score)
yv = feats.loc[cv_idx, "y_pos"]; seas = feats.loc[cv_idx, "season"]; fin = feats.loc[cv_idx, "finished"]
stack_oof = pd.Series(index=cv_idx, dtype=float)
for y in CV_SEASONS:
    a, b = (seas != y), (seas == y)
    lr = LinearRegression(positive=True, fit_intercept=False).fit(oof.loc[a & fin, fams], yv[a & fin])
    stack_oof[b] = lr.predict(oof.loc[b, fams])
lr = LinearRegression(positive=True, fit_intercept=False).fit(oof.loc[fin, fams], yv[fin])
ens_oof["stack"] = stack_oof; ens_test["stack"] = pd.Series(lr.predict(test_mat), index=te.index)
weights = dict(zip(fams, lr.coef_.round(3))); print("stack weights:", {k: v for k, v in weights.items() if v > 0})
for e in ens_oof:
    oof[e] = ens_oof[e]; out.loc[te.index, f"pred_{e}"] = ens_test[e].values
    fold_scores[e] = per_fold({y: oof.loc[folds[y][1], e].values for y in CV_SEASONS}); cv_score[e] = float(np.mean(fold_scores[e]))
    print(f"{'ensemble ' + e:34s} CV finisher MAE {cv_score[e]:.3f}")


# out-of-fold predictions (rolling validation seasons) and 2025 predictions for every candidate, in one table
for c in fams + list(ens_oof):
    out.loc[oof.index, f"pred_{c}"] = oof[c].values
cv_score = {c: float(np.mean(fold_scores[c])) for c in fold_scores}
pd.DataFrame(sweep).to_csv(TABLE_DIR / "sweep_all_configs.csv", index=False)

# ======================= 4. classifiers (DNF, podium, top 10): tuned on 2024, fit on 2014-23 / 2014-24 =======================
tr_a, va = train_rows(feats, ["train"]), feats[feats.split == "val"]; tr_b = train_rows(feats, ["train", "val"])
TASKS = {"dnf": "y_dnf", "podium": "y_podium", "top10": "y_top10"}; clf_best = {}
for task, y in TASKS.items():
    scores = {}
    for fam, hps in CLASSIFIER_FAMILIES.items():
        best = (np.inf, None)
        for hp in hps:
            p = fit_classifier(fam, tr_a, y, hp).predict_proba(va[FEATURES])[:, 1]
            ll = log_loss(va[y], p.clip(1e-6, 1 - 1e-6))
            if ll < best[0]: best = (ll, hp)
        hp = best[1]
        out.loc[va.index, f"p_{task}_{fam}"] = fit_classifier(fam, tr_a, y, hp).predict_proba(va[FEATURES])[:, 1]
        m = fit_classifier(fam, tr_b, y, hp); out.loc[te.index, f"p_{task}_{fam}"] = m.predict_proba(te[FEATURES])[:, 1]
        scores[fam] = best[0]; models_final[(task, fam)] = m
    clf_best[task] = min(scores, key=scores.get); out[f"p_{task}_best"] = out[f"p_{task}_{clf_best[task]}"]
    print(f"{task:7s} best classifier (2024 log loss): {clf_best[task]} {scores[clf_best[task]]:.4f}")
out["p_dnf"] = out["p_dnf_best"]


# ======================= 5. save =======================
out.to_csv(PRED_DIR / "model_candidates.csv", index=False)
json.dump({"position_settings": chosen, "classifier_best": clf_best, "stack_weights": weights, "families": fams,
           "ensembles": list(ens_oof), "cv_mae_fin_by_candidate": cv_score,
           "note": "candidates only; the headline is chosen in 09_headline.py"},
          open(FEATURE_DIR / "best_models.json", "w"), indent=2, default=str)
for f_, m_ in models_final.items():
    joblib.dump(m_, MODEL_OUT / (f"{f_}_model.joblib" if isinstance(f_, str) else f"{f_[0]}_{f_[1]}_classifier.joblib"))

# ======================= 6. classifier metrics (position metrics are computed in 09_headline.py) =======================
bm = []
for sp in ("val", "test"):
    d = out[out.split == sp]; trn = tr_a if sp == "val" else tr_b
    for y, name, k in (("y_podium", "podium", 3), ("y_top10", "top10", 10)):
        for fam in CLASSIFIER_FAMILIES:
            bm.append({"task": name, "split": sp, "model": fam, **binary_metrics(d, f"p_{name}_{fam}", y, k)})
        bm.append({"task": name, "split": sp, "model": "grid baseline", **binary_metrics(d.assign(_g=-d.grid.astype(float)), "_g", y, k) | {"log_loss": np.nan}})
    for fam in CLASSIFIER_FAMILIES:
        p = d[f"p_dnf_{fam}"]
        bm.append({"task": "dnf", "split": sp, "model": fam, "auc": auc(d.y_dnf, p), "hit_rate_topk": np.nan,
                   "log_loss": log_loss(d.y_dnf, p.clip(1e-6, 1 - 1e-6)), "brier": brier_score_loss(d.y_dnf, p)})
    bm.append({"task": "dnf", "split": sp, "model": "constant base rate", "auc": 0.5, "hit_rate_topk": np.nan,
               "log_loss": log_loss(d.y_dnf, np.full(len(d), trn.y_dnf.mean())), "brier": brier_score_loss(d.y_dnf, np.full(len(d), trn.y_dnf.mean()))})
pd.DataFrame(bm).round(4).to_csv(TABLE_DIR / "binary_metrics.csv", index=False)
print("Saved: model_candidates.csv, sweep_all_configs.csv, binary_metrics.csv, best_models.json")
