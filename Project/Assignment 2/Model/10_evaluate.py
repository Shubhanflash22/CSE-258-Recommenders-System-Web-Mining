"""10 - Evaluation evidence (rubric Sections 1 and 4).
Retired drivers are shown as DNF and not scored. Outputs go to Output/tables and Output/figures.

  A. Bootstrap over races: is the improvement over the grid baseline bigger than noise?
  C. Error analysis on 2025: finishers vs DNFs, by team, grid bucket, season phase, new-to-team drivers, sprint weekends.
  D. Podium classification: ROC, calibration, precision/recall at thresholds.
  E. Model sweep chart and DNF prediction quality (ROC, calibration, which drivers/teams are flagged).
  F. Exactly-right positions (exact, within 1, within 2) for the grid, the headline model and the hindsight order,
     with a bootstrap over races. The hindsight order uses who retired, so it is a measurement, not a prediction.
  (Ablations and feature importance are in 07_ablation.py, shared.)

Run:  python 10_evaluate.py      (needs 09_headline.py to have run)
Needs: pip install pandas numpy scikit-learn matplotlib
"""
import json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from config import *
from feature_lib import FEATURES, PRACTICE_COLS, SPRINT_COLS
from eval_lib import evaluate, auc
warnings.filterwarnings("ignore")
plt.rcParams.update({"axes.grid": True, "grid.alpha": .3})

preds = pd.read_csv(PRED_DIR / "model_predictions.csv")
feats = pd.read_csv(FEATURE_DIR / "features_tuned.csv")
rng = np.random.default_rng(SEED)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
def save(t, name, idx=True): t.to_csv(TABLE_DIR / name, index=idx)
def savefig(name): plt.tight_layout(); plt.savefig(FIG_DIR / name, dpi=160); plt.close(); print("saved figure", name)

# ======================= A. bootstrap over races =======================
def bootstrap(d, B=2000, B_auc=600):
    """Resample whole races with replacement. Differences are (model - grid)."""
    R, stats, arr = d.race_id.unique(), [], {}
    for rid in R:
        g = d[d.race_id == rid]; f = g.finished.astype(bool)
        er, eg = (g.pred_best - g.y_pos).abs(), (g.bl_grid - g.y_pos).abs()
        stats.append(dict(n=len(g), nf=f.sum(), sr=er.sum(), sg=eg.sum(), sfr=er[f].sum(), sfg=eg[f].sum(),
                          rho_r=g.pred_best.rank().corr(g.y_pos.rank()), rho_g=g.bl_grid.rank().corr(g.y_pos.rank())))
        arr[rid] = dict(y3=g.y_podium.values, y10=g.y_top10.values, r=-g.pred_best.values, g=-g.bl_grid.values,
                        l3=g.p_podium_best.values, l10=g.p_top10_best.values)
    S = pd.DataFrame(stats); n = len(S)
    idx = rng.integers(0, n, (B, n))
    out = {}
    d_mae = S.sr.values[idx].sum(1) / S.n.values[idx].sum(1) - S.sg.values[idx].sum(1) / S.n.values[idx].sum(1)
    d_maef = S.sfr.values[idx].sum(1) / S.nf.values[idx].sum(1) - S.sfg.values[idx].sum(1) / S.nf.values[idx].sum(1)
    d_rho = S.rho_r.values[idx].mean(1) - S.rho_g.values[idx].mean(1)
    pt = lambda a, b, c, e: (a.sum() / b.sum()) - (c.sum() / e.sum())
    out["MAE all drivers (best model - grid)"] = (pt(S.sr, S.n, S.sg, S.n), d_mae, "lower")
    out["MAE finishers only (best model - grid)"] = (pt(S.sfr, S.nf, S.sfg, S.nf), d_maef, "lower")
    out["Spearman per race (best model - grid)"] = (S.rho_r.mean() - S.rho_g.mean(), d_rho, "higher")
    ids = list(arr)
    def pooled(sel, key_y, key_a, key_b):
        a, b = [], []
        for ii in sel:
            x = arr[ids[ii]]; a.append(auc(x[key_y], x[key_a])); b.append(auc(x[key_y], x[key_b]))
        return a, b
    for name, ky, ka in (("Podium AUC (best model - grid)", "y3", "r"), ("Top-10 AUC (best model - grid)", "y10", "r"),
                         ("Podium AUC (best classifier - grid)", "y3", "l3"), ("Top-10 AUC (best classifier - grid)", "y10", "l10")):
        dd = []
        for b_ in range(B_auc):
            sel = rng.integers(0, n, n)
            y = np.concatenate([arr[ids[i]][ky] for i in sel]); sa = np.concatenate([arr[ids[i]][ka] for i in sel])
            sg = np.concatenate([arr[ids[i]]["g"] for i in sel]); dd.append(auc(y, sa) - auc(y, sg))
        y = np.concatenate([arr[i][ky] for i in ids]); sa = np.concatenate([arr[i][ka] for i in ids]); sg = np.concatenate([arr[i]["g"] for i in ids])
        out[name] = (auc(y, sa) - auc(y, sg), np.array(dd), "higher")
    rows = []
    for k, (point, dist, better) in out.items():
        lo, hi = np.percentile(dist, [2.5, 97.5])
        p_better = (dist < 0).mean() if better == "lower" else (dist > 0).mean()
        rows.append({"metric": k, "difference": point, "ci95_low": lo, "ci95_high": hi, "p_model_better": p_better, "n_races": n})
    return pd.DataFrame(rows).round(4)

boot = {}
for sp in ("val", "test"):
    boot[sp] = bootstrap(preds[preds.split == sp]); boot[sp].insert(0, "split", sp)
    print(f"\n=== A. BOOTSTRAP vs GRID BASELINE, {sp.upper()} (races resampled with replacement) ===")
    print(boot[sp].drop(columns="split").to_string(index=False))
save(pd.concat(boot.values()), "bootstrap_vs_grid.csv", idx=False)

# ======================= C. error analysis (test, ridge) =======================
t = preds[preds.split == "test"].merge(feats[["race_id", "driver_id", "is_new_to_team"]], on=["race_id", "driver_id"])
t["err_best"] = (t.pred_best - t.y_pos).abs(); t["err_grid"] = (t.bl_grid - t.y_pos).abs()
def breakdown(by, name):
    src = t if by == "outcome" else t[t.finished]                 # retirements are shown as DNF and not scored
    r = src.groupby(by, observed=True).agg(n=("y_pos", "size"), mae_grid=("err_grid", "mean"), mae_best=("err_best", "mean")).round(3)
    r["improvement"] = (r.mae_grid - r.mae_best).round(3); save(r, name); return r
t = t.merge(feats[["race_id", "driver_id", "spr_has"]], on=["race_id", "driver_id"])
t["weekend_type"] = np.where(t.spr_has == 1, "sprint weekend", "normal weekend")
t["outcome"] = np.where(t.finished, "finished", "DNF")
t["grid_bucket"] = pd.cut(t.grid, [0, 3, 10, 20], labels=["1-3", "4-10", "11-20"])
t["season_phase"] = pd.cut(t["round"], [0, 5, 12, 30], labels=["rounds 1-5", "rounds 6-12", "rounds 13+"])
t["driver_status"] = np.where(t.is_new_to_team == 1, "first race with this team", "established with team")
res = {"outcome": breakdown("outcome", "errors_by_outcome.csv"), "grid bucket": breakdown("grid_bucket", "errors_by_grid_bucket.csv"),
       "season phase": breakdown("season_phase", "errors_by_season_phase.csv"), "driver status": breakdown("driver_status", "errors_by_driver_status.csv"), "weekend type": breakdown("weekend_type", "errors_by_weekend_type.csv"),
       "team": breakdown("team_key", "errors_by_team.csv")}
print("\n=== C. ERROR ANALYSIS, 2025 TEST (MAE; improvement = grid - best model, positive = model better) ===")
for k, v in res.items():
    print(f"\n-- by {k}"); print(v.to_string())

pr = t[t.finished].groupby("round").agg(grid=("err_grid", "mean"), ridge=("err_best", "mean"))
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(pr.index, pr.grid, "o-", label="Finish = grid", color="0.5"); ax.plot(pr.index, pr.ridge, "o-", label="Best model", color="tab:red")
ax.set_xlabel("2025 round"); ax.set_ylabel("MAE in that race"); ax.set_title("Per-race error, 2025 test season"); ax.legend(); savefig("per_race_mae_test.png")
tt = res["team"].sort_values("mae_best"); ax = tt[["mae_grid", "mae_best"]].plot.bar(figsize=(9, 4), color=["0.6", "tab:red"], rot=30)
ax.set_ylabel("MAE"); ax.set_title("MAE by team, 2025 test"); savefig("mae_by_team_test.png")
gb = res["grid bucket"]; ax = gb[["mae_grid", "mae_best"]].plot.bar(figsize=(6, 4), color=["0.6", "tab:red"], rot=0)
ax.set_xlabel("Grid position bucket"); ax.set_ylabel("MAE"); ax.set_title("MAE by starting position, 2025 test"); savefig("mae_by_grid_bucket_test.png")
fig, ax = plt.subplots(figsize=(5.5, 5.5)); jx = t.y_pos + rng.uniform(-.25, .25, len(t))
ax.scatter(jx, t.pred_best, s=10, alpha=.4, c=np.where(t.finished, "tab:blue", "tab:red")); ax.plot([1, 20], [1, 20], "k--", lw=1)
ax.set_xlabel("Actual finishing position (red = DNF)"); ax.set_ylabel("Predicted position"); ax.set_title; savefig("pred_vs_actual_test.png")

# ======================= D. podium classification =======================
print("\n=== D. PODIUM CLASSIFICATION (best classifier), precision / recall at probability thresholds ===")
rows = []
for sp in ("val", "test"):
    d = preds[preds.split == sp]
    for thr in (0.2, 0.3, 0.5):
        for task, pc, yc in (("podium", "p_podium_best", "y_podium"), ("top10", "p_top10_best", "y_top10")):
            thr_ = thr if task == "podium" else thr + 0.3
            pred_pos = d[pc] >= thr_; tp = (pred_pos & (d[yc] == 1)).sum()
            rows.append({"task": task, "split": sp, "threshold": thr_, "predicted_positive": int(pred_pos.sum()),
                         "precision": tp / max(pred_pos.sum(), 1), "recall": tp / (d[yc] == 1).sum()})
thr_tab = pd.DataFrame(rows).round(3); save(thr_tab, "classification_thresholds.csv", idx=False); print(thr_tab.to_string(index=False))

d = preds[preds.split == "test"]
fig, ax = plt.subplots(figsize=(5.5, 5.5))
for lab, sc, c in (("Best classifier", d.p_podium_best, "tab:red"), ("Grid baseline", -d.bl_grid.astype(float), "0.5")):
    fpr, tpr, _ = roc_curve(d.y_podium, sc); ax.plot(fpr, tpr, color=c, label=f"{lab} (AUC {auc(d.y_podium, sc):.3f})")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("Podium ROC, 2025 test"); ax.legend(); savefig("podium_roc_test.png")
q = pd.qcut(d.p_podium_best, 8, duplicates="drop"); cal = d.groupby(q, observed=True).agg(pred=("p_podium_best", "mean"), obs=("y_podium", "mean"))
fig, ax = plt.subplots(figsize=(5.5, 5.5)); ax.plot(cal.pred, cal.obs, "o-", color="tab:red"); ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("Mean predicted podium probability"); ax.set_ylabel("Observed podium rate"); ax.set_title("Podium calibration, 2025 test"); savefig("podium_calibration_test.png")
# ======================= E. model sweep and DNF prediction =======================
mc = pd.read_csv(TABLE_DIR / "model_comparison.csv")
c_cv, c_val, c_te = "cv_mae_fin", "val_mae_finishers", "test_mae_finishers"
gr = mc[mc.model == "bl_grid"].iloc[0]
mc = mc[mc.model != "bl_grid"].sort_values(c_cv)
mc["label"] = mc.model.str.replace("pred_", "")
mc = pd.concat([mc.head(12), mc.tail(3)]).drop_duplicates("model")                     # best 12 and worst 3 candidates
fig, ax = plt.subplots(figsize=(9, 7)); y = np.arange(len(mc)); h = 0.28
ax.barh(y - h, mc[c_cv], h, label="Rolling validation 2019-2024 (mean)", color="tab:green")
ax.barh(y, mc[c_val], h, label="2024", color="tab:blue"); ax.barh(y + h, mc[c_te], h, label="2025 test (one shot)", color="tab:orange")
ax.set_yticks(y); ax.set_yticklabels(mc.label); ax.invert_yaxis()
for v, c in ((gr[c_cv], "tab:green"), (gr[c_val], "tab:blue"), (gr[c_te], "tab:orange")): ax.axvline(v, color=c, ls="--", lw=1)
lo = min(mc[c_cv].min(), mc[c_val].min(), mc[c_te].min()); hi = max(mc[c_cv].max(), mc[c_val].max(), mc[c_te].max())
ax.set_xlim(lo - 0.15, hi + 0.1)
ax.set_xlabel("MAE on finishers (dashed = finish = grid baseline)")
ax.set_title("Model sweep: chosen on rolling validation, scored once on 2025"); ax.legend(loc="lower right")
savefig("model_sweep.png")

print("\n=== E. DNF PREDICTION ===")
rows = []
for sp in ("val", "test"):
    d = preds[preds.split == sp]
    q = pd.qcut(d.p_dnf, 5, duplicates="drop")
    cal = d.groupby(q, observed=True).agg(mean_pred=("p_dnf", "mean"), observed=("y_dnf", "mean"), n=("y_dnf", "size")).round(3)
    cal.insert(0, "split", sp); rows.append(cal.reset_index(drop=True))
    top = d.nlargest(int(round(len(d) * 0.10)), "p_dnf")          # the 10% highest-risk driver-races
    print(f"{sp}: AUC {auc(d.y_dnf, d.p_dnf):.3f} | base rate {d.y_dnf.mean():.3f} | top-10% highest-risk rows: "
          f"actual DNF rate {top.y_dnf.mean():.3f}, highest single probability {d.p_dnf.max():.2f}")
dcal = pd.concat(rows); save(dcal, "dnf_calibration.csv", idx=False); print(dcal.to_string(index=False))
d = preds[preds.split == "test"]
fpr, tpr, _ = roc_curve(d.y_dnf, d.p_dnf)
fig, axs = plt.subplots(1, 2, figsize=(11, 5))
axs[0].plot(fpr, tpr, color="tab:red", label=f"DNF model (AUC {auc(d.y_dnf, d.p_dnf):.3f})"); axs[0].plot([0, 1], [0, 1], "k:", lw=1)
axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate"); axs[0].set_title("DNF ROC, 2025 test"); axs[0].legend()
c = dcal[dcal.split == "test"]; axs[1].plot(c.mean_pred, c.observed, "o-", color="tab:red"); axs[1].plot([0, .4], [0, .4], "k--", lw=1)
axs[1].set_xlabel("Mean predicted DNF probability"); axs[1].set_ylabel("Observed DNF rate"); axs[1].set_title("DNF calibration, 2025 test (quintiles)")
savefig("dnf_roc_calibration_test.png")
tm = d.groupby("team_key").agg(predicted=("p_dnf", "mean"), observed=("y_dnf", "mean"), n=("y_dnf", "size")).round(3).sort_values("observed", ascending=False)
save(tm, "dnf_by_team_test.csv"); print("\nDNF rate by team, 2025 (predicted vs observed):"); print(tm.to_string())

print("\nEvaluation done. Tables:", TABLE_DIR, "| Figures:", FIG_DIR)


# ======================= F. exactly-right positions and the hindsight check =======================
print("\n=== F. EXACT POSITIONS (finishers only, mean per race) ===")
def per_race_counts(d, col):
    x = d[d.finished.astype(bool)]; e = (np.round(x[col].astype(float)) - x.y_pos).abs()
    return x.assign(h0=e <= 0, h1=e <= 1, h2=e <= 2).groupby("race_id")[["h0", "h1", "h2"]].sum(), x
groups = {"rolling 2019-2024": preds[preds.season.isin(CV_SEASONS)], "2025 test": preds[preds.split == "test"]}
rows, boot = [], []
for label, d in groups.items():
    G, xg = per_race_counts(d, "bl_grid"); M, xm = per_race_counts(d, "pred_best"); H, xh = per_race_counts(d, "pred_hind")
    nf = xg.groupby("race_id").size().mean()
    for name, Z, x, col in (("finish = grid", G, xg, "bl_grid"), ("headline model", M, xm, "pred_best"), ("hindsight (retirees removed)", H, xh, "pred_hind")):
        rows.append({"split": label, "predictor": name, "races": len(Z), "scored_per_race": round(nf, 1), "exact": Z.h0.mean(), "within1": Z.h1.mean(),
                     "within2": Z.h2.mean(), "exact_share": Z.h0.mean() / nf, "mae_finishers": (x[col] - x.y_pos).abs().mean()})
    diff = M - G; idx = rng.integers(0, len(diff), (5000, len(diff)))
    for k, nm in (("h0", "exact"), ("h1", "within 1"), ("h2", "within 2")):
        bs = diff[k].values[idx].mean(1)
        boot.append({"split": label, "metric": f"{nm} hits per race (model - grid)", "difference": diff[k].mean(), "ci95_low": np.quantile(bs, .025),
                     "ci95_high": np.quantile(bs, .975), "p_model_better": (bs > 0).mean()})
ex = pd.DataFrame(rows).round(3); save(ex, "exact_hits.csv", idx=False); print(ex.to_string(index=False))
bt = pd.DataFrame(boot).round(3); save(bt, "exact_hits_bootstrap.csv", idx=False); print("\nBootstrap over races (model - grid):\n" + bt.to_string(index=False))
t_ = ex[ex.split == "2025 test"].set_index("predictor")
fig, ax = plt.subplots(figsize=(7, 4)); xs = np.arange(3); w = 0.26
for i, (nm, c) in enumerate((("finish = grid", "tab:gray"), ("headline model", "tab:red"), ("hindsight (retirees removed)", "tab:blue"))):
    ax.bar(xs + (i - 1) * w, [t_.loc[nm, k] for k in ("exact", "within1", "within2")], w, label=nm, color=c)
ax.set_xticks(xs); ax.set_xticklabels(["exact", "within 1 place", "within 2 places"]); ax.set_ylabel("drivers per race (finishers only)")
ax.set_title("2025: how many drivers are called right"); ax.legend(); savefig("exact_hits_test.png")
