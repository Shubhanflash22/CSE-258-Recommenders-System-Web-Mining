"""Score the 2025 test season ONCE for the final winner of each objective (and for the baseline and the grid, for comparison).
Run only when you have decided you are finished searching:  python unlock_test.py --yes"""
import json, sys, numpy as np, pandas as pd
from ab_config import *
import planner as pl
from ab_eval import load_built, BASELINE, rank_in_race
from ab_models import features_for, fit_predict
from ab_scoring import anchor, finalize_exact

if "--yes" not in sys.argv: sys.exit("This reads the locked 2025 season. Re-run with --yes when the search is finished.")
b = load_built(); pool = pl.Pool(); res = {k: v for k, v in pool.refresh().items() if "error" not in v}
tr = b[(b.season <= 2024) & (~b.warmup.astype(bool))]; te = b[b.season == 2025]
fin = te.finished.astype(bool).values; y = te.y_pos.values; grid = te.grid.values.astype(float)
rc = pd.factorize(te.race_id)[0]; nf = te.groupby("race_id").grid.transform("size").values.astype(float)


def predict(cfg, seeds=10):
    cols = features_for(cfg, list(b.columns)); t = tr[tr.y_gap.notna()] if cfg.get("target") == "gap" else tr
    yt = t.y_gap.values if cfg.get("target") == "gap" else t.y_pos.values
    p = np.mean([fit_predict(cfg, t[cols].values.astype(float), yt, te[cols].values.astype(float), SEED + 101 * k,
                             pd.factorize(t.race_id)[0], rc, DEVICE) for k in range(seeds)], axis=0)
    return rank_in_race(p, te.race_id.values, grid) if cfg.get("target") == "gap" else p


def score(p, obj, params):
    a = anchor(p, grid, params["w1"], params["K"])
    if obj == "mae": return float(np.abs(a - y)[fin].mean())
    f = finalize_exact(a, rc, nf, grid); return float(np.bincount(rc, weights=((f == y) & fin).astype(float)).mean())


out = {"grid": {"mae": float(np.abs(grid - y)[fin].mean()), "exact": float(np.bincount(rc, weights=((grid == y) & fin).astype(float)).mean())}}
for obj in ("mae", "exact"):
    rows = [(r[obj]["2025"]["inner"] * (1 if obj == "mae" else -1), r) for r in res.values() if r.get(obj, {}).get("2025")]
    sc, w = min(rows, key=lambda t: t[0]); par = w[obj]["2025"]["params"]
    base_id = pl.cfg_id(BASELINE); base = res.get(base_id)
    out[obj] = {"winner_id": w["id"], "winner_cfg": w["cfg"], "inner_score": w[obj]["2025"]["inner"], "test_2025": score(predict(w["cfg"]), obj, par)}
    if base: out[obj]["baseline_test_2025"] = score(predict(base["cfg"]), obj, base[obj]["2025"]["params"])
json.dump(out, open(RESULTS / "final_test_2025.json", "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)[:3000])
