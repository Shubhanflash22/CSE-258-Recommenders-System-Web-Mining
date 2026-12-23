"""Leakage test for the new features: corrupt every outcome of race r and all later races, rebuild, and require that the
new features of race r are unchanged. Run:  python leakage_test.py"""
import numpy as np, pandas as pd
from ab_config import *
from ab_features import build, load_inputs, OUTCOME, EXTRA_OUTCOME

pack, extra, races, aux = load_inputs()
base = build(pack, extra, races, aux); cols = [c for c in base.columns if c not in pack.columns and c != "y_gap"]      # y_gap is an outcome (a target), never a feature
print("new features:", len(cols))
rng = np.random.default_rng(3)
targets = list(rng.choice(pack[pack.warmup == False].race_id.unique(), 10, replace=False)) + [pack.race_id.iloc[-1]]
bad = 0
for rid in targets:
    r_ord = pack.loc[pack.race_id == rid, "ord"].iloc[0]
    p2, e2 = pack.copy(), extra.copy(); e2[EXTRA_OUTCOME] = e2[EXTRA_OUTCOME].astype(float)
    late = p2.ord >= r_ord
    p2.loc[late, "finished"] = ~p2.loc[late, "finished"].astype(bool)
    p2.loc[late, "y_pos"] = rng.permutation(p2.loc[late, "y_pos"].values)
    lr = e2.race_id.isin(p2.loc[late, "race_id"].unique())
    for c in EXTRA_OUTCOME:
        e2.loc[lr, c] = e2.loc[lr, c] * rng.uniform(0.3, 3, lr.sum())
    a2 = dict(aux); en = aux["entry"].copy(); lr2 = en.race_id.isin(p2.loc[late, "race_id"].unique())
    en.loc[lr2, "reason_retired"] = rng.permutation(en.loc[lr2, "reason_retired"].fillna("Engine").values)       # the retirement cause is an outcome
    a2["entry"] = en
    chg = build(p2, e2, races, a2)
    a = base[base.race_id == rid].set_index("driver_id")[cols].sort_index(); b = chg[chg.race_id == rid].set_index("driver_id")[cols].sort_index()
    diff = [c for c in cols if not np.allclose(a[c].values, b[c].values, equal_nan=True, atol=1e-9)]
    print(f"race {rid}: {'OK' if not diff else 'LEAK in ' + str(diff)}"); bad += bool(diff)
print("LEAKAGE TEST", "PASSED" if bad == 0 else f"FAILED ({bad} races)")
raise SystemExit(bad)
