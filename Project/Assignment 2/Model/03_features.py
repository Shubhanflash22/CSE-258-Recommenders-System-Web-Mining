"""03 - Build features with the weighted-history rule, run the leakage test, save Output/features/features.csv.

Run:  python 03_features.py
Needs: pip install pandas numpy
"""
import json
import numpy as np, pandas as pd
from config import *
from feature_lib import *

base = load_base()
feats = build_features(base)
feats.to_csv(FEATURE_DIR / "features.csv", index=False)
(FEATURE_DIR / "feature_params.json").write_text(json.dumps(DEFAULT_PARAMS, indent=2))
print("features:", feats.shape, "| saved", FEATURE_DIR / "features.csv")
print("rows per split:", feats.split.value_counts().to_dict(), "| warmup rows:", int(feats.warmup.sum()))
print("NaNs in feature columns:", int(feats[FEATURES].isna().sum().sum()))

# ---------- LEAKAGE TEST ----------
# For several target races, hide the outcome of that race AND every later race, rebuild all features,
# and require the target race's features to be identical to the full-data features.
def leakage_test(base, feats, target_ords):
    ok = True
    for r in target_ords:
        masked = base.copy()
        hide = masked.ord >= r
        for c in OUTCOME_COLS:
            masked.loc[hide, c] = np.nan
        f2 = build_features(masked)
        a = feats[feats.ord == r].set_index("driver_id")[FEATURES + BASELINE_COLS]
        bb = f2[f2.ord == r].set_index("driver_id")[FEATURES + BASELINE_COLS].loc[a.index]
        same = np.allclose(a.values.astype(float), bb.values.astype(float), equal_nan=True)
        rid = feats[feats.ord == r].race_id.iloc[0]
        print(f"  race ordinal {r:3d} (race_id {rid}, {feats[feats.ord == r].season.iloc[0]} round "
              f"{feats[feats.ord == r]['round'].iloc[0]}): {'PASS' if same else 'FAIL'}")
        ok &= same
    return ok

last = int(base.ord.max())
targets = [0, 1, 10, 22, 30, 46, 47, 60, 68, 70, 80, last]       # spread across all four seasons, incl. season openers
print("\nLeakage test (outcomes of the target race and all later races hidden):")
assert leakage_test(base, feats, targets), "LEAKAGE DETECTED: a feature uses information from the race it predicts"
print("Leakage test passed.\n")

# ---------- quick sanity: how do features relate to the target on training data? ----------
tr = feats[(feats.split == "train") & (~feats.warmup)]
cors = {c: tr[c].rank().corr(tr.y_pos.rank()) for c in FEATURES + BASELINE_COLS}
t = pd.Series(cors).round(3).sort_values()
t.to_csv(TABLE_DIR / "features_spearman_with_finish_train.csv", header=["spearman_with_finish"])
print("Spearman with finishing position (train, excl. warm-up; positive = predicts worse finish):")
print(t.to_string())
