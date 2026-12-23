"""04 - Score the three baselines (+ a constant floor) on validation and test.

Run:  python 04_baselines.py
Needs: pip install pandas numpy matplotlib   (run 03_features.py first)
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import *
from feature_lib import BASELINE_COLS, FIELD_MID
from eval_lib import evaluate_splits

feats = pd.read_csv(FEATURE_DIR / "features.csv")
feats["const_mid"] = FIELD_MID                                  # floor: everyone predicted mid-field
NAMES = {"const_mid": "Constant mid-field", "bl_grid": "Finish = grid",
         "bl_drv5": "Driver 5-race avg", "bl_con5": "Constructor 5-race avg"}

import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)   # constant column has zero variance
metrics = evaluate_splits(feats, list(NAMES))
metrics.insert(1, "description", metrics.model.map(NAMES))
# a flat prediction has no ranking information: keep it as an MAE floor only
rank_cols = [c for c in metrics.columns if c not in ("model", "description", "split", "mae_all", "mae_finishers")]
metrics.loc[metrics.model == "const_mid", rank_cols] = np.nan
metrics.to_csv(TABLE_DIR / "baselines_metrics.csv", index=False)
feats[["race_id", "driver_id", "split", "y_pos", "y_podium", "y_top10"] + list(NAMES)].to_csv(
    PRED_DIR / "baseline_predictions.csv", index=False)

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
for sp in ("val", "test"):
    print(f"\n=== {sp.upper()} ({'2024' if sp == 'val' else '2025'}) ===")
    print(metrics[metrics.split == sp].drop(columns=["split", "model"]).set_index("description").to_string())

# figure: MAE by baseline, val vs test
p = metrics.pivot(index="description", columns="split", values="mae_all").loc[list(NAMES.values())]
ax = p[["val", "test"]].plot.bar(figsize=(8, 4.5), rot=15, color=["tab:blue", "tab:orange"])
ax.set_ylabel("MAE (finishing position, all drivers)"); ax.set_xlabel("")
ax.set_title("Baselines: validation (2024) vs test (2025)")
plt.tight_layout(); plt.savefig(FIG_DIR / "baselines_mae.png", dpi=160); plt.close()
print("\nSaved:", TABLE_DIR / "baselines_metrics.csv", "|", PRED_DIR / "baseline_predictions.csv")
