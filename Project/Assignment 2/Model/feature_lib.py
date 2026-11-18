"""Feature builder (imported by 03_features.py and later by the tuning script). Not run directly.

Rule: every form feature for race r uses ONLY observations from races strictly before r.
Weight of an earlier observation:  0.5 ** (races_ago / h)  *  c ** (seasons_back)
  h  = half-life in races (short and long versions are both built)
  c  = discount per season boundary (drivers ~1: skill carries over; constructors ~0.5: car is rebuilt)
Thin history is shrunk toward a prior:  (W * mean + k * prior) / (W + k),  W = sum of weights.
"""
import numpy as np, pandas as pd
from config import *

FIELD_MID = 10.5      # mid-field finishing position (constant prior, no data used)
DNF_PRIOR = 0.13      # approx field-wide DNF rate (constant prior)
DEFAULT_PARAMS = dict(h_short=3.0, h_long=15.0, c_con=0.5, c_drv=0.9, k_prior=2.0)

FEATURES = [
    # known before the race
    "grid", "quali_filled", "grid_minus_quali", "pit_lane_start",
    # constructor form (car strength)
    "con_fin_s", "con_fin_l", "con_quali_s", "con_quali_l", "con_dnf_l",
    # driver form
    "drv_fin_s", "drv_fin_l", "drv_quali_s", "drv_quali_l",
    # teammate gap (car-neutral driver signal; positive = worse than teammate)
    "tm_gap_fin_s", "tm_gap_fin_l", "tm_gap_quali_s", "tm_gap_quali_l",
    # racecraft: positions gained vs grid slot (finishers only)
    "gain_s", "gain_l",
    # history / cold start
    "drv_hist_w_l", "n_prior_races_drv", "is_new_to_team", "season_round",
]
BASELINE_COLS = ["bl_grid", "bl_drv5", "bl_con5"]
OUTCOME_COLS = ["pos", "fin", "dnf", "gain"]          # columns that must be hidden in the leakage test


def load_base():
    races = pd.read_csv(DATA_DIR / "races.csv")
    res = pd.read_csv(DATA_DIR / "results.csv")
    qual = pd.read_csv(DATA_DIR / "qualifying.csv")
    b = res.merge(qual[["race_id", "driver_id", "quali_pos"]], on=["race_id", "driver_id"], how="left")
    b = b.merge(races[["race_id", "date", "circuit_id"]], on="race_id")
    b["quali_pos"] = pd.to_numeric(b["quali_pos"], errors="coerce")        # NC / DSQ -> NaN
    b["date"] = pd.to_datetime(b["date"])
    order = races.sort_values(["season", "round"]).race_id.tolist()
    b["ord"] = b.race_id.map({r: i for i, r in enumerate(order)})
    b["quali_filled"] = b.quali_pos.fillna(b.grid)                          # fall back to grid slot
    b["pos"] = b.position_order.astype(float)
    b["fin"] = b.finished.astype(float)
    b["dnf"] = 1.0 - b.fin
    b["gain"] = np.where(b.fin == 1, b.grid - b.pos, np.nan)
    return b.sort_values(["ord", "driver_id"]).reset_index(drop=True)


def _wh(obs, query, h, c):
    """Weighted mean and total weight of PRIOR observations. obs/query: DataFrames with key, ord, season (+val for obs)."""
    groups = {k: (g.ord.values, g.season.values, g.val.values)
              for k, g in obs.dropna(subset=["val"]).groupby("key")}
    mean = np.full(len(query), np.nan); W = np.zeros(len(query))
    for i, (k, o, s) in enumerate(zip(query.key.values, query.ord.values, query.season.values)):
        if k not in groups:
            continue
        go, gs, gv = groups[k]
        m = go < o                                   # strictly earlier races only
        if not m.any():
            continue
        w = 0.5 ** ((o - go[m]) / h) * c ** (s - gs[m])
        W[i] = w.sum(); mean[i] = (w * gv[m]).sum() / W[i]
    return mean, W


def _shrink(mean, W, prior, k):
    return (W * np.where(np.isnan(mean), 0.0, mean) + k * prior) / (W + k)


def build_features(base, params=None):
    p = {**DEFAULT_PARAMS, **(params or {})}
    k = p["k_prior"]
    b = base.copy()
    H = {"s": p["h_short"], "l": p["h_long"]}

    # ---- constructor: one observation per team per race (mean of its cars) ----
    con = b.groupby(["team_key", "ord", "season"]).agg(fin=("pos", "mean"), q=("quali_filled", "mean"),
                                                       dnf=("dnf", "mean")).reset_index().rename(columns={"team_key": "key"})
    qc = b.rename(columns={"team_key": "key"})[["key", "ord", "season"]]
    for tag, h in H.items():
        for name, col, prior in (("con_fin", "fin", FIELD_MID), ("con_quali", "q", FIELD_MID)):
            m, W = _wh(con.assign(val=con[col]), qc, h, p["c_con"])
            b[f"{name}_{tag}"] = _shrink(m, W, prior, k)
    m, W = _wh(con.assign(val=con["dnf"]), qc, H["l"], p["c_con"])
    b["con_dnf_l"] = _shrink(m, W, DNF_PRIOR, k)

    # ---- teammate gaps (only races where the team ran exactly two cars) ----
    g = b.groupby(["ord", "team_key"])
    size = g.driver_id.transform("size")
    swap = lambda s: pd.Series(s.values[::-1], index=s.index)
    b["gap_fin"] = np.where(size == 2, b.pos - g.pos.transform(swap), np.nan)
    b["gap_quali"] = np.where(size == 2, b.quali_filled - g.quali_filled.transform(swap), np.nan)

    # ---- driver-level histories ----
    dobs = b.rename(columns={"driver_id": "key"})
    dq = dobs[["key", "ord", "season"]]
    for tag, h in H.items():
        for name, col, prior in (("drv_fin", "pos", b[f"con_fin_{tag}"].values),
                                 ("drv_quali", "quali_filled", b[f"con_quali_{tag}"].values),   # shrink toward the car's form
                                 ("tm_gap_fin", "gap_fin", 0.0), ("tm_gap_quali", "gap_quali", 0.0),
                                 ("gain", "gain", 0.0)):
            m, W = _wh(dobs.assign(val=dobs[col]), dq, h, p["c_drv"])
            b[f"{name}_{tag}"] = _shrink(m, W, prior, k)
            if name == "drv_fin" and tag == "l":
                b["drv_hist_w_l"] = W

    # ---- known-before-race and cold-start features ----
    b["grid_minus_quali"] = b.grid - b.quali_filled
    b["pit_lane_start"] = b.pit_lane_start.astype(int)
    b["n_prior_races_drv"] = b.groupby("driver_id").cumcount()
    b["is_new_to_team"] = (b.groupby(["driver_id", "team_key"]).cumcount() == 0).astype(int)
    b["season_round"] = b["round"]

    # ---- baselines: plain 5-race means (shifted by one race), grid ----
    b["bl_grid"] = b.grid.astype(float)
    b["bl_drv5"] = b.groupby("driver_id").pos.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(FIELD_MID)
    t = b.groupby(["team_key", "ord"]).pos.mean().reset_index().sort_values(["team_key", "ord"])
    t["bl_con5"] = t.groupby("team_key").pos.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    b = b.merge(t[["team_key", "ord", "bl_con5"]], on=["team_key", "ord"], how="left")
    b["bl_con5"] = b.bl_con5.fillna(FIELD_MID)

    # ---- labels, split, flags ----
    b["y_pos"] = b.pos
    b["y_podium"] = np.where(b.pos.isna(), np.nan, (b.pos <= 3).astype(float))
    b["y_top10"] = np.where(b.pos.isna(), np.nan, (b.pos <= 10).astype(float))
    b["split"] = np.select([b.season.isin(TRAIN_SEASONS), b.season.isin(VAL_SEASONS), b.season.isin(TEST_SEASONS)],
                           ["train", "val", "test"], default="other")
    b["warmup"] = (b.season == ALL_SEASONS[0]) & (b["round"] <= 3)          # almost no history yet
    keep = ["race_id", "ord", "date", "season", "round", "circuit_id", "driver_id", "team_key", "constructor_id",
            "split", "warmup", "finished", "y_pos", "y_podium", "y_top10"] + FEATURES + BASELINE_COLS
    return b[keep].sort_values(["ord", "driver_id"]).reset_index(drop=True)
