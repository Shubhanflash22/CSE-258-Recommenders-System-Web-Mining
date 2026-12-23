"""Feature builder (imported by 03_features.py and later by the tuning script). Not run directly.

Rule: every form feature for race r uses ONLY observations from races strictly before r.
Weight of an earlier observation:  0.5 ** (races_ago / h)  *  c ** (seasons_back)
  h  = half-life in races (short and long versions are both built)
  c  = discount per season boundary (drivers ~1: skill carries over; constructors ~0.5: car is rebuilt)
Thin history is shrunk toward a prior:  (W * mean + k * prior) / (W + k),  W = sum of weights.

Eras: driver histories (form, teammate gap, racecraft) are read from HISTORY_START (2000) onwards, so a driver's whole
career counts. Everything about CARS, reliability (DNFs) and circuits only uses MODEL_START (2014) onwards, because
cars, rules and reliability differ a lot in the V10/V8 years. Rows before MODEL_START are history only: they are not
returned and never used for training.
"""
import numpy as np, pandas as pd
from config import *

FIELD_MID = 10.5      # mid-field finishing position (constant prior, no data used)
DNF_PRIOR = 0.15      # approx field-wide DNF rate, hybrid era (constant prior)
CRASH_PRIOR = 0.06    # approx rate of collision / spin / accident retirements (constant prior)
MECH_PRIOR = 0.085    # approx rate of mechanical retirements (constant prior)
GAIN_PRIOR = 3.0      # approx mean |grid - finish| for finishers (constant prior)
TRK_C = 0.85          # discount per season for circuit history
K_TRK = 20.0          # circuit priors count as about one race of evidence
DEFAULT_PARAMS = dict(h_short=3.0, h_mid=8.0, h_long=15.0, c_con=0.5, c_drv=0.9, k_prior=2.0)

FEATURES = [
    # known before the race
    "grid", "quali_filled", "grid_minus_quali", "pit_lane_start",
    # constructor form (car strength); s = short, m = medium, l = long history window
    "con_fin_s", "con_fin_m", "con_fin_l", "con_quali_s", "con_quali_m", "con_quali_l", "con_dnf_l",
    # driver form
    "drv_fin_s", "drv_fin_m", "drv_fin_l", "drv_quali_s", "drv_quali_m", "drv_quali_l",
    # teammate gap (car-neutral driver signal; positive = worse than teammate)
    "tm_gap_fin_s", "tm_gap_fin_l", "tm_gap_quali_s", "tm_gap_quali_l",
    # racecraft: positions gained vs grid slot (finishers only)
    "gain_s", "gain_l",
    # history / cold start
    "drv_hist_w_l", "n_prior_races_drv", "is_new_to_team", "season_round",
    # reliability / DNF risk
    "drv_dnf_l", "drv_crash_l", "con_mech_l",
    # circuit
    "trk_street", "trk_overtake", "trk_dnf", "drv_trk_dev", "con_trk_dev",
    # qualifying pace (real lap-time gaps from Q1/Q2/Q3, known before the race)
    "q1_gap_pct", "q_gap_pct", "q_depth", "team_q1_gap_best", "drv_vs_tm_q1", "gap_ahead_pct", "gap_behind_pct",
    # free practice of the SAME weekend (lap-time gaps, FP1-FP3; sprint weekends have fewer sessions)
    "fp_gap_min", "fp_gap_mean", "fp_gap_last", "fp_n", "fp_rank", "team_fp_gap_best", "drv_vs_tm_fp",
    # sprint weekend (2021+): sprint result and sprint qualifying of the SAME weekend; all zero when there is no sprint
    "spr_has", "sq_has", "sq_gap_pct", "spr_pos_c", "spr_dnf", "spr_gain", "spr_team_pos_c",
]
REL_BASE = ["con_fin_s", "con_fin_l", "drv_fin_s", "drv_fin_l", "con_quali_s", "drv_quali_s", "q1_gap_pct", "fp_gap_min"]
REL_RK = [c + "_rk" for c in REL_BASE]          # percentile rank of the driver inside this race's field (0 = best)
REL_DM = [c + "_dm" for c in REL_BASE]          # value minus the median of this race's field (same units as the feature)
WET_COLS = ["wet_q", "wet_fp", "q_vs_fp"]       # weekend slower than the circuit's usual times -> rain / unusual conditions
EXTRA_COLS = REL_RK + REL_DM + WET_COLS      # tested in 10_extra_experiments.py, not used in the final model (no gain)
PRACTICE_COLS = ["fp_gap_min", "fp_gap_mean", "fp_gap_last", "fp_n", "fp_rank", "team_fp_gap_best", "drv_vs_tm_fp"]
SPRINT_COLS = ["spr_has", "sq_has", "sq_gap_pct", "spr_pos_c", "spr_dnf", "spr_gain", "spr_team_pos_c"]
BASELINE_COLS = ["bl_grid", "bl_drv5", "bl_con5"]
OUTCOME_COLS = ["pos", "fin", "dnf", "gain", "crash", "mech"]          # columns that must be hidden in the leakage test


def load_base():
    races = pd.read_csv(DATA_DIR / "races.csv")
    res = pd.read_csv(DATA_DIR / "results.csv")
    qual = pd.read_csv(DATA_DIR / "qualifying.csv")
    b = res.merge(qual[["race_id", "driver_id", "quali_pos", "q1", "q2", "q3"]], on=["race_id", "driver_id"], how="left")
    b = b.merge(races[["race_id", "date", "circuit_id", "circuit_type"]], on="race_id")
    b["quali_pos"] = pd.to_numeric(b["quali_pos"], errors="coerce")        # NC / DSQ -> NaN
    b["date"] = pd.to_datetime(b["date"])
    order = races.sort_values(["season", "round"]).race_id.tolist()
    b["ord"] = b.race_id.map({r: i for i, r in enumerate(order)})
    b["quali_filled"] = b.quali_pos.fillna(b.grid)                          # fall back to grid slot
    b["pos"] = b.position_order.astype(float)
    b["fin"] = b.finished.astype(float)
    b["dnf"] = 1.0 - b.fin
    b["gain"] = np.where(b.fin == 1, b.grid - b.pos, np.nan)
    why = b.reason_retired.fillna("").str.lower()
    crash_txt = why.str.contains("collision|accident|spun|spin|crash")
    other_txt = why.str.contains("illegal|underweight|ignored|withdrew|injury|safety|disqual|excluded")
    b["crash"] = (b.dnf == 1) & crash_txt                                   # driver / incident retirements
    b["mech"] = (b.dnf == 1) & ~crash_txt & ~other_txt                      # car failures
    b[["crash", "mech"]] = b[["crash", "mech"]].astype(float)
    b = b.sort_values(["ord", "driver_id"]).reset_index(drop=True)
    return add_wet_features(add_weekend_features(add_pace_features(b)))


def _secs(x):
    """'1:23.456' -> 83.456 seconds (NaN if missing)."""
    try:
        x = str(x)
        if ":" in x:
            m, s = x.split(":"); return 60 * float(m) + float(s)
        return float(x)
    except Exception:
        return np.nan


def add_pace_features(b):
    """Lap-time gaps from qualifying. Everything here comes from the SAME race's qualifying session, which is
    finished before the race starts, so it is known pre-race (no leakage). Gaps are percentages of the fastest time
    set in the same session, so they are comparable across circuits and seasons."""
    for q in ("q1", "q2", "q3"):
        b[q + "s"] = b[q].map(_secs)
    r = b.groupby("race_id")
    gap = {q: ((b[q + "s"] / r[q + "s"].transform("min") - 1) * 100).clip(upper=8.0)      # cap wet / red-flag outliers
           for q in ("q1", "q2", "q3")}
    depth = np.where(b.q3s.notna(), 3, np.where(b.q2s.notna(), 2, np.where(b.q1s.notna(), 1, 0)))
    deepest = np.where(depth == 3, gap["q3"], np.where(depth == 2, gap["q2"], gap["q1"]))
    slow = gap["q1"].groupby(b.race_id).transform(lambda s: s.quantile(0.75))      # fill for the few drivers with no time
    b["q1_gap_pct"] = gap["q1"].fillna(slow).fillna(2.0)
    b["q_gap_pct"] = pd.Series(deepest, index=b.index).fillna(b.q1_gap_pct)
    b["q_depth"] = depth
    b["team_q1_gap_best"] = b.groupby(["race_id", "team_key"]).q1_gap_pct.transform("min")
    tm_mean = b.groupby(["race_id", "team_key"]).q1_gap_pct.transform("sum")
    n_tm = b.groupby(["race_id", "team_key"]).q1_gap_pct.transform("size")
    b["drv_vs_tm_q1"] = np.where(n_tm == 2, b.q1_gap_pct - (tm_mean - b.q1_gap_pct), 0.0)
    o = b.sort_values(["race_id", "grid", "driver_id"])                              # neighbours on the starting grid
    ahead = o.groupby("race_id").q1_gap_pct.shift(1); behind = o.groupby("race_id").q1_gap_pct.shift(-1)
    b["gap_ahead_pct"] = (o.q1_gap_pct - ahead).fillna(0.0).reindex(b.index)         # > 0: slower than the car in front
    b["gap_behind_pct"] = (behind - o.q1_gap_pct).fillna(0.0).reindex(b.index)       # > 0: the car behind is slower
    return b


def add_weekend_features(b):
    """Free practice and sprint-weekend information of the SAME race weekend. All of these sessions finish before the
    main race starts, so they are known pre-race. Gaps are percentages of the fastest time of the same session
    (comparable across circuits and seasons) and are capped at 8 for wet / red-flag sessions."""
    key = ["race_id", "driver_id"]
    # ---------------- free practice ----------------
    pr = pd.read_csv(DATA_DIR / "practice.csv")
    pr["t"] = pr.time.map(_secs)
    pr = pr.dropna(subset=["t"])
    pr["gap"] = ((pr.t / pr.groupby(["race_id", "session"]).t.transform("min") - 1) * 100).clip(upper=8.0)
    fpt = pr.groupby(key).t.min().rename("fp_best_t").reset_index()
    wide = pr.pivot_table(index=key, columns="session", values="gap", aggfunc="min").reindex(columns=["fp1", "fp2", "fp3"])
    wide.columns = [c + "_gap" for c in wide.columns]
    b = b.merge(wide.reset_index(), on=key, how="left").merge(fpt, on=key, how="left")
    G = b[["fp1_gap", "fp2_gap", "fp3_gap"]]
    b["fp_n"] = G.notna().sum(axis=1).astype(float)
    fmin, fmean = G.min(axis=1), G.mean(axis=1)
    flast = b.fp3_gap.fillna(b.fp2_gap).fillna(b.fp1_gap)                        # latest session the driver set a time in
    slow = fmin.groupby(b.race_id).transform(lambda s: s.quantile(0.75)).fillna(2.0)   # fill for drivers with no time
    b["fp_gap_min"], b["fp_gap_mean"], b["fp_gap_last"] = fmin.fillna(slow), fmean.fillna(slow), flast.fillna(slow)
    b["fp_rank"] = b.groupby("race_id").fp_gap_min.rank(method="min")
    b["team_fp_gap_best"] = b.groupby(["race_id", "team_key"]).fp_gap_min.transform("min")
    tsum = b.groupby(["race_id", "team_key"]).fp_gap_min.transform("sum")
    ntm = b.groupby(["race_id", "team_key"]).fp_gap_min.transform("size")
    b["drv_vs_tm_fp"] = np.where(ntm == 2, b.fp_gap_min - (tsum - b.fp_gap_min), 0.0)
    # ---------------- sprint weekend ----------------
    sp = pd.read_csv(DATA_DIR / "sprint.csv")[key + ["position", "finished", "grid"]].rename(
        columns={"position": "spr_pos", "finished": "spr_fin", "grid": "spr_grid"})
    b = b.merge(sp, on=key, how="left")
    b["spr_has"] = b.groupby("race_id").spr_fin.transform(lambda s: float(s.notna().any()))
    nsp = b.groupby("race_id").spr_fin.transform("count")                         # number of sprint entrants
    took = b.spr_fin.notna()
    spr_pos = np.where(b.spr_fin == True, b.spr_pos, nsp)                          # retired in the sprint -> last
    b["spr_pos_c"] = np.where(took, spr_pos - (nsp + 1) / 2, 0.0)                  # centred on mid-field, 0 without a sprint
    b["spr_dnf"] = np.where(took & (b.spr_fin == False), 1.0, 0.0)
    b["spr_gain"] = np.where(took & (b.spr_fin == True) & b.spr_grid.notna(), b.spr_grid - b.spr_pos, 0.0)
    tm = b.assign(_c=np.where(took, b.spr_pos_c, np.nan)).groupby(["race_id", "team_key"])._c.transform("mean")
    b["spr_team_pos_c"] = tm.fillna(0.0)
    sq = pd.read_csv(DATA_DIR / "sprint_qualifying.csv")
    for q in ("sq1", "sq2", "sq3"):
        sq[q + "s"] = sq[q].map(_secs)
        sq[q + "g"] = ((sq[q + "s"] / sq.groupby("race_id")[q + "s"].transform("min") - 1) * 100).clip(upper=8.0)
    sq["sq_deep"] = sq.sq3g.fillna(sq.sq2g).fillna(sq.sq1g)
    b = b.merge(sq[key + ["sq_deep"]], on=key, how="left")
    b["sq_has"] = b.groupby("race_id").sq_deep.transform(lambda s: float(s.notna().any()))
    slow_sq = b.sq_deep.groupby(b.race_id).transform(lambda s: s.quantile(0.75))
    b["sq_gap_pct"] = np.where(b.sq_has == 1, b.sq_deep.fillna(slow_sq), 0.0)
    return b


def add_wet_features(b):
    """Was this weekend unusually slow for the circuit? Compares the weekend's fastest qualifying / practice time with the
    fastest of the circuit's previous (up to 3) visits. A large positive value means rain or unusual conditions, where the
    starting grid is a weaker guide. Uses only earlier visits plus this weekend's own pre-race sessions."""
    b["_bt"] = b[["q1s", "q2s", "q3s"]].min(axis=1)
    r = b.groupby("race_id").agg(ord=("ord", "first"), circuit=("circuit_id", "first"), best_q=("_bt", "min"),
                                 fp_best=("fp_best_t", "min")).reset_index().sort_values("ord")
    def vs_history(g, col):
        """% slower than the fastest of the previous 3 visits; visits whose time is not within 0.6-1.5x of this one
        (different layout, e.g. the 2020 Bahrain outer circuit) are ignored."""
        vals, out = g[col].values, []
        for i, v in enumerate(vals):
            prev = [x for x in vals[max(0, i - 3):i] if np.isfinite(x) and np.isfinite(v) and 0.6 < x / v < 1.5]
            out.append((v / min(prev) - 1) * 100 if prev else np.nan)
        return pd.Series(out, index=g.index)
    for col, name in (("best_q", "wet_q"), ("fp_best", "wet_fp")):
        r[name] = r.groupby("circuit", group_keys=False).apply(lambda g: vs_history(g, col), include_groups=False).clip(-3, 25)
    r["q_vs_fp"] = ((r.best_q / r.fp_best - 1) * 100).clip(-5, 25)
    b = b.drop(columns="_bt").merge(r[["race_id", "wet_q", "wet_fp", "q_vs_fp"]], on="race_id", how="left")
    b[["wet_q", "wet_fp", "q_vs_fp"]] = b[["wet_q", "wet_fp", "q_vs_fp"]].fillna(0.0)
    return b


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
    H = {"s": p["h_short"], "m": p["h_mid"], "l": p["h_long"]}
    mask = (b.season >= MODEL_START).values                  # model-era rows: the only rows we build features for
    M = b[mask]

    def put(col, obs, query, h, c, prior, kk):
        m, W = _wh(obs, query, h, c)
        b.loc[mask, col] = _shrink(m, W, prior, kk)
        return W

    # ---- constructor: one observation per team per race (mean of its cars), model era only ----
    con = M.groupby(["team_key", "ord", "season"]).agg(fin=("pos", "mean"), q=("quali_filled", "mean"),
                                                       dnf=("dnf", "mean"), mech=("mech", "mean")).reset_index().rename(columns={"team_key": "key"})
    qc = M.rename(columns={"team_key": "key"})[["key", "ord", "season"]]
    for tag, h in H.items():
        for name, col in (("con_fin", "fin"), ("con_quali", "q")):
            put(f"{name}_{tag}", con.assign(val=con[col]), qc, h, p["c_con"], FIELD_MID, k)
    put("con_dnf_l", con.assign(val=con["dnf"]), qc, H["l"], p["c_con"], DNF_PRIOR, k)
    put("con_mech_l", con.assign(val=con["mech"]), qc, H["l"], p["c_con"], MECH_PRIOR, k)

    # ---- teammate gaps (only races where the team ran exactly two cars; all years, for driver history) ----
    g = b.groupby(["ord", "team_key"])
    size = g.driver_id.transform("size")
    swap = lambda s: pd.Series(s.values[::-1], index=s.index)
    b["gap_fin"] = np.where(size == 2, b.pos - g.pos.transform(swap), np.nan)
    b["gap_quali"] = np.where(size == 2, b.quali_filled - g.quali_filled.transform(swap), np.nan)

    # ---- driver-level histories: whole career from HISTORY_START ----
    dobs = b.rename(columns={"driver_id": "key"})
    dq = dobs[mask][["key", "ord", "season"]]
    for tag, h in H.items():
        specs = (("drv_fin", "pos", b.loc[mask, f"con_fin_{tag}"].values),
                 ("drv_quali", "quali_filled", b.loc[mask, f"con_quali_{tag}"].values))      # shrink toward the car's form
        if tag != "m":                                                                      # teammate gap / racecraft: short and long only
            specs += (("tm_gap_fin", "gap_fin", 0.0), ("tm_gap_quali", "gap_quali", 0.0), ("gain", "gain", 0.0))
        for name, col, prior in specs:
            W = put(f"{name}_{tag}", dobs.assign(val=dobs[col]), dq, h, p["c_drv"], prior, k)
            if name == "drv_fin" and tag == "l":
                b.loc[mask, "drv_hist_w_l"] = W

    # ---- reliability of the driver (model era only: reliability and crash rates differ in older years) ----
    dm = dobs[mask]
    put("drv_dnf_l", dm.assign(val=dm["dnf"]), dq, H["l"], p["c_drv"], DNF_PRIOR, k)
    put("drv_crash_l", dm.assign(val=dm["crash"]), dq, H["l"], p["c_drv"], CRASH_PRIOR, k)

    # ---- circuit features: only earlier visits to the same circuit, model era only ----
    cobs = b[mask].rename(columns={"circuit_id": "key"})
    cq = cobs[["key", "ord", "season"]]
    put("trk_overtake", cobs.assign(val=cobs.gain.abs()), cq, 1e9, TRK_C, GAIN_PRIOR, K_TRK)
    put("trk_dnf", cobs.assign(val=cobs.dnf), cq, 1e9, TRK_C, DNF_PRIOR, K_TRK)
    b["trk_street"] = (b.circuit_type == "STREET").astype(int)
    # circuit-specific surprise: finish minus what the form-only expectation was before that race
    b["dev_drv"] = b.pos - b.drv_fin_l
    tmean = b.groupby(["ord", "team_key"]).pos.transform("mean")
    b["dev_con"] = tmean - b.con_fin_l
    dk = b[mask].assign(key=lambda d: d.driver_id + "|" + d.circuit_id); dk["val"] = dk.dev_drv
    ck = b[mask].assign(key=lambda d: d.team_key + "|" + d.circuit_id); ck["val"] = ck.dev_con
    put("drv_trk_dev", dk, dk[["key", "ord", "season"]], 1e9, TRK_C, 0.0, 3.0)
    put("con_trk_dev", ck, ck[["key", "ord", "season"]], 1e9, TRK_C, 0.0, 6.0)

    # ---- known-before-race and cold-start features ----
    b["grid_minus_quali"] = b.grid - b.quali_filled
    b["pit_lane_start"] = b.pit_lane_start.astype(int)
    b["n_prior_races_drv"] = b.groupby("driver_id").cumcount()
    b["is_new_to_team"] = (b.groupby(["driver_id", "team_key"]).cumcount() == 0).astype(int)
    b["season_round"] = b["round"]

    # ---- baselines: plain 5-race means (shifted by one race), grid ----
    b["bl_grid"] = b.grid.astype(float)
    b["bl_drv5"] = b.groupby("driver_id").pos.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean()).fillna(FIELD_MID)
    t = b[mask].groupby(["team_key", "ord"]).pos.mean().reset_index().sort_values(["team_key", "ord"])
    t["bl_con5"] = t.groupby("team_key").pos.transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    b = b.merge(t[["team_key", "ord", "bl_con5"]], on=["team_key", "ord"], how="left")
    b["bl_con5"] = b.bl_con5.fillna(FIELD_MID)

    # ---- position inside this race's field (all inputs are pre-race, so these are too) ----
    for c in REL_BASE:
        b[c + "_rk"] = b.groupby("race_id")[c].rank(pct=True)
        b[c + "_dm"] = b[c] - b.groupby("race_id")[c].transform("median")

    # ---- labels, split, flags ----
    b["y_pos"] = b.pos
    b["y_podium"] = np.where(b.pos.isna(), np.nan, (b.pos <= 3).astype(float))
    b["y_top10"] = np.where(b.pos.isna(), np.nan, (b.pos <= 10).astype(float))
    b["y_dnf"] = np.where(b.pos.isna(), np.nan, b.dnf)
    b["split"] = np.select([b.season.isin(TRAIN_SEASONS), b.season.isin(VAL_SEASONS), b.season.isin(TEST_SEASONS)],
                           ["train", "val", "test"], default="history")
    b["warmup"] = (b.season == MODEL_START) & (b["round"] <= 3)             # almost no car history yet
    keep = ["race_id", "ord", "date", "season", "round", "circuit_id", "driver_id", "team_key", "constructor_id",
            "split", "warmup", "finished", "y_pos", "y_podium", "y_top10", "y_dnf"] + FEATURES + EXTRA_COLS + BASELINE_COLS
    out = b[b.season >= MODEL_START][keep]
    return out.sort_values(["ord", "driver_id"]).reset_index(drop=True)
