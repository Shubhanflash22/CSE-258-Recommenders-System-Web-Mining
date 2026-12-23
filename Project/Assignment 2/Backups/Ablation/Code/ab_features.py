"""Candidate features for the ablation study. Every feature is a function of EARLIER races only (checked by leakage_test.py).

build(pack, extra) -> DataFrame with the pack columns plus new columns named <Group>_<name>.
Groups: A clean overtaking | B era passing level | C field closeness | D race-pace history | E car/driver split |
        F pit stops and strategy | G fastest lap / driver of the day | H championship standing before the race |
        I ALS latent factors | J SVD (soft-impute) | K neighbour collaborative filtering   (I, J, K in ab_latent.py)
"""
import warnings
import numpy as np, pandas as pd
from ab_latent import latent_columns
from ab_features_extra import extra_columns, NEW_GROUPS
from ab_config import DATA
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

GROUPS = list("ABCDEFGHIJK") + NEW_GROUPS                 # 21 feature groups; with the base switches P S M X there are 25 on/off switches
ORIG = "ABCDEFGHIJKPSMX"                                  # the first 15 switches (32,768 combinations)
OUTCOME = ["finished", "y_pos", "y_podium", "y_top10", "y_dnf"]
EXTRA_OUTCOME = ["laps_done", "time_s", "gap_s", "time_penalty_s", "points", "winner_time_s", "n_stops", "pit_time_sum",
                 "pit_time_mean", "pit_time_max", "first_stop_lap", "last_stop_lap", "fl_pos", "fl_time_s", "dotd_pct",
                 "laps_down", "gap_pct"]


def hist(obs, tgt, key, lam, cs, prior=np.nan, k=0.0):
    """Discounted mean of the observations of the same key in strictly EARLIER races (by ord).
    weight = lam ** (races back) * cs ** (seasons back); shrunk toward `prior` with strength k."""
    out = np.full(len(tgt), np.nan)
    obs = obs[obs.val.notna()]
    og = {kk: g for kk, g in obs.groupby(key)}
    for kk, ti in tgt.groupby(key).indices.items():
        O = og.get(kk)
        if O is None:
            if np.isfinite(prior) and k > 0: out[ti] = prior
            continue
        d = tgt.ord.values[ti][:, None] - O.ord.values[None, :]
        ds = np.clip(tgt.season.values[ti][:, None] - O.season.values[None, :], 0, None)
        w = np.where(d > 0, np.power(lam, np.clip(d, 0, None)) * np.power(cs, ds), 0.0)
        sw, sv = w.sum(1), (w * O.val.values[None, :]).sum(1)
        if np.isfinite(prior) and k > 0: res = (sv + k * prior) / (sw + k)
        else: res = np.where(sw > 1e-9, sv / np.maximum(sw, 1e-9), np.nan)
        out[ti] = res
    return out


def _agg(df, key, val, how="mean"):
    return df.groupby([key, "ord", "season"], as_index=False)[val].agg(how).rename(columns={val: "val"})


def load_inputs():
    pack = pd.read_csv(DATA / "pack.csv"); extra = pd.read_csv(DATA / "race_extra.csv"); races = pd.read_csv(DATA / "races.csv")
    aux = {k: pd.read_csv(DATA / f"x_{k}.csv") for k in ("entry", "race", "driver", "circuit")}
    return pack, extra, races, aux


def build(pack, extra, races, aux):
    df = pack.merge(extra, on=["race_id", "driver_id"], how="left").merge(
        races[["race_id", "laps", "circuit_id"]].rename(columns={"circuit_id": "_c"}), on="race_id", how="left")
    df = df.sort_values(["ord", "grid", "driver_id"]).reset_index(drop=True)
    fin = df.finished.astype(bool)
    df["_gap"] = np.where(fin, df.gap_pct.clip(upper=6), np.nan)                          # race gap to winner, finishers, capped
    med = df.groupby("race_id")._gap.transform("median"); df["_gapm"] = df._gap - med
    df["_qg"] = df.q_gap_pct.clip(upper=8)
    df["_tm_gap"] = (df.groupby(["race_id", "team_key"])._gap.transform("sum") - df._gap.fillna(0)) / \
                    (df.groupby(["race_id", "team_key"])._gap.transform("count") - df._gap.notna()).replace(0, np.nan)
    df["_dgap"] = df._gap - df._tm_gap                                                   # race pace relative to the teammate
    qtm = (df.groupby(["race_id", "team_key"])._qg.transform("sum") - df._qg.fillna(0)) / \
          (df.groupby(["race_id", "team_key"])._qg.transform("count") - df._qg.notna()).replace(0, np.nan)
    df["_dq"] = df._qg - qtm
    df["_rmq"] = df._gap - df._qg                                                        # Sunday minus Saturday (positive = loses ground)
    # attrition-free gain: places gained minus the retirees who started ahead
    g = df.grid.where(df.grid > 0, 99)
    ahead = np.zeros(len(df))
    for rid, ix in df.groupby("race_id").indices.items():
        gr, nf = g.values[ix], ~fin.values[ix]
        ahead[ix] = [(nf & (gr < x)).sum() for x in gr]
    df["_ahead_ret"] = ahead
    df["_gc"] = np.where(fin, (df.grid - df.y_pos) - ahead, np.nan)
    df["_agc"] = df._gc.abs()
    D = df[["ord", "season"]].copy()
    T = lambda **kw: pd.concat([df[["ord", "season"] + list(kw.values())]], axis=1)
    new = {}

    # ---------------- A: clean overtaking ----------------
    for nm, lam, cs in (("s", 0.85, 0.6), ("l", 0.97, 0.85)):
        new[f"A_gc_drv_{nm}"] = hist(df.assign(val=df._gc)[["driver_id", "ord", "season", "val"]], df, "driver_id", lam, cs, 0.0, 2.0)
    new["A_gc_team_l"] = hist(_agg(df.assign(_v=df._gc), "team_key", "_v"), df, "team_key", 0.97, 0.6, 0.0, 2.0)
    crace = df.groupby(["circuit_id", "ord", "season"], as_index=False).agg(val=("_agc", "mean"), att=("_ahead_ret", "mean"))
    new["A_trk_pass_clean"] = hist(crace[["circuit_id", "ord", "season", "val"]], df, "circuit_id", 1.0, 0.85, 2.0, 1.0)
    new["A_trk_attrition"] = hist(crace.assign(val=crace.att)[["circuit_id", "ord", "season", "val"]], df, "circuit_id", 1.0, 0.85, 1.0, 1.0)
    new["A_trk_pass_signed"] = hist(df.assign(val=df._gc)[["circuit_id", "ord", "season", "val"]].groupby(["circuit_id", "ord", "season"], as_index=False).val.mean(),
                                    df, "circuit_id", 1.0, 0.85, 0.0, 1.0)

    # ---------------- B: era passing level ----------------
    lvl = df.groupby("ord", as_index=False).agg(season=("season", "first"), val=("_agc", "mean")); lvl["k"] = 1
    allr = df.assign(k=1)
    rl = pd.DataFrame({"k": 1, "ord": lvl.ord, "season": lvl.season, "val": lvl.val})
    t = df[["ord", "season"]].assign(k=1)
    new["B_level_s"] = hist(rl, t, "k", 0.88, 1.0)
    new["B_level_l"] = hist(rl, t, "k", 0.97, 1.0)
    new["B_level_season"] = hist(rl, t, "k", 1.0, 0.0, np.nan, 0.0)
    lv_r = pd.Series(new["B_level_l"], index=df.index).groupby(df.ord).first()
    rat = lvl.assign(val=lvl.val / lvl.ord.map(lv_r))
    cr = df.groupby("ord", as_index=False).agg(circuit_id=("circuit_id", "first"), season=("season", "first")).merge(rat[["ord", "val"]], on="ord")
    new["B_trk_rel"] = hist(cr[["circuit_id", "ord", "season", "val"]], df, "circuit_id", 1.0, 0.9, 1.0, 1.0)
    new["B_pass_pred"] = new["B_trk_rel"] * np.nan_to_num(new["B_level_s"], nan=np.nanmean(new["B_level_s"]))

    # ---------------- C: field closeness (same weekend, known before the race) ----------------
    for col, nm in (("q1_gap_pct", "q1"), ("fp_gap_min", "fp")):
        v = df[col].clip(upper=8)
        grp = v.groupby(df.race_id)
        new[f"C_{nm}_std"] = grp.transform("std").values
        new[f"C_{nm}_iqr"] = (grp.transform(lambda s: s.quantile(.75) - s.quantile(.25))).values
        new[f"C_{nm}_p90p10"] = (grp.transform(lambda s: s.quantile(.9) - s.quantile(.1))).values
    tq = df.drop_duplicates(["race_id", "team_key"]).assign(v=lambda d: d.team_q1_gap_best.clip(upper=8))
    new["C_team_spread"] = df.race_id.map(tq.groupby("race_id").v.std()).values
    new["C_team_top5_gap"] = df.race_id.map(tq.groupby("race_id").v.apply(lambda s: s.nsmallest(5).max() - s.min())).values
    new["C_spread_x_trk"] = new["C_q1_iqr"] * df.trk_overtake.values
    new["C_spread_x_pass"] = new["C_q1_iqr"] * new["B_pass_pred"]

    # ---------------- D: race-pace history ----------------
    dg = df[["driver_id", "ord", "season"]].assign(val=df._gap)
    tg = _agg(df.assign(_v=df._gap), "team_key", "_v")
    for nm, lam, cs in (("s", 0.85, 0.5), ("l", 0.96, 0.6)):
        new[f"D_pace_team_{nm}"] = hist(tg, df, "team_key", lam, cs)
    for nm, lam, cs in (("s", 0.85, 0.85), ("l", 0.97, 0.9)):
        new[f"D_pace_drv_{nm}"] = hist(dg, df, "driver_id", lam, cs)
    new["D_pace_med_team"] = hist(_agg(df.assign(_v=df._gapm), "team_key", "_v"), df, "team_key", 0.9, 0.5)
    new["D_rmq_team"] = hist(_agg(df.assign(_v=df._rmq), "team_key", "_v"), df, "team_key", 0.93, 0.6, 0.0, 2.0)
    new["D_rmq_drv"] = hist(df[["driver_id", "ord", "season"]].assign(val=df._rmq), df, "driver_id", 0.95, 0.85, 0.0, 2.0)
    new["D_exp_gap"] = np.nan_to_num(new["D_pace_team_s"]) + np.nan_to_num(new["D_rmq_team"])

    # ---------------- E: car / driver split ----------------
    car = hist(tg, df, "team_key", 0.88, 0.5)
    skill = hist(df[["driver_id", "ord", "season"]].assign(val=df._dgap), df, "driver_id", 0.97, 0.9, 0.0, 3.0)
    skq = hist(df[["driver_id", "ord", "season"]].assign(val=df._dq), df, "driver_id", 0.97, 0.9, 0.0, 3.0)
    dabs = hist(dg, df, "driver_id", 0.97, 0.9)
    new.update({"E_car": car, "E_skill": skill, "E_skill_q": skq, "E_drv_abs": dabs, "E_pace_cs": car + skill})
    for w in (50, 65, 80): new[f"E_pace_w{w}"] = (w / 100) * car + (1 - w / 100) * dabs
    new["E_switch_gap"] = dabs - car                                   # how far the driver's own history is from the current car

    # ---------------- F: pit stops and strategy ----------------
    new["F_pit_time_team"] = hist(_agg(df.assign(_v=df.pit_time_mean), "team_key", "_v"), df, "team_key", 0.9, 0.7)
    new["F_stops_team"] = hist(_agg(df.assign(_v=df.n_stops.where(fin)), "team_key", "_v"), df, "team_key", 0.9, 0.6)
    tr = df.groupby(["circuit_id", "ord", "season"], as_index=False).agg(s=("n_stops", lambda x: x[fin.loc[x.index]].mean()),
                                                                         f=("first_stop_lap", "mean"), L=("laps", "first"))
    new["F_stops_trk"] = hist(tr.rename(columns={"s": "val"})[["circuit_id", "ord", "season", "val"]], df, "circuit_id", 1.0, 0.9)
    new["F_first_stop_trk"] = hist(tr.assign(val=tr.f / tr.L)[["circuit_id", "ord", "season", "val"]], df, "circuit_id", 1.0, 0.9)
    new["F_penalty_drv"] = hist(df[["driver_id", "ord", "season"]].assign(val=(df.time_penalty_s > 0).astype(float)), df, "driver_id", 0.97, 0.9, 0.05, 5.0)

    # ---------------- G: fastest lap / driver of the day ----------------
    new["G_fl_drv"] = hist(df[["driver_id", "ord", "season"]].assign(val=(df.fl_pos == 1).astype(float)), df, "driver_id", 0.95, 0.8, 0.05, 5.0)
    new["G_fl_team"] = hist(_agg(df.assign(_v=(df.fl_pos == 1).astype(float)), "team_key", "_v", "max"), df, "team_key", 0.95, 0.5, 0.05, 5.0)
    new["G_dotd_drv"] = hist(df[["driver_id", "ord", "season"]].assign(val=df.dotd_pct), df, "driver_id", 0.97, 0.9)

    # ---------------- H: championship standing before the race ----------------
    df["_pts"] = df.points.fillna(0.0)
    for key, nm in (("driver_id", "drv"), ("team_key", "team")):
        pr = df.groupby([key, "season", "ord"], as_index=False)._pts.sum()
        pr["cum"] = pr.groupby([key, "season"])._pts.transform(lambda x: x.cumsum().shift(1, fill_value=0.0)).round(6)
        pr["tot"] = pr.groupby([key, "season"])._pts.transform("sum")
        d2 = df[[key, "season", "ord"]].merge(pr[[key, "season", "ord", "cum"]], on=[key, "season", "ord"], how="left")
        mx = d2.assign(cum=d2.cum.values).groupby(["season", "ord"]).cum.transform("max")
        share = (d2.cum / mx.replace(0, np.nan)).values
        new[f"H_pts_share_{nm}"] = share
        prev = pr.groupby([key, "season"], as_index=False).tot.first(); prev["season"] += 1
        pm = prev.assign(m=prev.groupby("season").tot.transform("max")); pm["ps"] = pm.tot / pm.m
        new[f"H_prev_share_{nm}"] = df[[key, "season"]].merge(pm[[key, "season", "ps"]], on=[key, "season"], how="left").ps.values
        new[f"H_pts_rank_{nm}"] = pd.Series(d2.cum.values).groupby([df.season.values, df.ord.values]).rank(ascending=False, method="min").values

    new.update(latent_columns(df))                                       # I, J, K: latent factors, SVD, neighbours (ab_latent.py)
    new.update(extra_columns(df, aux, hist, new))                        # L N O Q R T U W Y Z (ab_features_extra.py)
    newdf = pd.DataFrame(new, index=df.index)
    out = pd.concat([df[pack.columns], newdf], axis=1)
    out["_id_driver"], out["_id_team"], out["_id_circuit"] = (pd.factorize(df[c])[0] for c in ("driver_id", "team_key", "circuit_id"))
    out["y_gap"] = df._gap.values                       # outcome (race gap to the winner, finishers): a TARGET, never a feature
    return out


def new_columns(out, pack_cols):
    return [c for c in out.columns if c not in pack_cols]
