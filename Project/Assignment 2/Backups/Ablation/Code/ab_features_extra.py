"""Feature groups built from the extra F1DB tables (data/x_*.csv). Every value is known before the race or comes from EARLIER races.
L driver profile | N circuit descriptors | O calendar | Q engine / power unit | R chassis and team continuity | T qualifying detail and grid penalties
U practice detail | W circuit-specific history (incl. retirement causes) | Y within-race ranks and z-scores | Z interactions
"""
import numpy as np, pandas as pd

NEW_GROUPS = list("LNOQRTUWYZ")
CRASH = {"Collision", "Collision damage", "Accident", "Spun off", "Accident damage", "Accident in qualifying", "Accident on formation lap",
         "Car damaged in qualifying", "Fatal accident"}


def _rel(s, grp):
    """percent gap to the best value of the same race (smaller time = better)"""
    return (s / s.groupby(grp).transform("min") - 1) * 100


def extra_columns(df, aux, hist, new):
    """df: sorted driver-race frame; aux: dict of x_* tables; hist: the history function; new: dict of columns built so far (read-only)."""
    e = aux["entry"].set_index(["race_id", "driver_id"]).reindex(pd.MultiIndex.from_arrays([df.race_id, df.driver_id]))
    e.index = df.index
    for c in [c for c in e.columns if c not in ("constructor_id", "engine_mfr", "entrant_id", "chassis_id", "engine_id", "reason_retired")]:
        e[c] = pd.to_numeric(e[c], errors="coerce")
    rac = aux["race"].set_index("race_id").reindex(df.race_id); rac.index = df.index
    drv = aux["driver"].set_index("driver_id").reindex(df.driver_id); drv.index = df.index
    cir = aux["circuit"].set_index("circuit_id").reindex(df.circuit_id); cir.index = df.index
    race = df.race_id; fin = df.finished.astype(bool)
    out = {}
    H = lambda key, v, lam, cs, prior=np.nan, k=0.0, tgt=df: hist(df[[key, "ord", "season"]].assign(val=v), tgt, key, lam, cs, prior, k)
    HA = lambda key, v, lam, cs, prior=np.nan, k=0.0: hist(df.assign(_v=v).groupby([key, "ord", "season"], as_index=False)._v.mean().rename(columns={"_v": "val"}), df, key, lam, cs, prior, k)
    team = df.team_key

    # L: driver profile (career counts are precomputed strictly before the race)
    date = pd.to_datetime(rac.date); age = (date - pd.to_datetime(drv.dob)).dt.days / 365.25
    starts = e.career_starts.astype(float)
    out["L_age"] = age.values; out["L_starts"] = starts.values; out["L_wins"] = e.career_wins.values; out["L_podiums"] = e.career_podiums.values
    out["L_win_rate"] = (e.career_wins / (starts + 3)).values; out["L_podium_rate"] = (e.career_podiums / (starts + 3)).values
    out["L_rookie"] = (starts < 20).astype(float).values; out["L_years_since_debut"] = (df.season - e.debut_season).values
    tm = lambda s: ((s.groupby([race, team]).transform("sum") - s) / (s.groupby([race, team]).transform("count") - 1).replace(0, np.nan))
    out["L_age_vs_tm"] = (age - tm(age)).values; out["L_starts_vs_tm"] = (starts - tm(starts)).values
    out["L_log_starts"] = np.log1p(starts).values
    out["L_age_sq"] = ((age - 28) ** 2).values

    # N: circuit descriptors
    out["N_len"] = rac.course_length.values; out["N_turns"] = rac.turns.values; out["N_turns_per_km"] = (rac.turns / rac.course_length).values
    out["N_laps"] = rac.laps.values; out["N_distance"] = rac.distance.values
    out["N_clockwise"] = (rac.direction == "CLOCKWISE").astype(float).values; out["N_road"] = (rac.circuit_type == "ROAD").astype(float).values
    out["N_lat_abs"] = cir.lat.abs().values; out["N_lon"] = cir.lon.values; out["N_lat"] = cir.lat.values

    # O: calendar and context
    out["O_round"] = rac["round"].values; out["O_n_rounds"] = rac.n_rounds.values; out["O_round_frac"] = (rac["round"] / rac.n_rounds).values
    out["O_month"] = date.dt.month.values; out["O_doy"] = date.dt.dayofyear.values
    rd = rac[["date", "season"]].assign(race_id=race.values).drop_duplicates("race_id").sort_values("date"); rd["d"] = pd.to_datetime(rd.date)
    rd["gap"] = rd.d.diff().dt.days; out["O_days_since_prev"] = race.map(rd.set_index("race_id").gap).values
    out["O_opener"] = (rac["round"] == 1).astype(float).values; out["O_finale"] = (rac["round"] == rac.n_rounds).astype(float).values
    out["O_season_idx"] = (df.season - 2014).values; out["O_sprint_format"] = (rac.quali_format != "KNOCKOUT").astype(float).values
    out["O_field"] = df.groupby("race_id").driver_id.transform("count").values

    # Q: engine / power unit
    eng = e.engine_mfr.fillna("none"); df2 = df.assign(_eng=eng.values, _gap=df._gap, _dnf=(~fin).astype(float))
    out["Q_works"] = (e.engine_mfr.astype(str) == df.constructor_id.astype(str).str.split("-").str[0]).astype(float).values
    out["Q_pace_eng"] = hist(df2.groupby(["_eng", "ord", "season"], as_index=False)._gap.mean().rename(columns={"_gap": "val"}), df2, "_eng", 0.9, 0.5)
    out["Q_dnf_eng"] = hist(df2.groupby(["_eng", "ord", "season"], as_index=False)._dnf.mean().rename(columns={"_dnf": "val"}), df2, "_eng", 0.95, 0.5, 0.1, 5.0)
    nc = df2.groupby(["race_id", "_eng"]).driver_id.transform("count"); out["Q_customers"] = nc.values
    first = df2.groupby("_eng").season.transform("min"); out["Q_eng_new"] = (df.season == first).astype(float).values
    out["Q_eng_years"] = (df.season - first).values
    out["Q_qgap_eng"] = hist(df2.assign(_q=df._qg).groupby(["_eng", "ord", "season"], as_index=False)._q.mean().rename(columns={"_q": "val"}), df2, "_eng", 0.9, 0.5)
    out["Q_eng_switch"] = (eng != eng.groupby(df.driver_id).shift(1)).astype(float).where(eng.groupby(df.driver_id).shift(1).notna(), 0.0).values

    # R: chassis and team continuity
    ch = e.chassis_id.fillna("none"); df2["_ch"] = ch.values
    cfirst = df2.groupby("_ch").ord.transform("min"); out["R_chassis_age"] = (df.ord - cfirst).values; out["R_chassis_new"] = (df.ord == cfirst).astype(float).values
    out["R_chassis_pace"] = hist(df2.groupby(["_ch", "ord", "season"], as_index=False)._gap.mean().rename(columns={"_gap": "val"}), df2, "_ch", 0.9, 0.2)
    out["R_chassis_dnf"] = hist(df2.groupby(["_ch", "ord", "season"], as_index=False)._dnf.mean().rename(columns={"_dnf": "val"}), df2, "_ch", 0.95, 0.3, 0.1, 5.0)
    tfirst = df.groupby("team_key").ord.transform("min"); out["R_team_age"] = (df.ord - tfirst).values
    prev_team = team.groupby(df.driver_id).shift(1); out["R_team_change"] = ((prev_team != team) & prev_team.notna()).astype(float).values
    out["R_entrant_changed"] = (e.entrant_id != e.entrant_id.groupby(df.driver_id).shift(1)).astype(float).where(e.entrant_id.groupby(df.driver_id).shift(1).notna(), 0.0).values

    # T: qualifying detail and grid penalties (known after qualifying)
    for q in ("q1_s", "q2_s", "q3_s"): out[f"T_{q[:2]}_gap"] = _rel(e[q], race).values
    out["T_reached_q2"] = e.q2_s.notna().astype(float).values; out["T_reached_q3"] = e.q3_s.notna().astype(float).values
    out["T_q_laps"] = e.q_laps.values; out["T_q_pos"] = e.q_pos.values
    out["T_pen"] = e.grid_penalty.fillna(0).values; out["T_pen_other"] = e.grid_penalty_other.fillna(0).values; out["T_pen_time"] = e.grid_time_s.fillna(0).values
    out["T_grid_drop"] = (df.grid - e.q_pos).values
    out["T_q2_vs_q1"] = ((e.q2_s / e.q1_s - 1) * 100).values; out["T_q3_vs_q2"] = ((e.q3_s / e.q2_s - 1) * 100).values
    out["T_q_best_gap"] = _rel(e[["q1_s", "q2_s", "q3_s"]].min(axis=1), race).values

    # U: practice detail
    gaps = []
    for i in (1, 2, 3):
        out[f"U_fp{i}_pos"] = e[f"fp{i}_pos"].values; out[f"U_fp{i}_gap"] = _rel(e[f"fp{i}_s"], race).values; out[f"U_fp{i}_laps"] = e[f"fp{i}_laps"].values; gaps.append(_rel(e[f"fp{i}_s"], race))
    G = pd.concat(gaps, axis=1); out["U_fp_best_gap"] = G.min(axis=1).values; out["U_fp_mean_gap"] = G.mean(axis=1).values
    out["U_fp_trend"] = (G.iloc[:, -1] - G.iloc[:, 0]).values
    out["U_fp_laps_total"] = e[["fp1_laps", "fp2_laps", "fp3_laps"]].sum(axis=1, min_count=1).values
    out["U_fp_pos_mean"] = e[["fp1_pos", "fp2_pos", "fp3_pos"]].mean(axis=1).values

    # W: circuit-specific history and retirement causes (reason_retired is an outcome, read only from earlier races)
    rr = e.reason_retired.fillna(""); crash = rr.isin(CRASH).astype(float); mech = ((rr != "") & ~rr.isin(CRASH)).astype(float)
    kd = df.driver_id + "|" + df.circuit_id; kt = df.team_key + "|" + df.circuit_id; dk = df.assign(_k=kd)
    out["W_drv_trk_gc"] = hist(dk.assign(val=(df.grid - df.y_pos).where(fin))[["_k", "ord", "season", "val"]], dk, "_k", 1.0, 0.9, 0.0, 2.0)
    out["W_team_trk_gap"] = hist(df.assign(_k=kt, val=df._gap)[["_k", "ord", "season", "val"]], df.assign(_k=kt), "_k", 1.0, 0.8)
    out["W_trk_crash"] = hist(df.assign(val=crash.values).groupby(["circuit_id", "ord", "season"], as_index=False).val.mean(), df, "circuit_id", 1.0, 0.9, 0.08, 2.0)
    out["W_trk_mech"] = hist(df.assign(val=mech.values).groupby(["circuit_id", "ord", "season"], as_index=False).val.mean(), df, "circuit_id", 1.0, 0.9, 0.08, 2.0)
    out["W_drv_crash"] = H("driver_id", crash.values, 0.97, 0.9, 0.08, 8.0); out["W_drv_mech"] = H("driver_id", mech.values, 0.97, 0.9, 0.08, 8.0)
    out["W_team_mech"] = HA("team_key", mech.values, 0.95, 0.5, 0.08, 5.0); out["W_team_crash"] = HA("team_key", crash.values, 0.95, 0.7, 0.08, 5.0)
    out["W_drv_trk_n"] = dk.groupby("_k").cumcount().values
    out["W_drv_trk_dnf"] = hist(dk.assign(val=(~fin).astype(float))[["_k", "ord", "season", "val"]], dk, "_k", 1.0, 0.9, 0.1, 3.0)

    # Y: within-race ranks and z-scores of the strongest earlier features
    base = {"grid": df.grid, "Y_E_car": pd.Series(new["E_car"], index=df.index), "Y_D_pace_drv": pd.Series(new["D_pace_drv_s"], index=df.index),
            "Y_E_pace": pd.Series(new["E_pace_cs"], index=df.index), "Y_I_als": pd.Series(new["I_als_k4"], index=df.index), "Y_K_item": pd.Series(new["K_item_k8"], index=df.index),
            "Y_q1": df.q1_gap_pct}
    for nm, s in base.items():
        g = s.groupby(race); nm = nm if nm.startswith("Y_") else "Y_" + nm
        out[nm + "_rank"] = g.rank(method="min").values; out[nm + "_z"] = ((s - g.transform("mean")) / g.transform("std").replace(0, np.nan)).values
        out[nm + "_pctile"] = g.rank(pct=True).values
    out["Y_n_better_car"] = out["Y_E_car_rank"] - 1

    # Z: interactions
    fld = out["O_field"]; gr = df.grid.where(df.grid > 0, np.nan)
    out["Z_grid_pct"] = (gr / fld).values; out["Z_grid_x_pass"] = (gr * df.trk_overtake).values; out["Z_grid_x_bpass"] = (gr * pd.Series(new["B_pass_pred"], index=df.index)).values
    out["Z_car_x_grid"] = (pd.Series(new["E_car"], index=df.index) * gr).values; out["Z_pen_x_pass"] = (out["T_pen"] * df.trk_overtake.values)
    out["Z_age_x_starts"] = out["L_age"] * np.log1p(out["L_starts"]); out["Z_rookie_x_street"] = out["L_rookie"] * df.trk_street.values
    out["Z_dnf_x_crash"] = df.drv_dnf_l.values * out["W_trk_crash"]; out["Z_gc_x_grid"] = pd.Series(new["A_gc_drv_l"], index=df.index).mul(gr).values
    return out
