"""00 - Build Ablation/data from the project's own files. Run once on the laptop (needs Output/features and Input/raw);
the resulting data folder is all the cluster needs.

Reads : ../Output/features/features_tuned.csv, ../Input/raw/f1db/data/seasons/*/races/*/ (yml)
Writes: data/pack.csv, data/race_extra.csv, data/races.csv
"""
import sys, yaml, pandas as pd, numpy as np
from pathlib import Path
from ab_config import *

ROOT = HERE.parent
feat = ROOT / "Output" / "features" / "features_tuned.csv"
SRC = ROOT / "Input" / "raw" / "f1db" / "data" / "seasons"
if len(sys.argv) > 2: feat, SRC = Path(sys.argv[1]), Path(sys.argv[2])
assert feat.exists() and SRC.exists(), f"missing {feat} or {SRC}"
Y = lambda p: yaml.load(open(p, encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) if p.exists() else None

def secs(s):
    if s is None: return np.nan
    s = str(s).strip().replace("+", "")
    try:
        parts = [float(x) for x in s.split(":")]
    except ValueError:
        return np.nan
    t = 0.0
    for p in parts: t = t * 60 + p
    return t

rows, races = [], []
for yr in range(2014, 2026):
    for rd in sorted((SRC / str(yr) / "races").iterdir()):
        meta = Y(rd / "race.yml"); rid = meta["id"]
        res = Y(rd / "race-results.yml") or []
        stops = Y(rd / "pit-stops.yml") or []
        fl = Y(rd / "fastest-laps.yml") or []
        dotd = Y(rd / "driver-of-the-day-results.yml") or []
        races.append(dict(race_id=rid, season=yr, laps=meta.get("laps"), scheduled_laps=meta.get("scheduledLaps"),
                          course_length=meta.get("courseLength"), turns=meta.get("turns"), circuit_id=meta["circuitId"]))
        st = pd.DataFrame(stops) if stops else pd.DataFrame(columns=["driverId", "stop", "lap", "time"])
        if len(st): st["t"] = st.time.map(secs)
        flm = {r["driverId"]: (r.get("position"), secs(r.get("time"))) for r in fl}
        dm = {r["driverId"]: r.get("percentage") for r in dotd}
        win_t = secs(res[0].get("time")) if res else np.nan
        for r in res:
            d = r["driverId"]; g = st[st.driverId == d] if len(st) else st
            rows.append(dict(race_id=rid, driver_id=d, laps_done=r.get("laps"), time_s=secs(r.get("time")),
                             gap_s=secs(r.get("gap")) if (r.get("gap") and "lap" not in str(r.get("gap"))) else np.nan,
                             time_penalty_s=secs(r.get("timePenalty")) if r.get("timePenalty") else 0.0,
                             points=r.get("points") or 0.0, winner_time_s=win_t,
                             n_stops=len(g), pit_time_sum=g.t.sum() if len(g) else 0.0, pit_time_mean=g.t.mean() if len(g) else np.nan,
                             pit_time_max=g.t.max() if len(g) else np.nan,
                             first_stop_lap=g.lap.min() if len(g) else np.nan, last_stop_lap=g.lap.max() if len(g) else np.nan,
                             fl_pos=flm.get(d, (np.nan, np.nan))[0], fl_time_s=flm.get(d, (np.nan, np.nan))[1],
                             dotd_pct=dm.get(d, np.nan)))
ex = pd.DataFrame(rows); rc = pd.DataFrame(races)
ex = ex.merge(rc[["race_id", "laps"]].rename(columns={"laps": "race_laps"}), on="race_id")
ex["laps_down"] = (ex.race_laps - ex.laps_done).clip(lower=0)
# percent gap to the winner: exact for lead-lap finishers; lapped cars get (laps down) / (race laps) + 0.5 percent (a floor, not exact)
ex["gap_pct"] = np.where(ex.laps_down == 0, (ex.time_s - ex.winner_time_s) / ex.winner_time_s * 100,
                         ex.laps_down / ex.race_laps * 100 + 0.5)
ex.loc[ex.time_s.isna() & (ex.laps_down == 0), "gap_pct"] = np.nan
ex.to_csv(DATA / "race_extra.csv", index=False); rc.to_csv(DATA / "races.csv", index=False)
f = pd.read_csv(feat); f.to_csv(DATA / "pack.csv", index=False)
print("pack", f.shape, "| race_extra", ex.shape, "| gap_pct available for", f"{ex.gap_pct.notna().mean():.0%}", "of driver-races")
