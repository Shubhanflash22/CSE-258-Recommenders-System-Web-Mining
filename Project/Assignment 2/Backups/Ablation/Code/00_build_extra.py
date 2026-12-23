"""00b - Build the extra raw-data tables (everything F1DB offers that the pack does not use). Run once on the laptop (needs Input/raw);
the resulting CSVs in data/ are all the cluster needs.

Reads : ../Input/raw/f1db/data  (seasons/*/races/*, seasons/*/entrants.yml, drivers/, circuits/)
Writes: data/x_entry.csv   per (race, driver): engine manufacturer, chassis, engine, qualifying Q1/Q2/Q3 times and laps, practice 1/2/3 times,
                           positions and laps, grid penalty, retirement reason, driver career starts/wins/podiums BEFORE the race
        data/x_race.csv    per race: date, round, rounds in the season, qualifying format, circuit type/direction, length, turns, distance
        data/x_driver.csv  per driver: date of birth, nationalities
        data/x_circuit.csv per circuit: type, direction, length, turns, latitude, longitude, country
Career counts use only races strictly before the one they belong to (all seasons since 1950 in F1DB).
"""
import sys, yaml, pandas as pd, numpy as np
from pathlib import Path
from ab_config import *

ROOT = HERE.parent
SRC = ROOT / "Input" / "raw" / "f1db" / "data"
if len(sys.argv) > 1: SRC = Path(sys.argv[1])
assert SRC.exists(), f"missing {SRC}"
Y = lambda p: yaml.load(open(p, encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)) if p.exists() else None


def secs(s):
    if s is None or s == "": return np.nan
    try: parts = [float(x) for x in str(s).strip().replace("+", "").split(":")]
    except ValueError: return np.nan
    t = 0.0
    for p in parts: t = t * 60 + p
    return t


def rounds_of(txt):
    out = set()
    for part in str(txt or "").replace(" ", "").split(","):
        if not part: continue
        a, _, b = part.partition("-")
        try: out |= set(range(int(a), int(b or a) + 1))
        except ValueError: pass
    return out


def penalty(v):
    if v is None or v == "": return 0.0, 0.0
    s = str(v).strip()
    if s.isdigit(): return float(s), 0.0
    return (20.0 if s.upper() == "SFB" else np.nan), 1.0          # SFB = start from the back of the grid; other codes are flagged


career = {}                                                       # driver -> [starts, wins, podiums] before the current race
first_year = {}
rows, races = [], []
for ydir in sorted((SRC / "seasons").iterdir(), key=lambda p: int(p.name)):
    yr = int(ydir.name); rdirs = sorted((ydir / "races").iterdir()) if (ydir / "races").exists() else []
    ent = (Y(ydir / "entrants.yml") or []) if yr >= 2014 else []
    emap, cmap = {}, {}
    for e in ent:
        for d in e.get("drivers", []) or []:
            if d.get("testDriver"): continue
            emap.setdefault((d["driverId"]), []).append((rounds_of(d.get("rounds")), e))
        cmap.setdefault(e.get("constructorId"), e)
    for rd in rdirs:
        meta = Y(rd / "race.yml"); res = Y(rd / "race-results.yml") or []
        if not meta: continue
        rid, rnd = meta["id"], meta["round"]
        if yr >= 2014:
            races.append(dict(race_id=rid, season=yr, round=rnd, n_rounds=len(rdirs), date=meta.get("date"), gp_id=meta.get("grandPrixId"),
                              quali_format=meta.get("qualifyingFormat"), circuit_type=meta.get("circuitType"), direction=meta.get("direction"),
                              course_length=meta.get("courseLength"), turns=meta.get("turns"), laps=meta.get("laps"), distance=meta.get("distance"), circuit_id=meta.get("circuitId")))
            qual = {r["driverId"]: r for r in (Y(rd / "qualifying-results.yml") or [])}
            fp = [{r["driverId"]: r for r in (Y(rd / f"free-practice-{k}-results.yml") or [])} for k in (1, 2, 3)]
            grid = {r["driverId"]: r for r in (Y(rd / "starting-grid-positions.yml") or [])}
        for r in res:
            d = r["driverId"]; c = career.setdefault(d, [0, 0, 0]); first_year.setdefault(d, yr)
            if yr >= 2014:
                cands = emap.get(d, []); e = next((x for rr, x in cands if rnd in rr), cands[0][1] if cands else cmap.get(r.get("constructorId"), {}))
                q = qual.get(d, {}); g = grid.get(d, {}); pen, penflag = penalty(g.get("gridPenalty"))
                row = dict(race_id=rid, driver_id=d, constructor_id=r.get("constructorId"), engine_mfr=r.get("engineManufacturerId"), entrant_id=e.get("entrantId"),
                           chassis_id=e.get("chassisId"), engine_id=e.get("engineId"),
                           q1_s=secs(q.get("q1")), q2_s=secs(q.get("q2")), q3_s=secs(q.get("q3")), q_laps=q.get("laps"), q_pos=q.get("position"),
                           grid_penalty=pen, grid_penalty_other=penflag, grid_time_s=secs(g.get("time")),
                           reason_retired=(r.get("reasonRetired") or ""), career_starts=c[0], career_wins=c[1], career_podiums=c[2], debut_season=first_year[d])
                for k in (0, 1, 2):
                    f = fp[k].get(d, {}); row[f"fp{k + 1}_pos"] = f.get("position"); row[f"fp{k + 1}_s"] = secs(f.get("time")); row[f"fp{k + 1}_laps"] = f.get("laps")
                rows.append(row)
        for r in res:                                             # update the career counts AFTER the race
            pos = str(r.get("positionText") or r.get("position") or ""); c = career[r["driverId"]]; c[0] += 1
            if pos == "1": c[1] += 1
            if pos in ("1", "2", "3"): c[2] += 1
ex = pd.DataFrame(rows)
pk = pd.read_csv(DATA / "pack.csv", usecols=["race_id", "driver_id"]); print("pack rows", len(pk), "| entry rows", len(ex), "| matched", len(pk.merge(ex, on=["race_id", "driver_id"])))
ex.to_csv(DATA / "x_entry.csv", index=False); pd.DataFrame(races).to_csv(DATA / "x_race.csv", index=False)
drv = []
for p in (SRC / "drivers").glob("*.yml"):
    d = Y(p); drv.append(dict(driver_id=d["id"], dob=d.get("dateOfBirth"), nat=d.get("nationalityCountryId"), nat2=d.get("secondNationalityCountryId")))
pd.DataFrame(drv).to_csv(DATA / "x_driver.csv", index=False)
cir = []
for p in (SRC / "circuits").glob("*.yml"):
    d = Y(p); cir.append(dict(circuit_id=d["id"], type=d.get("type"), direction=d.get("direction"), length=d.get("length"), turns=d.get("turns"),
                              lat=d.get("latitude"), lon=d.get("longitude"), country=d.get("countryId")))
pd.DataFrame(cir).to_csv(DATA / "x_circuit.csv", index=False)
print("x_race", len(races), "| x_driver", len(drv), "| x_circuit", len(cir))
