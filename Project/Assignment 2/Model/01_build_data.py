"""01 - Build data. Downloads F1DB once (cached), converts YAML to flat CSVs in Input/data.

Run:  python 01_build_data.py
Needs: pip install pandas pyyaml
Safe to re-run: skips the download if Input/raw/f1db already exists.
"""
import io, shutil, sys, zipfile, urllib.request
from datetime import date
import pandas as pd, yaml
from config import *

SRC = RAW_DIR / "f1db" / "data"          # holds seasons/, drivers/, constructors/

# ---------- 1. one-time download (pinned commit) ----------
def download():
    print(f"Downloading F1DB @ {F1DB_COMMIT[:8]} (one time) ...")
    with urllib.request.urlopen(F1DB_ZIP_URL, timeout=120) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    prefix = f"f1db-{F1DB_COMMIT}/src/data/"
    keep = tuple(prefix + s for s in ("seasons/", "drivers/", "constructors/"))
    for name in z.namelist():
        if not name.startswith(keep) or name.endswith("/"):
            continue
        # seasons: keep only the eras we use
        parts = name[len(prefix):].split("/")
        if parts[0] == "seasons" and int(parts[1]) not in ALL_SEASONS:
            continue
        dest = SRC / name[len(prefix):]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(z.read(name))
    (RAW_DIR / "f1db" / "PULLED_ON.txt").write_text(f"commit {F1DB_COMMIT}\npulled {date.today()}\n")

have = {int(p.name) for p in (SRC / "seasons").iterdir()} if (SRC / "seasons").exists() else set()
if not set(ALL_SEASONS) <= have:                 # first run, or the earlier copy only had 2022-2025
    if SRC.exists(): shutil.rmtree(RAW_DIR / "f1db")
    download()
else:
    print("Raw data already present, skipping download.")

# ---------- 2. YAML -> tables ----------
def load(p):
    return yaml.safe_load(open(p, encoding="utf-8")) if p.exists() else None

races, results, quali, practice, sprint, squali = [], [], [], [], [], []
for yr in ALL_SEASONS:
    for rd in sorted((SRC / "seasons" / str(yr) / "races").iterdir()):
        meta = load(rd / "race.yml"); rid = meta["id"]
        races.append(dict(race_id=rid, season=yr, round=meta["round"], date=meta["date"],
                          grand_prix=meta["grandPrixId"], circuit_id=meta["circuitId"],
                          circuit_type=meta.get("circuitType"), laps=meta.get("laps")))
        for i, r in enumerate(load(rd / "race-results.yml") or [], start=1):  # file order = classification, DNFs last
            results.append(dict(race_id=rid, season=yr, round=meta["round"],
                                driver_id=r["driverId"], constructor_id=r["constructorId"],
                                position_text=str(r["position"]), position_order=i,
                                grid_raw=str(r["gridPosition"]), laps=r["laps"],
                                points=r["points"] or 0, reason_retired=r["reasonRetired"]))
        for r in (load(rd / "qualifying-results.yml") or []):
            quali.append(dict(race_id=rid, driver_id=r["driverId"], constructor_id=r["constructorId"],
                              quali_pos=r["position"], q1=r.get("q1"), q2=r.get("q2"), q3=r.get("q3")))

        # free practice (FP1-FP3; sprint weekends have fewer sessions) - all of it finishes before the race starts
        for n in (1, 2, 3):
            for r in (load(rd / f"free-practice-{n}-results.yml") or []):
                practice.append(dict(race_id=rid, session=f"fp{n}", driver_id=r["driverId"], constructor_id=r["constructorId"],
                                     position=r["position"], time=r.get("time"), laps=r.get("laps")))
        # sprint weekends (2021+): sprint race and, from 2023, sprint qualifying. Both finish before the main race.
        for r in (load(rd / "sprint-race-results.yml") or []):
            sprint.append(dict(race_id=rid, driver_id=r["driverId"], constructor_id=r["constructorId"],
                               position_text=str(r["position"]), grid_raw=str(r.get("gridPosition")), laps=r.get("laps"),
                               reason_retired=r.get("reasonRetired")))
        for r in (load(rd / "sprint-qualifying-results.yml") or []):
            squali.append(dict(race_id=rid, driver_id=r["driverId"], constructor_id=r["constructorId"],
                               sq_pos=r["position"], sq1=r.get("q1"), sq2=r.get("q2"), sq3=r.get("q3")))

races, results, quali, practice, sprint, squali = map(pd.DataFrame, (races, results, quali, practice, sprint, squali))
results["finished"] = results.position_text.str.fullmatch(r"\d+")
results["pit_lane_start"] = results.grid_raw.eq("PL")
n = results.groupby("race_id").driver_id.transform("count")
results["grid"] = pd.to_numeric(results.grid_raw, errors="coerce").fillna(n).astype(int)
results = results.drop(columns="grid_raw")

# Same team under different names: keep constructor form continuous across rebrands
TEAM_KEY = {"alfa-romeo": "sauber", "kick-sauber": "sauber",
            "alphatauri": "racing-bulls", "rb": "racing-bulls", "toro-rosso": "racing-bulls",
            "force-india": "aston-martin", "racing-point": "aston-martin",
            "lotus-f1": "alpine", "renault": "alpine", "marussia": "manor"}
sprint["finished"] = sprint.position_text.str.fullmatch(r"\d+")
sprint["position"] = pd.to_numeric(sprint.position_text, errors="coerce")
sprint["pit_lane_start"] = sprint.grid_raw.eq("PL")
sprint["grid"] = pd.to_numeric(sprint.grid_raw, errors="coerce")
sprint = sprint.drop(columns="grid_raw")
for df in (results, quali, practice, sprint, squali):
    df["team_key"] = df.constructor_id.map(TEAM_KEY).fillna(df.constructor_id)

drivers = pd.DataFrame([{k: d.get(k) for k in ("id", "name", "abbreviation", "dateOfBirth")}
                        for d in map(load, (SRC / "drivers").glob("*.yml"))]).rename(columns={"id": "driver_id"})
cons = pd.DataFrame([{k: d.get(k) for k in ("id", "name")}
                     for d in map(load, (SRC / "constructors").glob("*.yml"))]).rename(
                         columns={"id": "constructor_id", "name": "constructor_name"})
drivers = drivers[drivers.driver_id.isin(set(results.driver_id))]
cons = cons[cons.constructor_id.isin(set(results.constructor_id))]

# ---------- 3. save + sanity checks ----------
for name, df in dict(races=races, results=results, qualifying=quali, practice=practice, sprint=sprint, sprint_qualifying=squali,
                       drivers=drivers, constructors=cons).items():
    df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    print(f"saved {name}.csv  {df.shape}")

assert sorted(races.season.unique()) == ALL_SEASONS, "missing seasons"
assert races.groupby("season").size().loc[[2022, 2023, 2024, 2025]].tolist() == [22, 22, 24, 24], "unexpected race counts"
assert not results.duplicated(["race_id", "driver_id"]).any(), "duplicate result rows"
assert results.groupby("race_id").size().min() >= 14, "a race has too few results"
assert not practice.duplicated(["race_id", "session", "driver_id"]).any(), "duplicate practice rows"
assert not sprint.duplicated(["race_id", "driver_id"]).any(), "duplicate sprint rows"
print(f"practice rows {len(practice)} | sprint weekends {sprint.race_id.nunique()} | sprint-qualifying weekends {squali.race_id.nunique()}")
m = races.season >= MODEL_START
print(f"{len(races)} races {ALL_SEASONS[0]}-{ALL_SEASONS[-1]}, {len(results)} result rows "
      f"({int(results.race_id.isin(races[m].race_id).sum())} in the {MODEL_START}+ model era)")
print("Sanity checks passed. Data in:", DATA_DIR)
