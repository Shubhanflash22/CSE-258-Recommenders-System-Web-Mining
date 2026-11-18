"""01 - Build data. Downloads F1DB once (cached), converts YAML to flat CSVs in Input/data.

Run:  python 01_build_data.py
Needs: pip install pandas pyyaml
Safe to re-run: skips the download if Input/raw/f1db already exists.
"""
import io, sys, zipfile, urllib.request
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

if not SRC.exists():
    download()
else:
    print("Raw data already present, skipping download.")

# ---------- 2. YAML -> tables ----------
def load(p):
    return yaml.safe_load(open(p, encoding="utf-8")) if p.exists() else None

races, results, quali = [], [], []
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
                              quali_pos=r["position"], q1=r["q1"], q2=r["q2"], q3=r["q3"]))

races, results, quali = map(pd.DataFrame, (races, results, quali))
results["finished"] = results.position_text.str.fullmatch(r"\d+")
results["pit_lane_start"] = results.grid_raw.eq("PL")
n = results.groupby("race_id").driver_id.transform("count")
results["grid"] = pd.to_numeric(results.grid_raw, errors="coerce").fillna(n).astype(int)
results = results.drop(columns="grid_raw")

# Same team under different names: keep constructor form continuous across rebrands
TEAM_KEY = {"alfa-romeo": "sauber", "kick-sauber": "sauber",
            "alphatauri": "racing-bulls", "rb": "racing-bulls", "racing-bulls": "racing-bulls"}
for df in (results, quali):
    df["team_key"] = df.constructor_id.map(TEAM_KEY).fillna(df.constructor_id)

drivers = pd.DataFrame([{k: d.get(k) for k in ("id", "name", "abbreviation", "dateOfBirth")}
                        for d in map(load, (SRC / "drivers").glob("*.yml"))]).rename(columns={"id": "driver_id"})
cons = pd.DataFrame([{k: d.get(k) for k in ("id", "name")}
                     for d in map(load, (SRC / "constructors").glob("*.yml"))]).rename(
                         columns={"id": "constructor_id", "name": "constructor_name"})
drivers = drivers[drivers.driver_id.isin(set(results.driver_id))]
cons = cons[cons.constructor_id.isin(set(results.constructor_id))]

# ---------- 3. save + sanity checks ----------
for name, df in dict(races=races, results=results, qualifying=quali, drivers=drivers, constructors=cons).items():
    df.to_csv(DATA_DIR / f"{name}.csv", index=False)
    print(f"saved {name}.csv  {df.shape}")

assert races.groupby("season").size().to_dict() == {2022: 22, 2023: 22, 2024: 24, 2025: 24}, "unexpected race counts"
assert len(results) == 1839, "unexpected result row count"
print("Sanity checks passed. Data in:", DATA_DIR)
