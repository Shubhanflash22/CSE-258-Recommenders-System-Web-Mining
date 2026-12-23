"""12 - Build the race explorer website: one self-contained file, Output/website/index.html
(no server, no internet needed for the data). 
Reads Output/predictions/model_predictions.csv (from 09), class_model_predictions.csv and Output/tables/class_models.csv (from 11) and the Input/data CSVs, so re-run it after every model
change. Open index.html in any browser (double-click it).

Run:  python 12_build_website.py      
Needs: pip install pandas
"""
import json
import numpy as np, pandas as pd
from config import *

WEB_DIR.mkdir(parents=True, exist_ok=True)
import objective as obj

preds = pd.read_csv(PRED_DIR / "model_predictions.csv")
races = pd.read_csv(DATA_DIR / "races.csv")
drivers = pd.read_csv(DATA_DIR / "drivers.csv")
results = pd.read_csv(DATA_DIR / "results.csv", usecols=["race_id", "driver_id", "pit_lane_start"])
preds = preds[preds.split.isin(["val", "test"])].merge(races[["race_id", "grand_prix", "date"]], on="race_id") \
                                              .merge(results, on=["race_id", "driver_id"], how="left") \
                                              .merge(drivers[["driver_id", "name", "abbreviation"]], on="driver_id", how="left")
preds["pit_lane_start"] = preds.pit_lane_start.fillna(False).astype(bool)
assert preds.pred_best.notna().all() and preds.name.notna().all(), "missing predictions or driver names"

TEAMS = {"ferrari": ("Ferrari", "#E8002D"), "mclaren": ("McLaren", "#FF8000"), "mercedes": ("Mercedes", "#27F4D2"),
         "red-bull": ("Red Bull", "#3671C6"), "aston-martin": ("Aston Martin", "#229971"), "alpine": ("Alpine", "#FF87BC"),
         "williams": ("Williams", "#64C4FF"), "haas": ("Haas", "#B6BABD"), "racing-bulls": ("Racing Bulls", "#6692FF"),
         "sauber": ("Sauber", "#52E252")}
GP_NAMES = {"great-britain": "British", "united-states": "United States", "abu-dhabi": "Abu Dhabi", "emilia-romagna": "Emilia Romagna",
            "mexico-city": "Mexico City", "sao-paulo": "São Paulo", "las-vegas": "Las Vegas", "saudi-arabia": "Saudi Arabian",
            "miami": "Miami", "monaco": "Monaco", "qatar": "Qatar", "japan": "Japanese", "china": "Chinese", "australia": "Australian",
            "bahrain": "Bahrain", "spain": "Spanish", "canada": "Canadian", "austria": "Austrian", "hungary": "Hungarian",
            "belgium": "Belgian", "netherlands": "Dutch", "italy": "Italian", "azerbaijan": "Azerbaijan", "singapore": "Singapore"}
def gp_name(g): return f"{GP_NAMES.get(g, g.replace('-', ' ').title())} Grand Prix"

SEASONS = {2025: ("2025 season", "Predictions come from a model trained on 2014-2024 only."),
           2024: ("2024 season", "Predictions come from a model trained on 2014-2023 only.")}
out = {"objective": obj.TITLE, "teams": {k: {"name": v[0], "color": v[1]} for k, v in TEAMS.items()}, "seasons": {}}
for yr, (label, note) in SEASONS.items():
    d = preds[preds.season == yr].sort_values(["round", "ord", "driver_id"])
    rs = []
    for rid, g in d.groupby("race_id", sort=False):
        rs.append({"round": int(g["round"].iloc[0]), "name": gp_name(g.grand_prix.iloc[0]), "date": g.date.iloc[0],
                   "rows": [[r.abbreviation, r["name"], r.team_key, int(r.grid), round(float(r.pred_best), 3), int(r.y_pos),
                             int(bool(r.finished)), round(float(r.p_podium_best), 4), round(float(r.p_top10_best), 4),
                             round(float(r.pred_best_raw), 3), int(r.pred_hind) if r.finished else 0, int(r.pit_lane_start)]
                            for _, r in g.iterrows()]})
    out["seasons"][str(yr)] = {"label": label, "note": note, "races": sorted(rs, key=lambda x: x["round"])}

pm = pd.read_csv(TABLE_DIR / "position_metrics.csv")
# ---- Models page: every model's 2025 predictions, driver by driver (step 11 writes the course-model predictions)
COURSE = [("Bias model (driver + team + circuit)", "Bias model"), ("Latent factors (driver x circuit)", "Latent factors"),
          ("Factorization machine", "Factorization machine"), ("kNN collaborative (driver-driver)", "kNN collaborative"),
          ("SVD (matrix completion)", "SVD completion")]
cp_path = PRED_DIR / "class_model_predictions.csv"
if cp_path.exists():
    cp = pd.read_csv(cp_path)
    d25 = preds[preds.season == 2025].merge(cp, on=["race_id", "driver_id"], how="left")
    assert d25[[c for c, _ in COURSE]].notna().all().all(), "course-model predictions missing for some 2025 rows (re-run step 11)"
    cm = pd.read_csv(TABLE_DIR / "class_models.csv").set_index("model")
    best_course = min((c for c, _ in COURSE), key=lambda c: cm.loc[c, "cv_mae_fin"])          # chosen on rolling validation, not on 2025
    cols = ["grid"] + [c for c, _ in COURSE] + ["pred_best"]
    labels = ["Start order"] + [l for _, l in COURSE] + ["Our model"]
    cr = []
    for rid, g in d25.sort_values(["round", "ord", "driver_id"]).groupby("race_id", sort=False):
        cr.append({"round": int(g["round"].iloc[0]), "name": gp_name(g.grand_prix.iloc[0]), "date": g.date.iloc[0],
                   "rows": [[r.abbreviation, r["name"], r.team_key, int(r.grid), int(r.y_pos), int(bool(r.finished)), int(r.pit_lane_start),
                             [round(float(r[c]), 3) for c in cols]] for _, r in g.iterrows()]})
    out["compare"] = {"labels": labels, "course_best": 1 + [c for c, _ in COURSE].index(best_course), "races": sorted(cr, key=lambda x: x["round"])}
    fin25 = d25[d25.finished]
    for c, l in zip(cols, labels):                                  # the page numbers must equal the report tables
        ref = {"grid": ("bl_grid", None), "pred_best": ("pred_best", None)}.get(c)
        site = (fin25[c] - fin25.y_pos).abs().mean()
        if ref: tab = pm[(pm.model == ref[0]) & (pm.split == "test")].mae_finishers.iloc[0]
        else: tab = cm.loc[c, "test_mae_fin"]
        assert abs(site - tab) < 1e-3, f"Models page MAE for {l} ({site:.4f}) differs from the tables ({tab:.4f})"
else:
    print("NOTE: Output/predictions/class_model_predictions.csv not found (run step 11); the Models page will be empty.")

# consistency check: the numbers the page shows must equal the numbers in the notebook tables
for sp, yr in (("val", 2024), ("test", 2025)):
    d = preds[(preds.season == yr) & preds.finished]            # retirements are not scored
    for col, mdl in (("pred_best", "pred_best"), ("bl_grid", "bl_grid")):
        site = (d[col] - d.y_pos).abs().mean()
        tab = pm[(pm.model == mdl) & (pm.split == sp)].mae_finishers.iloc[0]
        assert abs(site - tab) < 1e-3, f"website MAE for {mdl} {sp} ({site:.4f}) differs from position_metrics.csv ({tab:.4f})"
print("Consistency check passed: website season finisher MAEs match position_metrics.csv")

html = (Path(__file__).parent / "website_template.html").read_text(encoding="utf-8").replace("__DATA__", json.dumps(out, separators=(",", ":")))
(WEB_DIR / "index.html").write_text(html, encoding="utf-8")
print("Wrote", WEB_DIR / "index.html", f"({len(html) / 1024:.0f} KB). Double-click it to open.")
