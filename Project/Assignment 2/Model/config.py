"""Shared paths and constants. Every numbered script does `from config import *`.

Paths are derived from this file's location, so the project works from any folder, any drive, and no matter where
VS Code's terminal is opened.

Layout:
    <project root>/
        Model/        numbered steps 01-11, shared libraries, objective.py, run_all.py
        Input/        raw/ = downloaded source data,  data/ = cleaned CSVs
        Output/       features/, tables/, figures/, predictions/, models/, website/, headline.json, run_log.txt
        Submission/   workbook.ipynb, workbook.html, video_url.txt
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR    = ROOT / "Model"
INPUT_DIR    = ROOT / "Input"
RAW_DIR      = INPUT_DIR / "raw"
DATA_DIR     = INPUT_DIR / "data"
OUTPUT_DIR   = ROOT / "Output"
FEATURE_DIR  = OUTPUT_DIR / "features"
FIG_DIR      = OUTPUT_DIR / "figures"
TABLE_DIR    = OUTPUT_DIR / "tables"
PRED_DIR     = OUTPUT_DIR / "predictions"
MODEL_OUT    = OUTPUT_DIR / "models"
WEB_DIR      = OUTPUT_DIR / "website"
STATUS_DIR   = OUTPUT_DIR / "status"
NOTEBOOK_DIR = ROOT / "Submission"
VIDEO_DIR    = ROOT / "Submission"

for _d in (RAW_DIR, DATA_DIR, FEATURE_DIR, FIG_DIR, TABLE_DIR, PRED_DIR, MODEL_OUT, WEB_DIR, STATUS_DIR, NOTEBOOK_DIR, VIDEO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- project constants (single source of truth) ----
SEED = 42
HISTORY_START = 2000                                   # driver careers are read from here (history only)
MODEL_START   = 2014                                   # first season used as training rows and for car form (hybrid era)
TRAIN_SEASONS = list(range(MODEL_START, 2024))         # 2014-2023
VAL_SEASONS   = [2024]
TEST_SEASONS  = [2025]
MODEL_SEASONS = TRAIN_SEASONS + VAL_SEASONS + TEST_SEASONS
CV_SEASONS    = list(range(2019, 2025))                # rolling-origin validation: train on seasons before y, validate on y
ALL_SEASONS   = list(range(HISTORY_START, 2026))       # 2000-2025: what 01_build_data.py keeps

# Pinned F1DB commit so both teammates get byte-identical data
F1DB_COMMIT = "0e9ea3c3a48d698b1beabd4a23c9efac40a8d4ef"
F1DB_ZIP_URL = f"https://github.com/f1db/f1db/archive/{F1DB_COMMIT}.zip"
