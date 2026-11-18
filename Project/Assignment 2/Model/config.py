"""Shared paths and constants. Every numbered script does `from config import *`.

Paths are derived from this file's location, so the project works from any folder,
any drive, and no matter where VS Code's terminal is opened.

Layout (this file lives in Model/):
    <project root>/
        Model/    scripts (this file + 01_..., 02_...)
        Input/    raw/  = downloaded source data,  data/ = cleaned CSVs
        Output/   figures/, tables/, features/, predictions/, models/
        Notebook/ workbook.ipynb, workbook.html
        Video/    slides, script, video_url.txt
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR    = ROOT / "Model"
INPUT_DIR    = ROOT / "Input"
RAW_DIR      = INPUT_DIR / "raw"
DATA_DIR     = INPUT_DIR / "data"
OUTPUT_DIR   = ROOT / "Output"
FIG_DIR      = OUTPUT_DIR / "figures"
TABLE_DIR    = OUTPUT_DIR / "tables"
FEATURE_DIR  = OUTPUT_DIR / "features"
PRED_DIR     = OUTPUT_DIR / "predictions"
MODEL_OUT    = OUTPUT_DIR / "models"
NOTEBOOK_DIR = ROOT / "Notebook"
VIDEO_DIR    = ROOT / "Video"

for _d in (RAW_DIR, DATA_DIR, FIG_DIR, TABLE_DIR, FEATURE_DIR, PRED_DIR, MODEL_OUT, NOTEBOOK_DIR, VIDEO_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- project constants (single source of truth) ----
SEED = 42
TRAIN_SEASONS = [2022, 2023]
VAL_SEASONS   = [2024]
TEST_SEASONS  = [2025]
ALL_SEASONS   = TRAIN_SEASONS + VAL_SEASONS + TEST_SEASONS

# Pinned F1DB commit so both teammates get byte-identical data
F1DB_COMMIT = "0e9ea3c3a48d698b1beabd4a23c9efac40a8d4ef"
F1DB_ZIP_URL = f"https://github.com/f1db/f1db/archive/{F1DB_COMMIT}.zip"
