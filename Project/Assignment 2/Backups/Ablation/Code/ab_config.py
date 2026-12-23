"""Shared paths and constants. Everything this folder writes stays inside it (or in AB_WORK / AB_RESULTS on the cluster).

    data/pack.csv, race_extra.csv, races.csv   inputs (built by 00_build_pack.py from the F1DB files)
    work/   queue/ claimed/ results/*.jsonl (one line per finished configuration, one file per worker) locks/ logs/ built.pkl
    results/  leaderboards, ablation_mae.csv, ablation_exact.csv, group_effects, family_best, final_test_2025.json
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
WORK = Path(os.environ.get("AB_WORK", HERE / "work"))
RESULTS = Path(os.environ.get("AB_RESULTS", HERE / "results"))
for d in (DATA, WORK, RESULTS):
    d.mkdir(parents=True, exist_ok=True)
for sub in ("queue", "claimed", "results", "locks", "logs"):
    (WORK / sub).mkdir(parents=True, exist_ok=True)

SEED = 7
FIRST_VAL_SEASON = 2015            # rolling folds: validate on season s, train on 2014..s-1 (warm-up rows of 2014 excluded)
LAST_DEV_SEASON = 2024             # 2025 is the locked test season
OUTER_SEASONS = (2021, 2022, 2023, 2024)   # nested scoring: the search is repeated using only seasons before each of these
TEST_SEASON = 2025
DEVICE = os.environ.get("AB_DEVICE", "cpu")   # neural families run on CPU by default (small networks); "cuda" if a GPU is available
