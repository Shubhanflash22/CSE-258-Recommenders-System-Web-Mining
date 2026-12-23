# F1 finishing-position ablation study (one study, all switches, all model families)

Everything here uses the time-based protocol: features for a race only use earlier races; validation seasons 2015-2024 (train on all
earlier seasons), 2025 is locked until `unlock_test.py --yes`. Scoring is on finishers, under both objectives (mae, exact), nested
per scope (2021-2024 hold-out years, 2025 final), so the search never selects on the year it reports.

## What is searched
- 25 on/off switches (193 extra columns on top of the base set). Original 15, full factorial (2^15 = 32,768, baseline LightGBM):
  A clean overtaking | B era passing level | C field closeness | D race-pace history | E car/driver split | F pit stops |
  G fastest lap / driver of the day | H championship standing | I ALS latent factors | J SVD (soft-impute) | K neighbour CF,
  base switches P practice | S sprint | M mid-window | X extras.
  New groups from the other F1DB tables (ab_features_extra.py): L driver profile (age, career starts/wins/podiums, rookie, vs teammate) |
  N circuit descriptors (length, turns, direction, lat/lon) | O calendar (round, days since previous race, field size) |
  Q engine / power unit (works, customers, pace, reliability) | R chassis and team continuity | T qualifying detail (Q1/Q2/Q3 gaps, grid penalties) |
  U practice detail (FP1-3 times, laps, trend) | W circuit-specific history and retirement causes | Y within-race ranks, z-scores, percentiles | Z interactions.
- Number of columns: `topk` (top-k columns by importance, recomputed inside every training fold), `colfrac` (random column fraction), or all columns of the switched-on groups.
- Model families (every one kept): lgbm, catboost, xgb, hgb, gbr, ada, bag, rf, et, dt | lgbm_rank, xgb_rank | ridge, enet, lasso,
  bayridge, huber, pcr (SVD regression), pls | svr, kridge, gp | knn (also on SVD components), fm (factorization machine), latpure
  (mean of the latent/SVD/neighbour predictions, nothing fitted) | mlp, resnet, ft (FT-Transformer), racetf (race-level Transformer) | stack.
- Stage 0 (queued in chunks): baseline, every family, each group alone, each new feature alone, each base feature dropped, race-gap target, the factorial of the first 15 switches (priority 4),
  then 120,000 wide random points of the 25-switch space with random column counts and random fast families (priority 6).
  After the factorial finishes: stage 1 (best 6 sets per lineage x every family), stage 2 (the 10 new groups, all 1,024 combinations, on the best 3 sets per lineage),
  stage 3 (top-k and column-fraction sweeps of the best sets).
  Evolution (after everything above is queued) runs until AB_HOURS (144 h): mutate / cross the best configurations of each lineage (groups, single features,
  number of columns, hyper-parameters, family, target). Expect the fixed stages to take roughly 2-3 days on 12 cores and evolution to fill the rest.

## Files
00_build_pack.py / 00_build_extra.py   build data/*.csv from the F1DB files (already built)       ab_features.py   groups A-H, builds all columns
ab_features_extra.py groups L N O Q R T U W Y Z
ab_latent.py       groups I, J, K (walk-forward ALS / SVD / neighbours)         ab_models.py     feature selection + every model family
ab_scoring.py      anchoring, exact tie-break, nested scoring                    ab_eval.py       one configuration on all folds
planner.py         search space, stage 0/1, evolution                            worker.py        queue worker + planner (one file per worker)
report.py          leaderboards, group effects, best per family                  status.py        quick progress
leakage_test.py    corrupts outcomes from race r on, requires every feature of race r unchanged
unlock_test.py     scores 2025 once for the winners, baseline and grid (--yes)   nrp/             one-job NRP setup (README_NRP.md)

## Local run
    pip install numpy pandas scikit-learn scipy lightgbm catboost xgboost torch pyyaml
    python leakage_test.py                 # must print LEAKAGE TEST PASSED
    python worker.py --procs 4 --hours 12  # runs in the background of your laptop; python status.py shows progress
Outputs: results/ablation_{mae,exact}.csv (every configuration), leaderboard_*.txt, group_effects_*.csv, family_best_*.csv.
Stored per configuration: id, config and scores only (no predictions): re-run the winner locally.
