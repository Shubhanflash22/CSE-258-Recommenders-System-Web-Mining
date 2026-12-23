F1 finishing-position model: how to run

Folder layout (next to each other): Model\  Input\  Output\  Submission\
Use the project .venv.

    python Model\run_all.py

The first run does everything (about 45-60 minutes) and writes to Output\:
    features\    tables\    figures\    predictions\    models\    website\    headline.json    run_log.txt
Open Output\website\index.html in a browser (double-click).

Options: --rerun, --clean, --clean-raw, --from N, --only N, --help

Steps in Model\:
    01 data   02 eda   03 features   04 baselines   05 tuning   06 model sweep
    07 ablation   08 extra experiments   09 headline model   10 evaluate
    11 course models as comparison points (latent factors, factorization machine, kNN, SVD)   12 website
Libraries: config.py, feature_lib.py, model_lib.py, deep_lib.py, eval_lib.py, objective.py
