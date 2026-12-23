# ======================================================================================
#  USAGE   (press play in VS Code on this file, or from the project folder:  python Model\run_all.py)
#
#  Runs steps 01-11 in order. Steps 01-08 are skipped if they already finished (marked in Output\status).
#
#  Options:
#    --rerun            run steps 01-08 again even if they are done (keeps old outputs until overwritten)
#    --clean            delete Output\ and Input\data first, then run everything
#    --clean-raw        like --clean, and also delete Input\raw (forces a fresh download)
#    --from N           start at step N (01-12), keep earlier outputs
#    --only N           run only step N
#
#  Steps: 01 data, 02 eda, 03 features, 04 baselines, 05 tuning, 06 model sweep, 07 ablation, 08 extra experiments,
#         09 headline model, 10 evaluate, 11 course models, 12 website.
#  A first full run is slow (05 and 06 dominate, about 45-60 minutes).
#  Never touched: your scripts, Submission, the assignment PDF.
# ======================================================================================
"""Run the pipeline. See the usage block above."""
import argparse, importlib.util, os, shutil, subprocess, sys, time
from config import *

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--rerun", action="store_true")
ap.add_argument("--clean", action="store_true")
ap.add_argument("--clean-raw", action="store_true")
ap.add_argument("--from", dest="start", type=int, default=1)
ap.add_argument("--only", type=int, default=None)
args = ap.parse_args()
partial = args.start > 1 or args.only is not None
if (args.clean or args.clean_raw) and partial:
    sys.exit("--clean options cannot be combined with --from or --only: the earlier outputs they need would be deleted.")

# ---- 0. dependency check ----
NEED = {"pandas": "pandas", "numpy": "numpy", "yaml": "pyyaml", "matplotlib": "matplotlib", "sklearn": "scikit-learn", "joblib": "joblib",
        "xgboost": "xgboost", "lightgbm": "lightgbm", "catboost": "catboost"}
missing = [pip for mod, pip in NEED.items() if importlib.util.find_spec(mod) is None]
if missing:
    sys.exit("Missing packages: " + ", ".join(missing) + "\nInstall with:  pip install " + " ".join(missing))
if importlib.util.find_spec("torch") is None:
    print("Note: PyTorch is not installed, so the LSTM will be skipped (everything else runs). To include it:  pip install torch\n")

# ---- 1. optional clean (only inside Input and Output) ----
def safe_rm(p):
    p = Path(p).resolve()
    allowed = [INPUT_DIR.resolve(), OUTPUT_DIR.resolve()]
    assert any(p == a or a in p.parents for a in allowed), f"refusing to delete outside Input/Output: {p}"
    assert (MODEL_DIR / "config.py").exists(), "unexpected folder layout"
    if p.is_dir(): shutil.rmtree(p)
    elif p.exists(): p.unlink()

targets = []
if args.clean or args.clean_raw: targets += [DATA_DIR, OUTPUT_DIR]
if args.clean_raw: targets.append(RAW_DIR)
for t in targets:
    if Path(t).exists():
        safe_rm(t); print("deleted", t)
for d in (RAW_DIR, DATA_DIR, FEATURE_DIR, FIG_DIR, TABLE_DIR, PRED_DIR, MODEL_OUT, WEB_DIR, STATUS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---- 2. pick the steps ----
def num(p): return int(p.name[:2])
steps = sorted(MODEL_DIR.glob("[0-9][0-9]_*.py"), key=num)
plan = []
for s in steps:
    n = num(s)
    if n < args.start or (args.only is not None and n != args.only): continue
    if n <= 8 and (STATUS_DIR / f"{s.stem}.ok").exists() and not args.rerun and args.only is None and not partial:
        print(f"skip {s.name} (already done; use --rerun to redo)"); continue
    plan.append(s)
if not plan: sys.exit("Nothing to run.")

log_path = OUTPUT_DIR / "run_log.txt"
env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
results, t_all = [], time.time()
with open(log_path, "a" if partial else "w", encoding="utf-8") as log:
    for s in plan:
        head = f"\n{'=' * 70}\n  RUNNING {s.name}\n{'=' * 70}"
        print(head); log.write(head + "\n")
        t0 = time.time()
        proc = subprocess.Popen([sys.executable, str(s)], cwd=str(MODEL_DIR), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        for line in proc.stdout:
            print(line, end=""); log.write(line)
        code = proc.wait(); dt = time.time() - t0
        results.append((s.name, code, dt)); log.flush()
        if code == 0 and num(s) <= 8: (STATUS_DIR / f"{s.stem}.ok").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
        if code != 0:
            print(f"\n!! {s.name} FAILED (exit code {code}). Stopping. Fix the error above, then re-run with:  python Model\\run_all.py --from {num(s)}")
            break

# ---- 3. summary ----
print(f"\n{'=' * 70}\n  SUMMARY\n{'=' * 70}")
for name, code, dt in results:
    print(f"  {'OK    ' if code == 0 else 'FAILED'}  {name:<28} {dt:6.1f}s")
print(f"  total {time.time() - t_all:.0f}s | log: {log_path}")
ok = all(c == 0 for _, c, _ in results) and len(results) == len(plan)
if ok and (WEB_DIR / "index.html").exists():
    try:
        import json
        hm = json.load(open(OUTPUT_DIR / "headline.json"))
        print("\n  Headline: %s" % {k: hm[k] for k in list(hm)[:5]})
    except Exception:
        pass
    print("  All done. Website: " + str(WEB_DIR / "index.html"))
sys.exit(0 if ok else 1)
