"""Worker: claims configurations from the shared queue, evaluates them, appends the result to its own results/<worker>.jsonl.
Also acts as the planner when the queue is short (one worker at a time, under a lock).

Usage:  python worker.py --procs 12 --hours 144
All coordination is through files in AB_WORK (the shared volume on the cluster), so any number of workers can run at the same time,
and a killed worker only loses the configuration it was running (it is re-queued after 4 hours).
"""
import argparse, faulthandler, json, os, socket, sys, time, traceback, multiprocessing as mp
import numpy as np
from ab_config import *
import planner as pl
from ab_eval import evaluate, load_built

LOW_WATER = int(os.environ.get("AB_LOW_WATER", 80))


SLOW_FAMS = {"ft", "racetf", "gp", "kridge", "svr", "mlp", "resnet", "fm", "rf", "ada", "gbr", "bag", "stack"}
def task_limit(cfg):
    """Seconds one task may run before the watchdog dumps its stack to the log and kills the worker (a supervisor restarts it)."""
    if os.environ.get("AB_SLOW_MIN"): return int(float(os.environ["AB_SLOW_MIN"]) * 60)
    return (120 if cfg["fam"] in SLOW_FAMS else 25) * 60


def deadline(hours):
    p = WORK / "START.json"
    if not p.exists():
        try: json.dump({"t": time.time(), "hours": hours}, open(p, "x"))
        except FileExistsError: pass
    for _ in range(100):                                                       # another worker may still be writing the file
        try: d = json.load(open(p)); break
        except Exception: time.sleep(0.2)
    return d["t"] + d["hours"] * 3600


def claim(wid):
    d = WORK / "queue"
    for f in sorted(e.name for e in os.scandir(d) if e.name.startswith("p")):
        dst = WORK / "claimed" / f"{wid}__{f[:-5].split('_', 1)[1]}.json"
        try: os.replace(d / f, dst)
        except (FileNotFoundError, PermissionError): continue
        try: return dst, json.load(open(dst))
        except Exception: dst.unlink(missing_ok=True)
    return None


def with_lock(name, fn, stale=900):
    lk = WORK / "locks" / name
    try: lk.mkdir()
    except FileExistsError:
        if time.time() - lk.stat().st_mtime > stale:
            try: lk.rmdir()
            except OSError: pass
        return None
    try: return fn()
    finally:
        try: lk.rmdir()
        except OSError: pass


def maybe_plan(rng, deadline_t):
    if pl.backlog() >= LOW_WATER or time.time() > deadline_t - 1800: return
    def go():
        faulthandler.dump_traceback_later(1200, exit=True, file=open(WORK / "logs" / "planner_hang.log", "a"))
        pool = pl.Pool(); n = pl.generate(pool, rng); pl.requeue_stale(set(pool.res))
        t = WORK / "last_report"
        if not t.exists() or time.time() - t.stat().st_mtime > 1800:
            import report; report.build_reports(pool); t.write_text(str(time.time()))
        faulthandler.cancel_dump_traceback_later()
        return n
    with_lock("planner", go)


def loop(hours, idx):
    wid = f"w{idx}-{socket.gethostname()}-{os.getpid()}"; dl = deadline(hours)
    rng = np.random.default_rng(abs(hash(wid)) % 2 ** 32); built = load_built(); idle = 0
    log = open(WORK / "logs" / f"{wid}.log", "a", buffering=1); out = open(WORK / "results" / f"{wid}.jsonl", "a", buffering=1)
    while time.time() < dl:
        got = claim(wid)
        if got is None:
            maybe_plan(rng, dl); got = claim(wid)
            if got is None:
                idle += 1
                if idle > 120 and pl.backlog() == 0 and not any((WORK / "claimed").glob("*.json")): break      # nothing left anywhere
                time.sleep(15); continue
        idle = 0; f, task = got
        faulthandler.dump_traceback_later(task_limit(task["cfg"]), exit=True, file=log)      # a hung task: stack trace into the log, then the process exits
        print(time.strftime("%H:%M:%S"), "START", task["id"], task["cfg"]["fam"], task["cfg"]["groups"], file=log)
        try:
            res = evaluate(task["cfg"], built, device=DEVICE); res["worker"] = wid
        except Exception as e:
            res = {"id": task["id"], "cfg": task["cfg"], "error": repr(e)[:300], "trace": traceback.format_exc()[-800:]}
        faulthandler.cancel_dump_traceback_later()
        res["t"] = time.time(); out.write(json.dumps(res, default=str) + "\n"); f.unlink(missing_ok=True)
        print(time.strftime("%H:%M:%S"), task["id"], task["cfg"]["fam"], task["cfg"]["groups"], res.get("seconds", res.get("error")), file=log)


def release(prefix):
    """A worker died while holding tasks: put them back (or record an error after two deaths)."""
    for f in (WORK / "claimed").glob(prefix + "__*.json"):
        pl.give_back(f)


def supervise(procs, hours):
    ctx = mp.get_context("spawn"); dl = deadline(hours); P = {}
    spawn = lambda i: ctx.Process(target=loop, args=(hours, i))
    for i in range(procs): P[i] = spawn(i); P[i].start()
    host = socket.gethostname()
    while time.time() < dl and P:
        time.sleep(30)
        for i, p in list(P.items()):
            if p.is_alive(): continue
            if p.exitcode == 0: del P[i]; continue                                  # finished normally (nothing left to do)
            release(f"w{i}-{host}-{p.pid}")
            print(time.strftime("%H:%M:%S"), f"worker {i} died (exit {p.exitcode}), restarting", flush=True)
            P[i] = spawn(i); P[i].start()
    for p in P.values(): p.join(timeout=60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--hours", type=float, default=float(os.environ.get("AB_HOURS", 144))); a = ap.parse_args()
    load_built()                                                              # builds the feature table once, before the workers start
    if a.procs == 1: loop(a.hours, 0)
    else: supervise(a.procs, a.hours)
