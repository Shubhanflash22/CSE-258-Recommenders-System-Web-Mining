"""Quick progress check (reads the result files only, takes a few seconds):  python status.py"""
import json, time
from ab_config import *
import planner as pl

pool = pl.Pool(); res = pool.refresh(); ok = {k: v for k, v in res.items() if "error" not in v}
st = json.load(open(WORK / "START.json")) if (WORK / "START.json").exists() else None
cur = int((WORK / "stage0.cursor").read_text()) if (WORK / "stage0.cursor").exists() else 0
print(f"finished {len(ok)} | errors {len(res) - len(ok)} | queued {pl.backlog()} | running {len(list((WORK / 'claimed').glob('*.json')))} | "
      f"stage 0 queued {cur}/{len(pl.stage0_list())} | stage 1 {'done' if (WORK / 'stage1.done').exists() else 'not yet'}")
if st:
    el = (time.time() - st["t"]) / 3600; print(f"elapsed {el:.1f} h of {st['hours']} h | rate {len(ok) / max(el, 1e-6):.0f} configurations/hour")
print("\nBest so far per lineage and how long ago it was found (a long time = converged):")
for Y, obj in pl.LINEAGES:
    c = [(pl.lineage_score(r, Y, obj), k) for k, r in ok.items() if pl.lineage_score(r, Y, obj) is not None]
    if c:
        sc, k = min(c); r = ok[k]; age = (time.time() - r["t"]) / 3600 if r.get("t") else float("nan")
        print(f"  scope {Y} {obj:5s} inner {abs(sc):.4f}  {r['cfg']['fam']:8s} groups {r['cfg']['groups']:16s} found {age:.1f} h ago")
