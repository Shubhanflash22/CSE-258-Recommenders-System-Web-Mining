"""Search planner. Any worker that finds the queue short takes the planner lock and adds the next batch of configurations.

Stage 0 (fixed list, queued in chunks): baseline and every model family; each new feature added alone; every base feature dropped alone;
latent-only models; fm / knn grids; the race-gap target; and the FULL FACTORIAL of all 15 on/off switches (groups A-K and the base
switches P, S, M, X = 32,768 combinations, baseline LightGBM, 3 seeds).
Stage 1 (when the factorial is finished): the best combinations of every lineage are run through every model family.
Evolution (runs the whole time): for each of 10 lineages (scope 2021-2025 x objective mae/exact) the best configurations so far
(judged on that scope's inner folds only) are mutated and recombined: toggle a group, add or drop one feature, change a
hyper-parameter, change the model family, change the target, cross two parents.
"""
import copy, itertools, json, os, time
import numpy as np
from ab_config import *
from ab_eval import BASELINE, cfg_id, load_built
from ab_models import column_groups, DETERMINISTIC
from ab_features import GROUPS, ORIG, NEW_GROUPS

LINEAGES = [(Y, o) for Y in (2021, 2022, 2023, 2024, 2025) for o in ("mae", "exact")]
SWITCHES = "".join(GROUPS) + "PSMX"                                      # the 25 on/off switches: 21 feature groups + base blocks P S M X
FAST = ["hgb", "xgb", "catboost", "ridge", "enet", "lasso", "bayridge", "huber", "pcr", "pls", "et", "lgbm_rank", "xgb_rank", "knn", "latpure", "dt"]
TOPK = [6, 8, 12, 16, 24, 32, 48, 64, 96, 128]; COLFRAC = [0.1, 0.2, 0.35, 0.5, 0.7, 0.85]
N_WIDE = int(os.environ.get("AB_N_WIDE", 120000))                              # wide random sample of the 25-switch space
FAMILIES = ["lgbm", "catboost", "xgb", "hgb", "gbr", "ada", "bag", "rf", "et", "dt",                   # trees and boosting
            "lgbm_rank", "xgb_rank",                                                                 # learning to rank inside each race
            "ridge", "enet", "lasso", "bayridge", "huber", "pcr", "pls",                             # linear, robust, SVD regression
            "svr", "kridge", "gp",                                                                   # kernel machines
            "knn", "fm", "latpure",                                                                  # neighbours, factorization machine, latent-only
            "mlp", "resnet", "ft", "racetf",                                                         # neural networks
            "stack"]                                                                                 # stack of lgbm, hgb, ridge, knn
SLOW = {"gbr": .5, "ada": .5, "bag": .5, "rf": .5, "gp": .5, "kridge": .5, "svr": .5, "stack": .5, "mlp": .3, "resnet": .3, "ft": .3, "racetf": .3}   # picked less often when the family is mutated
STAGE0_CHUNK = 250
PS = {  # name: (kind, lo, hi / choices)
    "lgbm": {"n": ("int", 100, 1200), "lr": ("log", 0.02, 0.12), "leaves": ("int", 3, 31), "min_child": ("int", 5, 60), "subsample": ("float", .5, 1),
             "colsample": ("float", .3, 1), "l2": ("log", .1, 20), "obj": ("choice", ["l1", "huber"]), "alpha": ("float", 1.0, 4.0)},
    "catboost": {"n": ("int", 150, 1500), "depth": ("int", 3, 8), "lr": ("log", 0.02, 0.12), "l2": ("log", 1, 30), "loss": ("choice", ["MAE", "Huber:delta=2.0"])},
    "xgb": {"n": ("int", 100, 1000), "depth": ("int", 2, 6), "lr": ("log", 0.02, 0.12), "subsample": ("float", .5, 1), "colsample": ("float", .3, 1),
            "l2": ("log", .1, 20), "min_child": ("int", 1, 20), "obj": ("choice", ["reg:absoluteerror", "reg:pseudohubererror"])},
    "hgb": {"n": ("int", 100, 800), "lr": ("log", 0.02, 0.12), "leaves": ("int", 3, 31), "l2": ("log", .1, 20)},
    "ridge": {"alpha": ("log", 10, 5000)}, "enet": {"alpha": ("log", 0.005, 0.5), "l1r": ("float", 0.05, 0.9)},
    "rf": {"n": ("int", 200, 600), "depth": ("int", 4, 14), "min_leaf": ("int", 3, 25), "mf": ("float", 0.2, 0.9)},
    "et": {"n": ("int", 200, 600), "depth": ("int", 4, 16), "min_leaf": ("int", 2, 25), "mf": ("float", 0.2, 0.9)},
    "fm": {"k": ("choice", [2, 4, 8, 16, 32]), "deep": ("choice", [0, 16, 32, 64]), "epochs": ("int", 15, 80), "lr": ("log", 1e-3, 1e-2),
           "wd": ("log", 1e-6, 1e-2), "ewd": ("log", 1e-5, 1e-1), "batch": ("choice", [128, 256, 512]), "loss": ("choice", ["l1", "huber"])},
    "knn": {"k": ("int", 3, 80), "nf": ("int", 4, 60), "w": ("choice", ["uniform", "distance"]), "p": ("choice", [1, 2]), "pca": ("choice", [0, 0, 5, 10, 20])},
    "latpure": {},
    "gbr": {"n": ("int", 100, 800), "lr": ("log", 0.02, 0.12), "depth": ("int", 2, 6), "subsample": ("float", .5, 1), "loss": ("choice", ["absolute_error", "huber", "squared_error"])},
    "ada": {"n": ("int", 50, 400), "lr": ("log", 0.03, 1.0), "depth": ("int", 2, 6), "loss": ("choice", ["linear", "square"])},
    "bag": {"n": ("int", 50, 300), "depth": ("int", 4, 14), "ms": ("float", .4, 1)}, "dt": {"depth": ("int", 2, 12), "min_leaf": ("int", 2, 40)},
    "lgbm_rank": {"n": ("int", 100, 800), "lr": ("log", 0.02, 0.12), "leaves": ("int", 3, 31), "min_child": ("int", 5, 60), "obj": ("choice", ["lambdarank", "rank_xendcg"])},
    "xgb_rank": {"n": ("int", 100, 600), "depth": ("int", 2, 6), "lr": ("log", 0.02, 0.12), "obj": ("choice", ["rank:pairwise", "rank:ndcg"])},
    "lasso": {"alpha": ("log", 0.001, 0.5)}, "bayridge": {"a": ("log", 1e-7, 1e-3), "l": ("log", 1e-7, 1e-3)},
    "huber": {"eps": ("float", 1.05, 2.5), "alpha": ("log", 1e-4, 10)}, "pcr": {"k": ("int", 2, 40), "alpha": ("log", 1, 1000)}, "pls": {"k": ("int", 1, 30)},
    "svr": {"kernel": ("choice", ["rbf", "linear"]), "C": ("log", 0.1, 30), "eps": ("float", 0.05, 2.0), "gamma": ("log", 1e-3, 0.1)},
    "kridge": {"alpha": ("log", 0.01, 30), "kernel": ("choice", ["rbf", "laplacian"]), "gamma": ("log", 1e-3, 0.1)},
    "gp": {"ls": ("log", 2, 40), "noise": ("log", 0.05, 5)}, "stack": {"final": ("log", 1, 1000), "passthrough": ("choice", [False, True])},
    "mlp": {"hidden": ("choice", [32, 64, 128, 256]), "dropout": ("float", 0, .4), "wd": ("log", 1e-5, 1e-1), "epochs": ("int", 20, 100), "lr": ("log", 5e-4, 5e-3), "batch": ("choice", [64, 128, 256])},
    "resnet": {"hidden": ("choice", [32, 64, 128]), "layers": ("int", 1, 4), "dropout": ("float", 0, .4), "wd": ("log", 1e-5, 1e-1), "epochs": ("int", 20, 100), "lr": ("log", 5e-4, 5e-3), "batch": ("choice", [64, 128, 256])},
    "ft": {"d": ("choice", [16, 32, 64]), "layers": ("int", 1, 3), "dropout": ("float", 0, .3), "wd": ("log", 1e-5, 1e-1), "epochs": ("int", 10, 40), "lr": ("log", 3e-4, 3e-3), "batch": ("choice", [64, 128])},
    "racetf": {"d": ("choice", [32, 64, 128]), "layers": ("int", 1, 3), "dropout": ("float", 0, .3), "wd": ("log", 1e-5, 1e-1), "epochs": ("int", 20, 80), "lr": ("log", 3e-4, 3e-3)},
}
DEFAULTS = {"catboost": {"n": 300, "depth": 3, "lr": 0.06}, "xgb": {"n": 300, "depth": 3, "lr": 0.05}, "hgb": {"n": 200, "lr": 0.05, "leaves": 6},
            "ridge": {"alpha": 300}, "enet": {"alpha": 0.05, "l1r": 0.3}, "rf": {"n": 300, "depth": 8, "min_leaf": 8}, "et": {"n": 300, "depth": 10, "min_leaf": 5},
            "fm": {"k": 8, "deep": 0, "epochs": 40, "lr": 3e-3, "wd": 1e-4, "ewd": 1e-2, "batch": 256, "loss": "l1"},
            "knn": {"k": 15, "nf": 16, "w": "distance", "p": 2, "pca": 0}, "latpure": {},
            "gbr": {"n": 300, "lr": 0.05, "depth": 3}, "ada": {"n": 150, "lr": 0.3, "depth": 3}, "bag": {"n": 100, "depth": 8}, "dt": {"depth": 5, "min_leaf": 15},
            "lgbm_rank": {"n": 300, "lr": 0.05, "leaves": 6}, "xgb_rank": {"n": 300, "lr": 0.05, "depth": 3}, "lasso": {"alpha": 0.03}, "bayridge": {}, "huber": {"eps": 1.35, "alpha": 1.0},
            "pcr": {"k": 12, "alpha": 10.0}, "pls": {"k": 6}, "svr": {"kernel": "rbf", "C": 3.0, "eps": 0.5}, "kridge": {"alpha": 1.0, "kernel": "rbf"}, "gp": {"ls": 10.0, "noise": 0.5},
            "stack": {"final": 10.0, "passthrough": False},
            "mlp": {"hidden": 64, "epochs": 60}, "resnet": {"hidden": 64, "layers": 2, "epochs": 60}, "ft": {"d": 32, "layers": 2, "epochs": 20}, "racetf": {"d": 64, "layers": 2, "epochs": 60},
            "lgbm": BASELINE["params"]}


def sample_param(spec, rng):
    k = spec[0]
    if k == "int": return int(rng.integers(spec[1], spec[2] + 1))
    if k == "float": return float(round(rng.uniform(spec[1], spec[2]), 4))
    if k == "log": return float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2]))))
    return spec[1][rng.integers(len(spec[1]))]


def nudge(spec, v, rng):
    k = spec[0]
    if k == "int": return int(np.clip(round(v * np.exp(rng.normal(0, .25))) if v else v + 1, spec[1], spec[2]))
    if k == "float": return float(np.clip(v + rng.normal(0, .15 * (spec[2] - spec[1])), spec[1], spec[2]))
    if k == "log": return float(np.clip(v * np.exp(rng.normal(0, .35)), spec[1], spec[2]))
    return spec[1][rng.integers(len(spec[1]))]


def mk(fam="lgbm", params=None, groups="PSM", drop=(), add=(), target="pos", seeds=3, topk=None, colfrac=None, colseed=None):
    c = {"fam": fam, "params": dict(DEFAULTS.get(fam, {}) if params is None else params), "groups": "".join(sorted(groups)),
         "drop": sorted(drop), "add": sorted(add), "target": target, "seeds": seeds}
    if topk: c["topk"] = int(topk)
    if colfrac: c["colfrac"] = float(colfrac); c["colseed"] = int(colseed or 0)
    return c


def wide_random(rng):
    """One random point of the 25-switch space with a random number of columns and a random (fast) model family."""
    p = rng.uniform(0.08, 0.9); g = [s for s in SWITCHES if rng.random() < p]
    u = rng.random(); fam = "lgbm" if u < .55 else FAST[rng.integers(len(FAST))]
    if fam == "latpure" and not set(g) & set("IJK"): g += [list("IJK")[rng.integers(3)]]
    params = None
    if fam == "lgbm" and rng.random() < .3: params = {k: sample_param(sp, rng) for k, sp in PS["lgbm"].items() if rng.random() < .6} | {"obj": "l1"}
    if params is not None: params = dict(DEFAULTS["lgbm"], **params)
    v = rng.random(); kw = {}
    if v < .3 and fam != "latpure": kw["topk"] = TOPK[rng.integers(len(TOPK))]
    elif v < .5 and fam != "latpure": kw["colfrac"] = COLFRAC[rng.integers(len(COLFRAC))]; kw["colseed"] = int(rng.integers(1000))
    return mk(fam, params, "".join(sorted(g)), target="gap" if rng.random() < .1 else "pos", **kw)


def colinfo():
    p = WORK / "colinfo.json"
    if p.exists(): return json.load(open(p))
    cg = column_groups(list(load_built().columns)); json.dump(cg, open(p, "w")); return cg


def feature_set(c): return (c["groups"], tuple(c.get("add", [])), tuple(c.get("drop", [])))


_S0 = []
def stage0_list():
    """The fixed experiments, in the order they are queued. Returns [(priority, cfg)]."""
    if _S0: return _S0
    cg = colinfo(); new_cols = [c for c, g in cg.items() if g in GROUPS]; core = [c for c, g in cg.items() if g == "core"]
    base_cols = [c for c, g in cg.items() if g in "PSM"]; lat_cols = [c for c, g in cg.items() if g in "IJK"]
    out = [(0, mk())]
    for fam in FAMILIES:
        if fam != "lgbm" and fam != "latpure":
            out.append((0, mk(fam))); out.append((0, mk(fam, groups="PSM" + "".join(GROUPS))))
    for g in GROUPS: out.append((0, mk(groups="PSM" + g)))                      # each group alone on top of the base blocks
    for c in lat_cols: out.append((0, mk("latpure", add=[c], groups="")))
    for g in ("I", "J", "K", "IJK"): out.append((0, mk("latpure", groups=g)))
    for c in new_cols: out.append((1, mk(add=[c])))                             # each new feature alone on top of the baseline
    for c in core + base_cols: out.append((1, mk(drop=[c])))                    # each current feature dropped alone
    for g in ("D", "DE", "ADE", "ABCDEFGH", "ABCDEFGHIJK"): out.append((2, mk(target="gap", groups="PSM" + g)))
    for k, deep, ep in itertools.product((4, 16), (0, 32), (25, 60)): out.append((2, mk("fm", groups="PSMIJK", params=dict(DEFAULTS["fm"], k=k, deep=deep, epochs=ep))))
    for k, nf in itertools.product((8, 25, 60), (8, 20, 40)): out.append((2, mk("knn", groups="PSMIJK", params=dict(DEFAULTS["knn"], k=k, nf=nf))))
    fact = [mk(groups="".join(ORIG[i] for i in range(len(ORIG)) if m >> i & 1)) for m in range(2 ** len(ORIG))]
    order = np.random.default_rng(5).permutation(len(fact))                      # random order: partial results stay representative
    out += [(4, fact[i]) for i in order]
    rng = np.random.default_rng(11); seen = set()
    for _ in range(N_WIDE):
        c = wide_random(rng); i = cfg_id(c)
        if i not in seen: seen.add(i); out.append((6, c))
    _S0.extend(out); return _S0


_FID = []
def factorial_ids():
    if not _FID: _FID.append({cfg_id(c) for p, c in stage0_list() if p == 4})
    return _FID[0]


def mutate(cfg, rng, cg, pool=None):
    c = copy.deepcopy(cfg); new_cols = [k for k, g in cg.items() if g in GROUPS or g == "X"]
    for _ in range(1 + int(rng.random() < .45) + int(rng.random() < .15)):
        op = rng.choice(["group", "add", "drop", "param", "param", "param", "family", "target", "cross", "cols"], p=[.15, .1, .1, .2, .1, .1, .07, .03, .07, .08])
        if op == "group":
            L = SWITCHES[rng.integers(len(SWITCHES))]; s = set(c["groups"]); s ^= {L}; c["groups"] = "".join(sorted(s))
        elif op == "add":
            off = [k for k in new_cols if cg[k] not in c["groups"] and k not in c["add"]]
            if off: c["add"] = sorted(set(c["add"]) | {off[rng.integers(len(off))]})
        elif op == "drop":
            if c["add"] and rng.random() < .4: c["add"] = sorted(set(c["add"]) - {c["add"][rng.integers(len(c["add"]))]})
            elif c["drop"] and rng.random() < .4: c["drop"] = sorted(set(c["drop"]) - {c["drop"][rng.integers(len(c["drop"]))]})
            else:
                on = [k for k, g in cg.items() if (g == "core" or g in c["groups"]) and k not in c["drop"]]
                if on: c["drop"] = sorted(set(c["drop"]) | {on[rng.integers(len(on))]})
        elif op == "param":
            sp = PS.get(c["fam"], {})
            if sp:
                n = list(sp)[rng.integers(len(sp))]; v = c["params"].get(n)
                c["params"][n] = sample_param(sp[n], rng) if v is None else nudge(sp[n], v, rng)
        elif op == "family":
            w = np.array([SLOW.get(f, 1.0) for f in FAMILIES]); f = FAMILIES[rng.choice(len(FAMILIES), p=w / w.sum())]   # slow families are picked less often
            if f != c["fam"]: c["fam"] = f; c["params"] = dict(DEFAULTS.get(f, {}))
        elif op == "target":
            c["target"] = "gap" if c.get("target", "pos") == "pos" else "pos"
        elif op == "cols":                                                  # change the number of columns: top-k by importance, a random fraction, or all
            r = rng.random(); c.pop("topk", None); c.pop("colfrac", None); c.pop("colseed", None)
            if r < .45: c["topk"] = TOPK[rng.integers(len(TOPK))]
            elif r < .75: c["colfrac"] = COLFRAC[rng.integers(len(COLFRAC))]; c["colseed"] = int(rng.integers(1000))
        elif op == "cross" and pool:
            o = pool[rng.integers(len(pool))]
            c["groups"] = "".join(sorted(set(c["groups"]) | (set(o["groups"]) if rng.random() < .5 else set())))
            c["add"] = sorted(set(c["add"]) | set(o.get("add", [])) if rng.random() < .5 else c["add"])
            if rng.random() < .3 and o["fam"] == c["fam"]: c["params"] = dict(o["params"])
    c["seeds"] = cfg.get("seeds", 3)
    return c


def slim(r):
    """Keep what the search and the reports need (the per-season inner losses are dropped to save memory)."""
    if "error" in r: return {"id": r["id"], "cfg": r["cfg"], "error": r["error"]}
    out = {k: r.get(k) for k in ("id", "cfg", "n_features", "seconds", "t", "raw_mae_by_season")}
    for obj in ("mae", "exact"): out[obj] = {y: {k: v for k, v in s.items() if k != "inner_by_season"} for y, s in r[obj].items() if s}
    return out


class Pool:
    """Incremental reader of finished results: one append-only .jsonl file per worker, read from the last offset."""
    def __init__(self): self.res = {}; self.off = {}
    def refresh(self):
        for f in sorted((WORK / "results").glob("*.jsonl")):
            o = self.off.get(f.name, 0)
            with open(f, "rb") as fh:
                fh.seek(o); data = fh.read()
            end = data.rfind(b"\n")
            if end < 0: continue
            for line in data[:end + 1].splitlines():
                try: r = json.loads(line)
                except Exception: continue
                self.res[r["id"]] = slim(r)
            self.off[f.name] = o + end + 1
        return self.res


def lineage_score(r, Y, obj):
    s = (r.get(obj) or {}).get(str(Y))
    if not s: return None
    return s["inner"] if obj == "mae" else -s["inner"]            # lower is better for every lineage


def _names(d):
    return [e.name for e in os.scandir(d) if not e.name.startswith(".")] if d.exists() else []


def queued_ids():
    return {n[:-5].split("_", 1)[1] for n in _names(WORK / "queue")} | {n[:-5].split("__", 1)[1] for n in _names(WORK / "claimed")}


def enqueue(cfg, prio):
    cid = cfg_id(cfg)
    tmp = WORK / "queue" / f".{cid}.tmp"; json.dump({"id": cid, "cfg": cfg, "prio": prio, "t": time.time()}, open(tmp, "w"))
    os.replace(tmp, WORK / "queue" / f"p{prio:02d}_{cid}.json")


def backlog(): return len(_names(WORK / "queue"))


def give_back(f):
    """Return a claimed task to the queue; after two failed attempts record it as an error instead (so one bad task cannot loop forever)."""
    try: t = json.load(open(f))
    except Exception: f.unlink(missing_ok=True); return
    t["attempts"] = t.get("attempts", 0) + 1; cid = t["id"]
    if t["attempts"] >= 2:
        with open(WORK / "results" / "planner.jsonl", "a") as o:
            o.write(json.dumps({"id": cid, "cfg": t["cfg"], "error": "task hung or killed twice", "t": time.time()}) + "\n")
        f.unlink(missing_ok=True)
    else:
        tmp = WORK / "queue" / f".{cid}.tmp"; json.dump(t, open(tmp, "w")); os.replace(tmp, WORK / "queue" / f"p05_{cid}.json"); f.unlink(missing_ok=True)


def requeue_stale(done_ids, max_age_h=3.0):
    now = time.time()
    for f in (WORK / "claimed").glob("*.json"):
        if now - f.stat().st_mtime > max_age_h * 3600:
            cid = f.stem.split("__", 1)[1]
            if cid not in done_ids: give_back(f)
            else: f.unlink(missing_ok=True)


def _top_sets(res, per, kinds=None):
    """Best distinct group sets of every lineage, judged on the factorial rows."""
    fact = factorial_ids(); sets = []
    for Y, obj in LINEAGES:
        ranked = sorted(((lineage_score(r, Y, obj), r) for k, r in res.items() if k in fact and lineage_score(r, Y, obj) is not None), key=lambda t: t[0])
        got = 0
        for sc, r in ranked:
            g = r["cfg"]["groups"]
            if g in sets: continue
            sets.append(g); got += 1
            if got >= per: break
    return sets


def _push(name, cfgs, prio):
    """Park a long list of tasks on disk; generate() feeds it to the queue a chunk at a time (a huge queue directory is slow on CephFS)."""
    tmp = WORK / f".dyn_{name}.tmp"; json.dump({"prio": prio, "cfgs": cfgs}, open(tmp, "w")); os.replace(tmp, WORK / f"dyn_{name}.json"); (WORK / f"dyn_{name}.cur").write_text("0")


def _dynamic_stages(res):
    """After the factorial of the first 15 switches: stage 1 (best sets x every model family), stage 2 (the 10 new groups x best sets),
    stage 3 (column-count sweeps of the best sets)."""
    top6 = _top_sets(res, 6); top3 = _top_sets(res, 3)
    s1 = []
    for g in top6:
        for fam in FAMILIES:
            if fam == "lgbm" or (fam == "latpure" and not set(g) & set("IJK")): continue
            s1.append(mk(fam, groups=g))
        s1.append(mk(groups=g, target="gap"))
    _push("stage1", s1, 3)
    s2 = [mk(groups=g + "".join(NEW_GROUPS[i] for i in range(len(NEW_GROUPS)) if m >> i & 1)) for g in top3 for m in range(2 ** len(NEW_GROUPS))]
    _push("stage2", s2, 5)
    allg = "".join(sorted(SWITCHES)); s3 = []
    for g in top6 + [allg, "PSM"]:
        for k in TOPK: s3.append(mk(groups=g + "".join(NEW_GROUPS), topk=k)); s3.append(mk(groups=g, topk=k))
        for f in COLFRAC:
            for sd in range(4): s3.append(mk(groups=g + "".join(NEW_GROUPS), colfrac=f, colseed=sd))
    _push("stage3", s3, 4)


def _feed_dynamic(known):
    n = 0; left = 0
    for f in sorted(WORK.glob("dyn_*.json")):
        cp = f.with_suffix(".cur"); cur = int(cp.read_text()) if cp.exists() else 0
        d = json.load(open(f)); cf = d["cfgs"]
        added = 0
        while cur < len(cf) and added < STAGE0_CHUNK:
            c = cf[cur]; cur += 1; cid = cfg_id(c)
            if cid not in known: enqueue(c, d["prio"]); known.add(cid); added += 1
        cp.write_text(str(cur)); n += added; left += len(cf) - cur
    return n, left


def generate(pool, rng, per_lineage=None):
    """Queue the next batch. Returns number of tasks added."""
    per = per_lineage or int(os.environ.get("AB_PER_LINEAGE", 10))
    res = pool.refresh()
    if len(res) >= int(os.environ.get("AB_MAX_EVALS", 1000000)): return 0
    known = set(res) | queued_ids(); n = 0
    S0 = stage0_list(); cp = WORK / "stage0.cursor"; cur = int(cp.read_text()) if cp.exists() else 0; added = 0
    while cur < len(S0) and added < STAGE0_CHUNK:
        prio, cfg = S0[cur]; cur += 1; cid = cfg_id(cfg)
        if cid not in known: enqueue(cfg, prio); known.add(cid); added += 1
    cp.write_text(str(cur)); n += added
    marker = WORK / "stage1.done"
    if not marker.exists():
        fact = factorial_ids()
        if sum(1 for k in fact if k in res) >= 0.99 * len(fact): _dynamic_stages(res); marker.write_text("1")
    dn, left = _feed_dynamic(known); n += dn
    if cur < len(S0) or not marker.exists() or left > 0: return n               # evolution starts when every fixed experiment is queued
    cg = colinfo()
    for Y, obj in LINEAGES:
        ranked = sorted(((lineage_score(r, Y, obj), r) for r in res.values() if lineage_score(r, Y, obj) is not None), key=lambda t: t[0])
        if len(ranked) < 3: continue
        parents = [r["cfg"] for _, r in ranked[:12]]
        for sc, r in ranked[:2]:                                                  # confirmation: re-run the top 2 with 10 seeds once
            if r["cfg"].get("seeds", 3) < 10 and r["cfg"]["fam"] not in DETERMINISTIC:
                c = copy.deepcopy(r["cfg"]); c["seeds"] = 10
                if cfg_id(c) not in known: enqueue(c, 6); known.add(cfg_id(c)); n += 1
        tries = 0; got = 0
        while got < per and tries < per * 12:
            tries += 1; w = rng.exponential(1.0)                              # favour the better parents
            child = mutate(parents[min(int(w * 3), len(parents) - 1)], rng, cg, parents)
            cid = cfg_id(child)
            if cid in known: continue
            enqueue(child, 10); known.add(cid); got += 1; n += 1
    return n
