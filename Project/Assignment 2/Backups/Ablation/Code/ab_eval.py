"""Evaluate one configuration on all rolling folds (validate on season s, train on 2014..s-1, s = 2015..2024)."""
import json, hashlib, os, pickle, time, numpy as np, pandas as pd
from ab_config import *
from ab_features import build, load_inputs
from ab_models import features_for, fit_predict, DETERMINISTIC, ID_COLS
from ab_scoring import score_all

BASELINE = {"fam": "lgbm", "params": {"obj": "l1", "n": 200, "leaves": 4, "lr": 0.05}, "groups": "PSM", "drop": [], "add": [], "target": "pos", "seeds": 3}


def cfg_id(cfg):
    c = {k: cfg[k] for k in sorted(cfg)}; c["drop"] = sorted(c.get("drop", [])); c["add"] = sorted(c.get("add", [])); c["groups"] = "".join(sorted(c["groups"]))
    return hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:12]


def load_built():
    p = WORK / "built.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    b = build(*load_inputs())
    tmp = WORK / f"built.{os.getpid()}.tmp"; pickle.dump(b, open(tmp, "wb")); os.replace(tmp, p)
    return b


def rank_in_race(pred, race, grid):
    df = pd.DataFrame({"r": race, "p": pred, "g": grid}); df["k"] = df.p + 1e-6 * df.g
    return df.groupby("r").k.rank(method="first").values.astype(float)


def subset_columns(cfg, cols):
    """Column-count experiments: `colfrac` keeps a random fraction of the columns (fixed by `colseed`); `topk` is applied inside each fold."""
    ids = [c for c in cols if c in ID_COLS]; feats = [c for c in cols if c not in ID_COLS]
    if cfg.get("colfrac") and cfg["fam"] != "latpure":
        keep = np.random.default_rng(cfg.get("colseed", 0)).random(len(feats)) < cfg["colfrac"]
        if keep.sum() < 3: keep[:3] = True
        feats = [c for c, k in zip(feats, keep) if k]
    return feats, ids


def top_k(tr, feats, y, k, seed):
    """The k most useful columns by gain in a small LightGBM fitted on the TRAINING rows of the fold only."""
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=120, learning_rate=0.06, num_leaves=6, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                          importance_type="gain", n_jobs=1, random_state=seed, verbose=-1).fit(tr[feats].values.astype(float), y)
    return [feats[i] for i in np.argsort(-m.feature_importances_)[:k]]


def oof_predictions(cfg, built, device="cpu"):
    cols = features_for(cfg, list(built.columns)); feats0, ids = subset_columns(cfg, cols); seasons = range(FIRST_VAL_SEASON, LAST_DEV_SEASON + 1)
    outs = []
    for s in seasons:
        tr = built[(built.season < s) & (~built.warmup.astype(bool))]; va = built[built.season == s]
        target = cfg.get("target", "pos")
        if target == "gap": tr = tr[tr.y_gap.notna()]
        ytr = tr.y_gap.values if target == "gap" else tr.y_pos.values
        feats = top_k(tr, feats0, ytr, cfg["topk"], SEED) if cfg.get("topk") and len(feats0) > cfg["topk"] and cfg["fam"] != "latpure" else feats0
        cols = feats + ids
        Xtr, Xva = tr[cols].values.astype(float), va[cols].values.astype(float)
        rtr, rva = pd.factorize(tr.race_id)[0], pd.factorize(va.race_id)[0]
        n_seeds = 1 if cfg["fam"] in DETERMINISTIC else cfg.get("seeds", 3)
        pr = np.mean([fit_predict(cfg, Xtr, ytr, Xva, SEED + 101 * k, rtr, rva, device) for k in range(n_seeds)], axis=0)
        if target == "gap": pr = rank_in_race(pr, va.race_id.values, va.grid.values)
        outs.append(pd.DataFrame({"i": va.index, "pred": pr}))
    return pd.concat(outs)


def evaluate(cfg, built, device="cpu"):
    t0 = time.time(); o = oof_predictions(cfg, built, device)
    P = built.loc[o.i.values, ["season", "race_id", "finished", "y_pos", "grid"]].copy(); P["pred"] = o.pred.values
    res = {"id": cfg_id(cfg), "cfg": cfg, "n_features": (cfg.get("topk") or len(subset_columns(cfg, features_for(cfg, list(built.columns)))[0]))}
    res.update(score_all(P)); res["seconds"] = round(time.time() - t0, 1)
    return res
