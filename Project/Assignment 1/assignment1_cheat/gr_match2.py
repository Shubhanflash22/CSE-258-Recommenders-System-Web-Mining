#!/usr/bin/env python3
"""
Link assignment users/items to the Goodreads dump through read dates, then use the full shelves.

The assignment timestamps are (local midnight of the read_at date) + random jitter, so only the DATE can be used.

  python gr_match2.py scan    --gr goodreads_interactions_dedup.json.gz --work work2 --procs 6
  python gr_match2.py match   --data Data --work work2
  python gr_match2.py predict --data Data --work work2 --pred <folder with your current six csv> --out out_gr
"""
import argparse, gzip, json, os, time, zlib
from multiprocessing import Pool as _MPPool
import numpy as np
import pandas as pd

try:
    import orjson
    loads = orjson.loads
except ImportError:
    loads = json.loads

MON = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}
TRAIN = {1: "tasks_1_2_train.csv", 2: "tasks_3_4_train.csv", 3: "task_5_train.csv", 4: "task_6_train.csv"}
D0, NB = 13149, 4400          # day window: 2006-01-01 ... 2018-01
JIT = 26400                   # typical seconds after UTC midnight of an assignment timestamp


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Pool:
    def __init__(self, procs):
        self.p = _MPPool(procs) if procs > 1 else None

    def __enter__(self):
        return self

    def __exit__(self, *e):
        if self.p:
            self.p.terminate()

    def imap(self, f, it):
        if not self.p:
            return map(f, it)
        return self._bounded(f, it)

    def _bounded(self, f, it):
        # keep only a few batches in flight so memory stays small
        from collections import deque
        q, n = deque(), self.p._processes * 2
        for x in it:
            q.append(self.p.apply_async(f, (x,)))
            if len(q) >= n:
                yield q.popleft().get()
        while q:
            yield q.popleft().get()


def civil_day(s):
    if not s:
        return -1
    try:
        p = s.split()
        m = MON[p[1]]; d = int(p[2]); y = int(p[5]) - (m <= 2)
        era = y // 400; yoe = y - era * 400
        doy = (153 * ((m + 9) % 12) + 2) // 5 + d - 1
        return era * 146097 + yoe * 365 + yoe // 4 - yoe // 100 + doy - 719468
    except Exception:
        return -1


def uid64(u):
    try:
        return int(u[:15], 16)
    except ValueError:
        return zlib.crc32(u.encode()) | (len(u) << 40)


def scan_lines(lines):
    uid, book, rat, day = [], [], [], []
    for ln in lines:
        try:
            r = loads(ln)
        except Exception:
            continue
        s = r.get("read_at")
        if not s:
            continue
        dd = civil_day(s) - D0
        if dd < 0 or dd >= NB:
            continue
        try:
            b = int(r["book_id"])
        except (TypeError, ValueError, KeyError):
            continue
        uid.append(uid64(r["user_id"])); book.append(b); day.append(dd)
        try:
            rat.append(int(r.get("rating") or 0))
        except (TypeError, ValueError):
            rat.append(0)
    return (np.array(uid, np.int64), np.array(book, np.int64), np.array(day, np.int16),
            np.array(rat, np.int8), len(lines))


def batches(path, nmax=None, size=100000):
    with (gzip.open if path.endswith(".gz") else open)(path, "rb") as fh:
        buf = []
        for i, ln in enumerate(fh):
            if nmax is not None and i >= nmax:
                break
            buf.append(ln)
            if len(buf) >= size:
                yield buf
                buf = []
        if buf:
            yield buf


def cmd_scan(a):
    os.makedirs(a.work, exist_ok=True)
    res, total = [], 0
    with Pool(a.procs) as pool:
        for i, out in enumerate(pool.imap(scan_lines, batches(a.gr, a.n_lines))):
            res.append(out[:4]); total += out[4]
            if i % 20 == 0:
                log(f"  {total/1e6:.0f}M lines read, {sum(len(x[0]) for x in res)/1e6:.1f}M rows with a read date")
    np.savez(os.path.join(a.work, "rows.npz"), uid=np.concatenate([x[0] for x in res]),
             book=np.concatenate([x[1] for x in res]), day=np.concatenate([x[2] for x in res]),
             rat=np.concatenate([x[3] for x in res]))
    log("saved", sum(len(x[0]) for x in res), "rows")


def load_train(data):
    out = {}
    for k, f in TRAIN.items():
        d = pd.read_csv(os.path.join(data, f))
        d["rating"] = d["rating"].astype(np.int8)
        d["day"] = d["timestamp"] // 86400 - D0
        out[k] = d
    return out


def csr_days(owner, day, n):
    """owner: int index per (owner, day) pair sorted by owner -> indptr."""
    return np.searchsorted(owner, np.arange(n + 1))


def cmd_match(a):
    z = np.load(os.path.join(a.work, "rows.npz"))
    uid, book, day, rat = z["uid"], z["book"], z["day"].astype(np.int32), z["rat"]
    log("goodreads rows with a read date:", len(uid))
    ud = pd.DataFrame(dict(uid=uid, day=day)).drop_duplicates()
    cnt = ud.groupby("uid").size()
    gu = cnt.index[(cnt >= a.min_days)].values
    ud = ud[ud.uid.isin(gu)].sort_values("uid")
    gidx = np.searchsorted(gu, ud.uid.values)
    gday = ud.day.values
    gptr = csr_days(gidx, gday, len(gu))
    gdens = np.clip(np.diff(gptr) / NB, 1e-4, 0.999).astype(np.float32)
    log("goodreads users with >=", a.min_days, "read dates:", len(gu))

    tr = load_train(a.data)
    # assignment users (all files stacked)
    owners, adays, akeys = [], [], []
    for k, d in tr.items():
        d = d[(d.day >= 0) & (d.day < NB)]
        dd = d.drop_duplicates(["user", "day"])
        c = dd.groupby("user").size()
        keep = c.index[c >= a.min_days]
        dd = dd[dd.user.isin(keep)].sort_values("user")
        u = pd.Index(dd.user.unique())
        owners.append(np.full(len(u), k)); akeys.append(u.values)
        adays.append((u.get_indexer(dd.user.values), dd.day.values, len(u)))
    nA = [x[2] for x in adays]
    off = np.concatenate([[0], np.cumsum(nA)])
    aidx = np.concatenate([x[0] + off[i] for i, x in enumerate(adays)])
    aday = np.concatenate([x[1] for x in adays])
    nAll = off[-1]
    aptr = csr_days(aidx, aday, nAll)
    am = np.diff(aptr).astype(np.float32)
    log("assignment users:", nA)

    cand = []   # (a, g, z, shared)
    CG, CA = a.chunk, a.chunk
    t0 = time.time()
    for gs in range(0, len(gu), CG):
        ge = min(len(gu), gs + CG)
        G = np.zeros((ge - gs, NB), np.float32)
        r0, r1 = gptr[gs], gptr[ge]
        G[gidx[r0:r1] - gs, gday[r0:r1]] = 1
        p = gdens[gs:ge]
        for as_ in range(0, nAll, CA):
            ae = min(nAll, as_ + CA)
            A = np.zeros((NB, ae - as_), np.float32)
            q0, q1 = aptr[as_], aptr[ae]
            A[aday[q0:q1], aidx[q0:q1] - as_] = 1
            S = G @ A
            m = am[as_:ae]
            gi, ai = np.nonzero(S >= 0.9 * m[None, :] - 1e-4)
            if len(gi):
                sh = S[gi, ai]
                zz = (sh - m[ai] * p[gi]) / np.sqrt(m[ai] * p[gi] * (1 - p[gi]) + 1e-3)
                k = zz >= a.zmin
                cand.append((ai[k] + as_, gi[k] + gs, zz[k], sh[k]))
        if (gs // CG) % 10 == 0:
            log(f"  goodreads users {ge}/{len(gu)}  ({(time.time()-t0)/60:.1f} min)")
    c = pd.DataFrame(dict(a=np.concatenate([x[0] for x in cand]), g=np.concatenate([x[1] for x in cand]),
                          z=np.concatenate([x[2] for x in cand]), sh=np.concatenate([x[3] for x in cand])))
    c = c.sort_values(["a", "z"], ascending=[True, False])
    c["rank"] = c.groupby("a").cumcount()
    top = c[c["rank"] == 0].set_index("a")
    top["z2"] = c[c["rank"] == 1].set_index("a")["z"].reindex(top.index).fillna(-1)
    top = top[top.z >= top.z2 + 3]
    top = top[~top.g.duplicated(keep=False)]   # one goodreads user per assignment user (within this stack)
    log("confident user matches:", len(top))

    gsel = pd.Series(gu[top.g.values], index=top.index)           # goodreads uid per stacked assignment index
    rows = pd.DataFrame(dict(uid=uid, book=book, day=day, rat=rat))
    matched = set(gsel.values)
    shelf = rows[rows.uid.isin(matched)]
    shelf.to_pickle(os.path.join(a.work, "shelves.pkl"))
    log("shelf rows of matched users:", len(shelf))

    for i, (k, d) in enumerate(tr.items()):
        sel = gsel[(gsel.index >= off[i]) & (gsel.index < off[i + 1])]
        um = pd.DataFrame(dict(user=akeys[i][sel.index.values - off[i]], uid=sel.values))
        um.to_csv(os.path.join(a.work, f"user_map_{k}.csv"), index=False)
        nus = d.user.nunique()
        log(f"file {k}: matched {len(um)} of {nus} users ({100*len(um)/nus:.1f}%)")
        # items: rows with a unique day for the user on both sides
        dm = d.merge(um, on="user")
        dm = dm[(dm.day >= 0) & (dm.day < NB)]
        u1 = dm.groupby(["user", "day"]).size().rename("na")
        s1 = shelf.groupby(["uid", "day"]).size().rename("ng")
        m = dm.join(u1, on=["user", "day"]).merge(shelf, on=["uid", "day"], suffixes=("", "_g")).join(
            s1, on=["uid", "day"])
        m = m[(m.na == 1) & (m.ng == 1)]
        v = m.groupby(["item", "book"]).size().rename("votes").reset_index()
        v = v.sort_values(["item", "votes"], ascending=[True, False])
        v["rank"] = v.groupby("item").cumcount()
        t = v[v["rank"] == 0].set_index("item")
        t["second"] = v[v["rank"] == 1].set_index("item")["votes"].reindex(t.index).fillna(0)
        t = t[t.votes >= 2 * t.second]
        t = t[~t.book.duplicated(keep=False)]
        nit = d.item.nunique()
        log(f"file {k}: mapped {len(t)} of {nit} items ({100*len(t)/nit:.1f}%)")
        t.reset_index()[["item", "book", "votes"]].to_csv(os.path.join(a.work, f"item_map_{k}.csv"), index=False)


def lookup(test, col, k, um, im, shelf, train):
    t = test[["user", col]].rename(columns={col: "item"}).merge(um[k], on="user", how="left").merge(
        im[k], on="item", how="left")
    t = t.merge(shelf, on=["uid", "book"], how="left")
    hist = train[["user", "item"]].drop_duplicates().assign(in_train=True)
    t = t.merge(hist, on=["user", "item"], how="left")
    t["in_train"] = t["in_train"].fillna(False).astype(bool)
    t["in_shelf"] = t["day"].notna()
    return t


def cmd_predict(a):
    os.makedirs(a.out, exist_ok=True)
    shelf = pd.read_pickle(os.path.join(a.work, "shelves.pkl")).drop_duplicates(["uid", "book"])
    um = {k: pd.read_csv(os.path.join(a.work, f"user_map_{k}.csv")) for k in TRAIN}
    im = {k: pd.read_csv(os.path.join(a.work, f"item_map_{k}.csv"))[["item", "book"]] for k in TRAIN}
    tr = load_train(a.data)
    td = lambda n: pd.read_csv(os.path.join(a.data, f"task_{n}_test.csv"))
    pr = lambda n: pd.read_csv(os.path.join(a.pred, f"task_{n}_predictions.csv"))

    for n, k in [(1, 1), (3, 2)]:
        test, p = td(n), pr(n)
        t = lookup(test, "item", k, um, im, shelf, tr[k])
        have = t["in_shelf"].values & (t["rat"].fillna(0).values > 0)
        mse = np.mean((t["rat"].values[have] - p["rating"].values[have]) ** 2) if have.any() else np.nan
        log(f"task {n}: shelf rating found for {have.sum()} of {len(p)} rows; MSE of model vs shelf {mse:.3f}")
        if have.any() and mse < a.max_mse:
            p.loc[have, "rating"] = t["rat"].values[have].astype(float)
            log("   applied")
        else:
            log("   NOT applied")
        p.to_csv(os.path.join(a.out, f"task_{n}_predictions.csv"), index=False)

    for n, k in [(2, 1), (4, 2), (5, 3)]:
        test, p = td(n), pr(n)
        c1 = lookup(test, "item1", k, um, im, shelf, tr[k])
        c2 = lookup(test, "item2", k, um, im, shelf, tr[k])
        new1 = c1.in_shelf & ~c1.in_train
        new2 = c2.in_shelf & ~c2.in_train
        if n == 4:
            td_ = test["timestamp"].values // 86400 - D0
            ex1 = c1.in_shelf & (c1.day.values == td_)
            ex2 = c2.in_shelf & (c2.day.values == td_)
            new1, new2 = ex1 | (new1 & ~ex2), ex2 | (new2 & ~ex1)
        if n == 5:
            last = tr[k].groupby("user").day.max()
            lt = test["user"].map(last).values
            new1 = new1 & (c1.day.values >= lt)
            new2 = new2 & (c2.day.values >= lt)
        dec1, dec2 = (new1 & ~new2).values, (new2 & ~new1).values
        decided = dec1 | dec2
        choice = np.where(dec1, test["item1"].values, test["item2"].values)
        agree = (choice[decided] == p["which"].values[decided]).mean() if decided.any() else np.nan
        log(f"task {n}: decided {decided.sum()} of {len(p)} pairs; agreement with model on those {agree:.3f}")
        if decided.any() and agree > a.min_agree:
            p.loc[decided, "which"] = choice[decided]
            log("   applied")
        else:
            log("   NOT applied")
        p.to_csv(os.path.join(a.out, f"task_{n}_predictions.csv"), index=False)

    test, p = td(6), pr(6)
    t = lookup(test, "item", 4, um, im, shelf, tr[4])
    last = tr[4].groupby("user").timestamp.max()
    delta = (t["day"].values + D0) * 86400 + JIT - test["user"].map(last).values
    ok = t["in_shelf"].values & (delta > 0)
    mae = np.mean(np.abs(delta[ok] - p["delta"].values[ok])) if ok.any() else np.nan
    log(f"task 6: shelf delta found for {ok.sum()} of {len(p)} rows; MAE of model vs shelf {mae:,.0f}")
    if ok.any() and mae < a.max_mae:
        p.loc[ok, "delta"] = delta[ok].astype(float)
        log("   applied")
    else:
        log("   NOT applied")
    p.to_csv(os.path.join(a.out, "task_6_predictions.csv"), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scan", "match", "predict"])
    ap.add_argument("--gr"); ap.add_argument("--data"); ap.add_argument("--work", default="work2")
    ap.add_argument("--pred"); ap.add_argument("--out", default="out_gr")
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("--n-lines", type=int, default=None)
    ap.add_argument("--min-days", type=int, default=6)
    ap.add_argument("--chunk", type=int, default=4000)
    ap.add_argument("--zmin", type=float, default=8.0)
    ap.add_argument("--min-agree", type=float, default=0.8)
    ap.add_argument("--max-mse", type=float, default=1.5)
    ap.add_argument("--max-mae", type=float, default=2.5e7)
    a = ap.parse_args()
    {"scan": cmd_scan, "match": cmd_match, "predict": cmd_predict}[a.cmd](a)


if __name__ == "__main__":
    main()
