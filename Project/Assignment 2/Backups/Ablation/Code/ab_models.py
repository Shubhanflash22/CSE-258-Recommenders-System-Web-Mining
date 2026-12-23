"""Feature selection from a config, and one fit/predict function for every model family."""
import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from ab_features import GROUPS

META = ["race_id", "ord", "date", "season", "round", "circuit_id", "driver_id", "team_key", "constructor_id", "split", "warmup",
        "finished", "y_pos", "y_podium", "y_top10", "y_dnf", "y_gap"]
BASE_GROUPS = {
    "P": ["fp_gap_min", "fp_gap_mean", "fp_gap_last", "fp_n", "fp_rank", "team_fp_gap_best", "drv_vs_tm_fp"],
    "S": ["spr_has", "sq_has", "sq_gap_pct", "spr_pos_c", "spr_dnf", "spr_gain", "spr_team_pos_c"],
    "M": ["con_fin_m", "con_quali_m", "drv_fin_m", "drv_quali_m"],
}
FAMILIES_NN = {"mlp", "resnet", "ft", "racetf"}                      # neural networks (CPU by default, GPU optional via AB_DEVICE)
DETERMINISTIC = {"ridge", "enet", "lasso", "bayridge", "huber", "svr", "kridge", "gp", "pcr", "pls", "knn", "latpure"}                  # one seed is enough
ID_COLS = ["_id_driver", "_id_team", "_id_circuit"]                  # categorical ids of the factorization machine


def column_groups(cols):
    """Map every candidate column to its group letter ('core' for the always-on base set)."""
    g = {}
    extra = {c for c in cols if c.endswith("_rk") or c.endswith("_dm") or c in ("wet_q", "wet_fp", "q_vs_fp")}
    for c in cols:
        if c in META or c.startswith("bl_") or c.startswith("_"): continue
        if c[:2] in tuple(f"{x}_" for x in GROUPS): g[c] = c[0]
        elif c in extra: g[c] = "X"
        else:
            g[c] = next((k for k, v in BASE_GROUPS.items() if c in v), "core")
    return g


def features_for(cfg, cols):
    cg = column_groups(cols); on = set(cfg["groups"])
    feats = [c for c, gname in cg.items() if gname == "core" or gname in on]
    feats = [c for c in feats if c not in set(cfg.get("drop", []))]
    feats += [c for c in cfg.get("add", []) if c in cg and c not in feats]
    if cfg["fam"] == "latpure":                               # nothing fitted: mean of the latent-group predictions that are switched on
        on = set(cfg["groups"])
        out = [c for c, g in cg.items() if g in "IJK" and g in on] + [c for c in cfg.get("add", []) if cg.get(c) in ("I", "J", "K")]
        return list(dict.fromkeys(out)) or [c for c in ("I_als_k4",) if c in cg]
    if cfg["fam"] == "fm":                                    # the factorization machine also gets driver / team / circuit ids (last three columns)
        feats += [c for c in ID_COLS if c in cols and c not in feats]
    return feats


def _impute(Xtr, Xva):
    med = np.nanmedian(Xtr, axis=0); med = np.where(np.isfinite(med), med, 0.0)
    f = lambda X: np.where(np.isfinite(X), X, med[None, :])
    return f(Xtr), f(Xva)


def _scale(Xtr, Xva):
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-2)
    return np.clip((Xtr - mu) / sd, -6, 6), np.clip((Xva - mu) / sd, -6, 6)


def fit_predict(cfg, Xtr, ytr, Xva, seed, rtr=None, rva=None, device="cpu"):
    """Return predictions for Xva. rtr/rva = race codes (for the race-level network)."""
    fam, P = cfg["fam"], cfg.get("params", {})
    if fam == "latpure":
        out = np.nanmean(np.where(np.isfinite(Xva), Xva, np.nan), axis=1)
        return np.where(np.isfinite(out), out, float(np.mean(ytr)))
    if fam == "fm":
        return _fm(P, Xtr, ytr, Xva, seed)
    if fam in ("lgbm_rank", "xgb_rank"):                          # learning-to-rank inside each race (relevance = field size minus finishing position)
        order = np.argsort(rtr, kind="stable"); R = rtr[order]; size = np.bincount(rtr)[R]; rel = np.clip(size - ytr[order], 0, 30).astype(int); grp = np.bincount(R)
        grp = grp[grp > 0]
        if fam == "lgbm_rank":
            import lightgbm as lgb
            m = lgb.LGBMRanker(objective=P.get("obj", "lambdarank"), n_estimators=P.get("n", 300), learning_rate=P.get("lr", 0.05), num_leaves=P.get("leaves", 6),
                               min_child_samples=P.get("min_child", 20), subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1)
            sc = m.fit(Xtr[order], rel, group=grp).predict(Xva)
        else:
            import xgboost as xgb
            m = xgb.XGBRanker(objective=P.get("obj", "rank:pairwise"), n_estimators=P.get("n", 300), learning_rate=P.get("lr", 0.05), max_depth=P.get("depth", 3),
                              subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1, tree_method="hist")
            sc = m.fit(Xtr[order], rel, qid=R).predict(Xva)
        out = np.zeros(len(sc))
        for r_ in np.unique(rva):
            ix = np.where(rva == r_)[0]; out[ix[np.argsort(-sc[ix], kind="stable")]] = np.arange(1, len(ix) + 1)
        return out
    if fam == "lgbm":
        import lightgbm as lgb
        obj = P.get("obj", "l1")
        m = lgb.LGBMRegressor(objective=obj, n_estimators=P.get("n", 200), learning_rate=P.get("lr", 0.05), num_leaves=P.get("leaves", 4),
                              min_child_samples=P.get("min_child", 20), subsample=P.get("subsample", 0.8), subsample_freq=1,
                              colsample_bytree=P.get("colsample", 0.8), reg_lambda=P.get("l2", 1.0), random_state=seed, verbose=-1, n_jobs=1,
                              **({"alpha": P.get("alpha", 2.0)} if obj == "huber" else {}))
        return m.fit(Xtr, ytr).predict(Xva)
    if fam == "catboost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(loss_function=P.get("loss", "MAE"), iterations=P.get("n", 300), depth=P.get("depth", 3), learning_rate=P.get("lr", 0.06),
                              l2_leaf_reg=P.get("l2", 3.0), random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False)
        return m.fit(Xtr, ytr).predict(Xva)
    if fam == "xgb":
        import xgboost as xgb
        m = xgb.XGBRegressor(objective=P.get("obj", "reg:absoluteerror"), n_estimators=P.get("n", 300), learning_rate=P.get("lr", 0.05),
                             max_depth=P.get("depth", 3), subsample=P.get("subsample", 0.8), colsample_bytree=P.get("colsample", 0.8),
                             reg_lambda=P.get("l2", 1.0), min_child_weight=P.get("min_child", 3), random_state=seed, n_jobs=1, tree_method="hist")
        return m.fit(Xtr, ytr).predict(Xva)
    if fam == "hgb":
        from sklearn.ensemble import HistGradientBoostingRegressor as H
        Xtr, Xva = _impute(Xtr, Xva)
        m = H(loss="absolute_error", max_iter=P.get("n", 200), learning_rate=P.get("lr", 0.05), max_leaf_nodes=P.get("leaves", 6), early_stopping=False,
              l2_regularization=P.get("l2", 1.0), random_state=seed)
        return m.fit(Xtr, ytr).predict(Xva)
    Xtr, Xva = _impute(Xtr, Xva)
    if fam in ("dt", "ada", "gbr", "bag"):
        from sklearn.tree import DecisionTreeRegressor as DT
        from sklearn.ensemble import AdaBoostRegressor, GradientBoostingRegressor, BaggingRegressor
        if fam == "dt": m = DT(max_depth=P.get("depth", 5), min_samples_leaf=P.get("min_leaf", 15), random_state=seed)
        elif fam == "ada": m = AdaBoostRegressor(estimator=DT(max_depth=P.get("depth", 3)), n_estimators=P.get("n", 150), learning_rate=P.get("lr", 0.3), loss=P.get("loss", "linear"), random_state=seed)
        elif fam == "gbr": m = GradientBoostingRegressor(loss=P.get("loss", "absolute_error"), n_estimators=P.get("n", 300), learning_rate=P.get("lr", 0.05), max_depth=P.get("depth", 3),
                                                         subsample=P.get("subsample", 0.8), random_state=seed)
        else: m = BaggingRegressor(estimator=DT(max_depth=P.get("depth", 8)), n_estimators=P.get("n", 100), max_samples=P.get("ms", 0.8), random_state=seed, n_jobs=1)
        return m.fit(Xtr, ytr).predict(Xva)
    if fam in ("lasso", "bayridge", "huber", "svr", "kridge", "gp", "pcr", "pls"):
        Xs, Vs = _scale(Xtr, Xva); d = Xs.shape[1]
        if fam == "lasso":
            from sklearn.linear_model import Lasso; m = Lasso(alpha=P.get("alpha", 0.03), max_iter=5000)
        elif fam == "bayridge":
            from sklearn.linear_model import BayesianRidge; m = BayesianRidge(alpha_1=P.get("a", 1e-6), alpha_2=P.get("a", 1e-6), lambda_1=P.get("l", 1e-6), lambda_2=P.get("l", 1e-6))
        elif fam == "huber":
            from sklearn.linear_model import HuberRegressor; m = HuberRegressor(epsilon=P.get("eps", 1.35), alpha=P.get("alpha", 1.0), max_iter=300)
        elif fam == "svr":
            from sklearn.svm import SVR; m = SVR(kernel=P.get("kernel", "rbf"), C=P.get("C", 3.0), epsilon=P.get("eps", 0.5), gamma=P.get("gamma", 1.0 / d))
        elif fam == "kridge":
            from sklearn.kernel_ridge import KernelRidge; m = KernelRidge(alpha=P.get("alpha", 1.0), kernel=P.get("kernel", "rbf"), gamma=P.get("gamma", 1.0 / d))
        elif fam == "gp":
            from sklearn.gaussian_process import GaussianProcessRegressor as GPR
            from sklearn.gaussian_process.kernels import RBF
            m = GPR(kernel=RBF(length_scale=P.get("ls", 10.0)), alpha=P.get("noise", 0.5), optimizer=None, normalize_y=True)
        elif fam == "pcr":                                            # principal-component (SVD) regression
            from sklearn.decomposition import PCA; from sklearn.linear_model import Ridge; from sklearn.pipeline import make_pipeline
            m = make_pipeline(PCA(n_components=min(int(P.get("k", 12)), d), random_state=seed), Ridge(alpha=P.get("alpha", 10.0)))
        else:
            from sklearn.cross_decomposition import PLSRegression; m = PLSRegression(n_components=min(int(P.get("k", 6)), d), scale=False)
        return np.ravel(m.fit(Xs, ytr).predict(Vs))
    if fam == "stack":
        import lightgbm as lgb
        from sklearn.ensemble import StackingRegressor, HistGradientBoostingRegressor as H
        from sklearn.linear_model import Ridge; from sklearn.neighbors import KNeighborsRegressor as KN
        from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
        est = [("lgbm", lgb.LGBMRegressor(objective="l1", n_estimators=200, learning_rate=0.05, num_leaves=4, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=1)),
               ("hgb", H(loss="absolute_error", max_iter=150, learning_rate=0.05, max_leaf_nodes=6, early_stopping=False, random_state=seed)),
               ("ridge", make_pipeline(StandardScaler(), Ridge(alpha=300.0))), ("knn", make_pipeline(StandardScaler(), KN(n_neighbors=20, weights="distance")))]
        m = StackingRegressor(est, final_estimator=Ridge(alpha=P.get("final", 10.0)), cv=5, passthrough=bool(P.get("passthrough", False)))
        return m.fit(Xtr, ytr).predict(Xva)
    if fam == "knn":
        from sklearn.neighbors import KNeighborsRegressor
        Xs, Vs = _scale(Xtr, Xva)
        if int(P.get("pca", 0)) > 0:                                  # SVD of the features first, then neighbours in the low-rank space
            from sklearn.decomposition import PCA
            pc = PCA(n_components=min(int(P["pca"]), Xs.shape[1]), random_state=seed).fit(Xs); Xs, Vs = pc.transform(Xs), pc.transform(Vs); sel = np.arange(Xs.shape[1])
        else:
            cc = np.nan_to_num(np.array([abs(np.corrcoef(Xs[:, j], ytr)[0, 1]) if Xs[:, j].std() > 1e-9 else 0.0 for j in range(Xs.shape[1])]))
            sel = np.argsort(-cc)[:max(1, min(int(P.get("nf", 16)), Xs.shape[1]))]
        m = KNeighborsRegressor(n_neighbors=min(int(P.get("k", 15)), len(ytr)), weights=P.get("w", "distance"), p=int(P.get("p", 2)), n_jobs=1)
        return m.fit(Xs[:, sel], ytr).predict(Vs[:, sel])
    if fam in ("ridge", "enet"):
        from sklearn.linear_model import Ridge, ElasticNet
        Xs, Vs = _scale(Xtr, Xva)
        m = Ridge(alpha=P.get("alpha", 300.0)) if fam == "ridge" else ElasticNet(alpha=P.get("alpha", 0.05), l1_ratio=P.get("l1r", 0.3), max_iter=5000, random_state=seed)
        return m.fit(Xs, ytr).predict(Vs)
    if fam in ("rf", "et"):
        from sklearn.ensemble import RandomForestRegressor as RF, ExtraTreesRegressor as ET
        M = RF if fam == "rf" else ET
        m = M(n_estimators=P.get("n", 300), max_depth=P.get("depth", 8), min_samples_leaf=P.get("min_leaf", 8), max_features=P.get("mf", 0.5),
              random_state=seed, n_jobs=1)
        return m.fit(Xtr, ytr).predict(Xva)
    return np.clip(_nn(cfg, *_scale(Xtr, Xva), ytr, seed, rtr, rva, device), 0, 30)


def _nn(cfg, Xs, Vs, ytr, seed, rtr, rva, device):
    import torch, torch.nn as nn
    fam, P = cfg["fam"], cfg.get("params", {})
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    d_in, H, drop = Xs.shape[1], P.get("hidden", 64), P.get("dropout", 0.1)
    ym, ys = float(ytr.mean()), float(ytr.std() + 1e-6)
    X = torch.tensor(Xs, dtype=torch.float32, device=dev); V = torch.tensor(Vs, dtype=torch.float32, device=dev)
    y = torch.tensor((ytr - ym) / ys, dtype=torch.float32, device=dev)

    class Res(nn.Module):
        def __init__(s):
            super().__init__(); s.n = nn.LayerNorm(H); s.f = nn.Sequential(nn.Linear(H, H * 2), nn.GELU(), nn.Dropout(drop), nn.Linear(H * 2, H))
        def forward(s, x): return x + s.f(s.n(x))

    class FT(nn.Module):
        def __init__(s, d=P.get("d", 32), L=P.get("layers", 2)):
            super().__init__(); s.W = nn.Parameter(torch.randn(d_in, d) * 0.1); s.b = nn.Parameter(torch.zeros(d_in, d)); s.cls = nn.Parameter(torch.zeros(1, 1, d))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, d * 2, drop, batch_first=True), L); s.out = nn.Linear(d, 1)
        def forward(s, x):
            t = x.unsqueeze(-1) * s.W + s.b; t = torch.cat([s.cls.expand(len(x), -1, -1), t], 1)
            return s.out(s.enc(t)[:, 0]).squeeze(-1)

    class RaceTF(nn.Module):
        def __init__(s, d=P.get("d", 64), L=P.get("layers", 2)):
            super().__init__(); s.emb = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
            s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, d * 2, drop, batch_first=True), L); s.out = nn.Linear(d, 1)
        def forward(s, x, mask):                       # x: (races, 24, d_in), mask True = padding
            return s.out(s.enc(s.emb(x), src_key_padding_mask=mask)).squeeze(-1)

    if fam == "mlp":
        net = nn.Sequential(nn.Linear(d_in, H), nn.GELU(), nn.Dropout(drop), nn.Linear(H, H // 2), nn.GELU(), nn.Linear(H // 2, 1))
    elif fam == "resnet":
        net = nn.Sequential(nn.Linear(d_in, H), *[Res() for _ in range(P.get("layers", 2))], nn.LayerNorm(H), nn.Linear(H, 1))
    elif fam == "ft":
        net = FT()
    else:
        net = RaceTF()
    net = net.to(dev)
    E, lr, wd = P.get("epochs", 60), P.get("lr", 2e-3), P.get("wd", 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=E * 1000) if False else None
    rng = np.random.default_rng(seed)

    def race_batches(R, n_max=24):
        idx = {r: np.where(R == r)[0] for r in np.unique(R)}
        return idx

    if fam == "racetf":
        itr = race_batches(rtr); rl = list(itr)
        def pad(rows_list, Xsrc):
            B = len(rows_list); xb = torch.zeros(B, 24, d_in, device=dev); mk = torch.ones(B, 24, dtype=torch.bool, device=dev)
            for i, ix in enumerate(rows_list): xb[i, :len(ix)] = Xsrc[ix]; mk[i, :len(ix)] = False
            return xb, mk
        for ep in range(E):
            net.train(); rng.shuffle(rl)
            for b in range(0, len(rl), 16):
                rows = [itr[r] for r in rl[b:b + 16]]; xb, mk = pad(rows, X)
                yb = torch.zeros(len(rows), 24, device=dev)
                for i, ix in enumerate(rows): yb[i, :len(ix)] = y[ix]
                out = net(xb, mk); loss = (torch.abs(out - yb) * (~mk)).sum() / (~mk).sum()
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval(); iva = race_batches(rva); pred = np.zeros(len(Vs))
        with torch.no_grad():
            for r, ix in iva.items():
                xb, mk = pad([ix], V); pred[ix] = net(xb, mk)[0, :len(ix)].cpu().numpy()
        return pred * ys + ym
    bs = P.get("batch", 128)
    for ep in range(E):
        net.train(); perm = torch.tensor(rng.permutation(len(X)), device=dev)
        for b in range(0, len(X), bs):
            ix = perm[b:b + bs]; out = net(X[ix]).squeeze(-1) if fam != "ft" else net(X[ix])
            loss = torch.abs(out - y[ix]).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        out = (net(V).squeeze(-1) if fam != "ft" else net(V)).cpu().numpy()
    return out * ys + ym


def _fm(P, Xtr, ytr, Xva, seed):
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    ids_tr, ids_va = Xtr[:, -3:].astype(int), Xva[:, -3:].astype(int)
    Ntr, Nva = _scale(*_impute(Xtr[:, :-3], Xva[:, :-3]))
    sizes = [int(max(ids_tr[:, j].max(), ids_va[:, j].max())) + 1 for j in range(3)]
    k, deep, nf = int(P.get("k", 8)), int(P.get("deep", 0)), Ntr.shape[1]
    ym, ys = float(ytr.mean()), float(ytr.std() + 1e-6)

    class FM(nn.Module):
        def __init__(s):
            super().__init__()
            s.lin = nn.Linear(nf, 1); s.V = nn.Parameter(torch.randn(nf, k) * 0.05)
            s.el = nn.ModuleList([nn.Embedding(z, 1) for z in sizes]); s.ev = nn.ModuleList([nn.Embedding(z, k) for z in sizes])
            for e in s.el: nn.init.zeros_(e.weight)
            for e in s.ev: nn.init.normal_(e.weight, 0, 0.05)
            s.mlp = nn.Sequential(nn.Linear(3 * k + nf, deep), nn.GELU(), nn.Linear(deep, 1)) if deep else None
        def forward(s, x, ids):
            vec = [s.ev[j](ids[:, j]) for j in range(3)]
            tot = x @ s.V + sum(vec); sq = (x ** 2) @ (s.V ** 2) + sum(v ** 2 for v in vec)
            out = s.lin(x).squeeze(-1) + sum(s.el[j](ids[:, j]).squeeze(-1) for j in range(3)) + 0.5 * (tot ** 2 - sq).sum(1)
            if s.mlp is not None: out = out + s.mlp(torch.cat(vec + [x], 1)).squeeze(-1)
            return out

    net = FM(); emb = [p for n, p in net.named_parameters() if n.startswith(("el", "ev"))]; rest = [p for n, p in net.named_parameters() if not n.startswith(("el", "ev"))]
    lr = P.get("lr", 3e-3)
    opt = torch.optim.AdamW([{"params": emb, "weight_decay": P.get("ewd", 1e-2)}, {"params": rest, "weight_decay": P.get("wd", 1e-4)}], lr=lr)
    X = torch.tensor(Ntr, dtype=torch.float32); V = torch.tensor(Nva, dtype=torch.float32)
    I, IV = torch.tensor(ids_tr), torch.tensor(ids_va); y = torch.tensor((ytr - ym) / ys, dtype=torch.float32)
    huber = P.get("loss", "l1") == "huber"; bs = int(P.get("batch", 256))
    for ep in range(int(P.get("epochs", 40))):
        net.train(); perm = torch.tensor(rng.permutation(len(X)))
        for b in range(0, len(X), bs):
            ix = perm[b:b + bs]; d = net(X[ix], I[ix]) - y[ix]
            loss = torch.nn.functional.huber_loss(d, torch.zeros_like(d), delta=1.0) if huber else d.abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): out = net(V, IV).numpy()
    return np.clip(out * ys + ym, 1, 25)
