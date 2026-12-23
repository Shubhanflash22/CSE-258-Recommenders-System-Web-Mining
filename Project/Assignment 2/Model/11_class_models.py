"""11 - Models from the course as comparison points (rubric Section 1: "implement models from this class as baselines").

The task is read as a recommender problem: a driver is a user, a circuit is an item, the finishing position is the rating
(lower = better), and the team is a second item-like side feature. Each model below predicts a finishing position and is
scored exactly like the main model: rolling validation 2019-2024 (train on earlier seasons only), then 2025 once.

  Bias model              mu + b_driver + b_team + b_circuit + grid slot                (already in step 06, repeated here)
  Latent factors (MF)     bias terms + <p_driver, q_circuit>                            (biased matrix factorisation)
  Factorization machine   bias terms + all pairwise factor interactions of driver, team, circuit and grid slot
  kNN collaborative       a driver's result at a circuit is predicted from the results of similar drivers there
                          (cosine similarity of driver residual vectors), on top of a grid-only line
  SVD (matrix completion) low-rank fit of the driver x circuit residual matrix (iterative truncated SVD, missing cells
                          filled from the low-rank part), on top of a grid-only line

Hyper-parameters are chosen on the rolling validation mean only. Writes Output/tables/class_models.csv and the 2025
predictions of every model to Output/predictions/class_model_predictions.csv (used by the website).
Run:  python 11_class_models.py      (needs 05_tune_features.py to have run; takes about 2-4 minutes)
"""
import json, warnings
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LinearRegression
from config import *
from model_lib import rows_before, fin_mae, fit_position
warnings.filterwarnings("ignore")
torch.set_num_threads(2)

feats = pd.read_csv(FEATURE_DIR / "features_tuned.csv")
folds = {y: (rows_before(feats, y).index, feats[feats.season == y].index) for y in CV_SEASONS}
tr_all, te = rows_before(feats, 2025), feats[feats.split == "test"]


# ---------------------------------------------------------------- factorization machine (torch)
class FM(torch.nn.Module):
    """y = b + sum_f w[f, id_f] + w_g * grid + 0.5 * sum_k [ (sum_f V[f, id_f, k] + v_g,k * grid)^2 - sum of squares ].
    Index n_f is 'unseen in training' and is a zero embedding, so a new driver or circuit falls back to the biases."""
    def __init__(self, sizes, k):
        super().__init__()
        self.lin = torch.nn.ModuleList([torch.nn.Embedding(n + 1, 1, padding_idx=n) for n in sizes])
        self.emb = torch.nn.ModuleList([torch.nn.Embedding(n + 1, k, padding_idx=n) for n in sizes])
        for e in self.lin: torch.nn.init.zeros_(e.weight); e.weight.data[-1] = 0
        for e in self.emb: torch.nn.init.normal_(e.weight, std=0.1); e.weight.data[-1] = 0
        self.b = torch.nn.Parameter(torch.zeros(1)); self.wg = torch.nn.Parameter(torch.zeros(1))
        self.vg = torch.nn.Parameter(torch.randn(k) * 0.1)

    def forward(self, ids, g):
        lin = sum(e(ids[:, i]).squeeze(-1) for i, e in enumerate(self.lin))
        vs = [e(ids[:, i]) for i, e in enumerate(self.emb)] + [g[:, None] * self.vg]
        s = sum(vs); sq = sum(v * v for v in vs)
        return self.b + lin + self.wg * g + 0.5 * (s * s - sq).sum(1)


class FMModel:
    """fields: columns used as categorical ids. k: factors. reg: L2. Fit on a DataFrame, predict on a DataFrame."""
    def __init__(self, fields, k, reg, epochs=250, seeds=3, lr=0.03):
        self.fields, self.k, self.reg, self.epochs, self.seeds, self.lr = fields, k, reg, epochs, seeds, lr

    def _ids(self, df):
        cols = [df[f].map(self.maps[f]).fillna(len(self.maps[f])).astype(int).values for f in self.fields]
        return torch.tensor(np.stack(cols, 1), dtype=torch.long)

    def fit(self, tr):
        self.maps = {f: {v: i for i, v in enumerate(sorted(tr[f].unique()))} for f in self.fields}
        self.gm, self.gs = tr.grid.mean(), tr.grid.std() + 1e-9
        self.ym = tr.y_pos.mean()
        ids = self._ids(tr); g = torch.tensor(((tr.grid - self.gm) / self.gs).values, dtype=torch.float32)
        y = torch.tensor((tr.y_pos - self.ym).values, dtype=torch.float32)
        self.nets = []
        for s in range(self.seeds):
            torch.manual_seed(SEED + s)
            net = FM([len(self.maps[f]) for f in self.fields], self.k)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.reg)
            for _ in range(self.epochs):
                opt.zero_grad(); loss = torch.nn.functional.mse_loss(net(ids, g), y); loss.backward(); opt.step()
            self.nets.append(net.eval())
        return self

    def predict(self, df):
        ids = self._ids(df); g = torch.tensor(((df.grid - self.gm) / self.gs).values, dtype=torch.float32)
        with torch.no_grad():
            return np.mean([n(ids, g).numpy() for n in self.nets], axis=0) + self.ym


# ---------------------------------------------------------------- kNN collaborative filtering
class KNNModel:
    """Residual of a grid-only line, averaged over the k most similar drivers who raced at the same circuit."""
    def __init__(self, k, lam):
        self.k, self.lam = k, lam

    def fit(self, tr):
        self.line = LinearRegression().fit(tr[["grid"]], tr.y_pos)
        r = tr.y_pos - self.line.predict(tr[["grid"]])
        M = r.groupby([tr.driver_id, tr.circuit_id]).mean().unstack()               # driver x circuit residual matrix
        self.M = M
        A = M.fillna(0).values; nrm = np.linalg.norm(A, axis=1, keepdims=True) + 1e-9
        S = (A / nrm) @ (A / nrm).T; np.fill_diagonal(S, 0)                         # cosine similarity between drivers
        self.S = pd.DataFrame(S, index=M.index, columns=M.index)
        return self

    def predict(self, df):
        base = self.line.predict(df[["grid"]]); adj = np.zeros(len(df))
        for i, (d, c) in enumerate(zip(df.driver_id.values, df.circuit_id.values)):
            if d not in self.S.index or c not in self.M.columns: continue
            col = self.M[c].dropna()
            sims = self.S.loc[d, col.index.intersection(self.S.index)]
            sims = sims[sims > 0].nlargest(self.k)
            if len(sims): adj[i] = (sims * col[sims.index]).sum() / (sims.sum() + self.lam)
        return base + adj


# ---------------------------------------------------------------- truncated SVD matrix completion
class SVDModel:
    """Residual of a grid-only line, completed with a rank-k truncated SVD of the driver x circuit residual matrix."""
    def __init__(self, k, iters=40):
        self.k, self.iters = k, iters

    def fit(self, tr):
        self.line = LinearRegression().fit(tr[["grid"]], tr.y_pos)
        r = tr.y_pos - self.line.predict(tr[["grid"]])
        M = r.groupby([tr.driver_id, tr.circuit_id]).mean().unstack()
        obs = M.notna().values; A = M.fillna(0).values; Z = A.copy()
        for _ in range(self.iters):                                                  # fill missing cells from the low-rank part
            U, s, Vt = np.linalg.svd(Z, full_matrices=False)
            L = (U[:, :self.k] * s[:self.k]) @ Vt[:self.k]
            Z = np.where(obs, A, L)
        self.L = pd.DataFrame(L, index=M.index, columns=M.columns)
        return self

    def predict(self, df):
        base = self.line.predict(df[["grid"]]); adj = np.zeros(len(df))
        for i, (d, c) in enumerate(zip(df.driver_id.values, df.circuit_id.values)):
            if d in self.L.index and c in self.L.columns: adj[i] = self.L.at[d, c]
        return base + adj


def grid(**kw):
    import itertools
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]

FAMILIES = {
    "Bias model (driver + team + circuit)": (lambda tr, hp: fit_position("bias", tr, hp), grid(alpha=[1, 10, 100])),
    "Latent factors (driver x circuit)":    (lambda tr, hp: FMModel(["driver_id", "circuit_id"], hp["k"], hp["reg"]).fit(tr),
                                             grid(k=[2, 4], reg=[1e-4, 1e-3, 1e-2])),
    "Factorization machine":                (lambda tr, hp: FMModel(["driver_id", "team_key", "circuit_id"], hp["k"], hp["reg"]).fit(tr),
                                             grid(k=[2, 4], reg=[1e-4, 1e-3, 1e-2])),
    "kNN collaborative (driver-driver)":    (lambda tr, hp: KNNModel(hp["k"], hp["lam"]).fit(tr), grid(k=[5, 15, 40], lam=[1.0, 5.0])),
    "SVD (matrix completion)":              (lambda tr, hp: SVDModel(hp["k"]).fit(tr), grid(k=[1, 2, 3, 5])),
}

rows = [{"model": "Finish = grid", "settings": "", "cv_mae_fin": np.mean([fin_mae(feats.loc[v].grid.values, feats.loc[v]) for _, v in folds.values()]),
         **{f"mae_{y}": fin_mae(feats.loc[v].grid.values, feats.loc[v]) for y, (_, v) in folds.items()},
         "test_mae_fin": fin_mae(te.grid.values, te)}]
test_preds = {}
for name, (make, hps) in FAMILIES.items():
    best = (np.inf, None, None)
    for hp in hps:
        s = [fin_mae(make(feats.loc[tri], hp).predict(feats.loc[vai]), feats.loc[vai]) for tri, vai in folds.values()]
        if np.mean(s) < best[0]: best = (float(np.mean(s)), hp, s)
    m, hp, s = best
    p_te = make(tr_all, hp).predict(te); test = fin_mae(p_te, te); test_preds[name] = p_te
    rows.append({"model": name, "settings": json.dumps(hp), "cv_mae_fin": m, **{f"mae_{y}": v for y, v in zip(CV_SEASONS, s)}, "test_mae_fin": test})
    print(f"{name:40s} CV finisher MAE {m:.3f} | 2025 {test:.3f} | {hp}")

pd.concat([te[["race_id", "driver_id"]].reset_index(drop=True), pd.DataFrame(test_preds).round(4)], axis=1).to_csv(PRED_DIR / "class_model_predictions.csv", index=False)
res = pd.DataFrame(rows).round(4); res.to_csv(TABLE_DIR / "class_models.csv", index=False)
print("\n", res.drop(columns="settings").to_string(index=False)); print("Saved", TABLE_DIR / "class_models.csv")
