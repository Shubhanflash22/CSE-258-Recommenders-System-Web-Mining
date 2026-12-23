"""LSTM over each driver's previous races (imported by 06_model_sweep.py). Not run directly. Needs PyTorch.

For every driver-race row the network sees
  * a sequence: the driver's previous L races (any season back to 2000), oldest first, 7 numbers per race
    (finish, grid, qualifying - all divided by field size - plus DNF, crash, mechanical flags, team mean finish)
  * the same static pre-race features the other models use (standardised)
Only races strictly before the target race enter the sequence, so there is no leakage.
Loss is L1 (the metric we report); 3 seeds are averaged.
"""
import numpy as np, pandas as pd
import torch, torch.nn as nn
from config import SEED
from feature_lib import FEATURES

L = 10
N_SEQ = 7


def build_sequences(base, feats):
    """Returns X_seq with shape (len(feats), L, N_SEQ) aligned to feats' row order."""
    b = base.sort_values(["ord", "driver_id"]).reset_index(drop=True)
    n = b.groupby("race_id").driver_id.transform("size").values.astype(float)
    team_mean = b.groupby(["ord", "team_key"]).pos.transform("mean").values
    step = np.column_stack([b.pos.values / n, b.grid.values / n, b.quali_filled.values / n, b.dnf.values, b.crash.values,
                            b.mech.values, team_mean / n])
    step = np.nan_to_num(step, nan=0.0)
    per = {d: (g.ord.values, step[g.index.values]) for d, g in b.groupby("driver_id")}
    X = np.zeros((len(feats), L, N_SEQ), dtype=np.float32)
    for i, (d, o) in enumerate(zip(feats.driver_id.values, feats.ord.values)):
        ords, S = per[d]
        j = np.searchsorted(ords, o, side="left")           # strictly earlier races only
        take = S[max(0, j - L):j]
        if len(take): X[i, L - len(take):] = take            # left-pad with zeros
    return X


class Net(nn.Module):
    def __init__(self, n_static, hid, drop):
        super().__init__()
        self.lstm = nn.LSTM(N_SEQ, hid, batch_first=True)
        self.stat = nn.Sequential(nn.Linear(n_static, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(hid + 32, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(self, xs, xt):
        _, (h, _) = self.lstm(xs)
        return self.head(torch.cat([h[-1], self.stat(xt)], 1)).squeeze(1)


class LSTMModel:
    def __init__(self, hp, seeds=3, features=FEATURES):
        self.hp, self.seeds, self.features, self.nets = hp, seeds, features, []

    def fit(self, feats, X_seq, idx):
        torch.set_num_threads(2)
        d = feats.loc[idx]
        self.mu, self.sd = d[self.features].mean(), d[self.features].std().replace(0, 1)
        xt = torch.tensor(((d[self.features] - self.mu) / self.sd).values, dtype=torch.float32)
        xs = torch.tensor(X_seq[idx], dtype=torch.float32)
        y = torch.tensor(((d.y_pos.values - 10.0) / 6.0), dtype=torch.float32)
        self.nets = []
        for s in range(self.seeds):
            torch.manual_seed(SEED + s)
            net = Net(len(self.features), self.hp["hid"], self.hp["drop"])
            opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-4)
            for ep in range(self.hp["epochs"]):
                net.train(); perm = torch.randperm(len(y))
                for k in range(0, len(y), 64):
                    b = perm[k:k + 64]
                    opt.zero_grad(); loss = (net(xs[b], xt[b]) - y[b]).abs().mean(); loss.backward(); opt.step()
            self.nets.append(net.eval())
        return self

    def predict(self, feats, X_seq, idx):
        d = feats.loc[idx]
        xt = torch.tensor(((d[self.features] - self.mu) / self.sd).values, dtype=torch.float32)
        xs = torch.tensor(X_seq[idx], dtype=torch.float32)
        with torch.no_grad():
            p = np.mean([n(xs, xt).numpy() for n in self.nets], axis=0)
        return p * 6.0 + 10.0

LSTM_GRID = [dict(hid=h, drop=0.1, epochs=e) for h in (16, 32) for e in (25, 40)]
