"""Model helpers (imported by 05, 06 and 08). Not run directly.

Position models are wrapped so that predict(df) always returns a position-scale number (lower = better finish).
Every family gets a small hyper-parameter grid that is searched on VALIDATION (2024) only.
"""
import itertools
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import (GradientBoostingRegressor, GradientBoostingClassifier,
                              RandomForestRegressor, ExtraTreesRegressor)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from catboost import CatBoostRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import log_loss
import xgboost as xgb
import lightgbm as lgb
from config import SEED
from feature_lib import FEATURES
from eval_lib import auc, _hit_rate


def train_rows(feats, splits):
    """Rows of the given splits, excluding the first 2014 rounds that have almost no car history yet."""
    return feats[feats.split.isin(splits) & ~feats.warmup]


def rows_before(feats, year):
    """Rolling-origin training rows: every model-era season before `year` (first 2014 rounds excluded)."""
    return feats[(feats.season < year) & ~feats.warmup]


def fin_mae(pred, d):
    """Headline score: MAE on finishers only (a retired driver is shown as DNF and not scored)."""
    f = d.finished.values
    return float(np.abs(np.asarray(pred)[f] - d.y_pos.values[f]).mean())


def rank_within_race(d, col):
    """Turn continuous predictions into a 1..N ordering per race (actual finishing orders are permutations)."""
    return d.groupby("race_id")[col].rank(method="first")


# ---------------------------------------------------------------- position regressors
class BiasModel:
    """Recommender-style baseline: finish = global mean + driver bias + team bias + circuit bias (+ a grid term),
    fit as ridge on one-hot IDs. Same idea as mu + b_user + b_item from the course."""
    def __init__(self, alpha):
        self.alpha = alpha
    def fit(self, tr):
        ct = ColumnTransformer([("ids", OneHotEncoder(handle_unknown="ignore"), ["driver_id", "team_key", "circuit_id"]),
                                ("num", StandardScaler(), ["grid"])])
        self.m = make_pipeline(ct, Ridge(alpha=self.alpha)).fit(tr[["driver_id", "team_key", "circuit_id", "grid"]], tr.y_pos)
        return self
    def predict(self, df):
        return self.m.predict(df[["driver_id", "team_key", "circuit_id", "grid"]])


class Wrap:
    """predict(df) -> position-scale predictions."""
    def __init__(self, models, features, ranker=False):
        self.models, self.features, self.ranker = models, features, ranker
    def predict(self, df):
        X = df[self.features]
        if self.ranker:                                   # score -> position inside each race
            s = pd.Series(self.models[0].predict(X), index=df.index)
            return s.groupby(df.race_id).rank(ascending=False, method="first").values
        return np.mean([m.predict(X) for m in self.models], axis=0)


def _fit(name, tr, hp, features, seed):
    X, y = tr[features], tr.y_pos
    rho = hp.get("rho", 1.0) if isinstance(hp, dict) else 1.0           # recency weight: a season t years older counts rho ** t
    sw = (rho ** (tr.season.max() - tr.season)).values if rho != 1.0 else None
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=hp["alpha"])).fit(X, y)
    if name == "gbm":
        return GradientBoostingRegressor(n_estimators=hp["n"], max_depth=hp["depth"], learning_rate=0.05, loss=hp["loss"],
                                         subsample=0.8, random_state=seed).fit(X, y, sample_weight=sw)
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=hp["leaf"], max_features=hp["mf"], n_jobs=2,
                                     random_state=seed).fit(X, y, sample_weight=sw)
    if name == "xgb":
        return xgb.XGBRegressor(n_estimators=hp["n"], max_depth=hp["depth"], learning_rate=0.03, objective=hp["obj"],
                                subsample=0.8, colsample_bytree=0.8, min_child_weight=5, n_jobs=2, random_state=seed,
                                verbosity=0).fit(X, y, sample_weight=sw)
    if name == "lgbm":
        return lgb.LGBMRegressor(n_estimators=hp["n"], num_leaves=hp["leaves"], learning_rate=0.03, objective=hp["obj"],
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30, n_jobs=2,
                                 random_state=seed, verbose=-1).fit(X, y, sample_weight=sw)
    if name == "extratrees":
        return ExtraTreesRegressor(n_estimators=300, min_samples_leaf=hp["leaf"], max_features=hp["mf"], n_jobs=2,
                                   random_state=seed).fit(X, y)
    if name == "catboost":
        return CatBoostRegressor(iterations=hp["n"], depth=hp["depth"], learning_rate=0.05, loss_function="MAE",
                                 verbose=0, thread_count=2, random_seed=seed, allow_writing_files=False).fit(X, y, sample_weight=sw)
    if name == "mlp":
        return make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=hp["hidden"], alpha=hp["alpha"], early_stopping=True,
                                                            validation_fraction=0.15, n_iter_no_change=20, max_iter=600,
                                                            random_state=seed)).fit(X, y)
    raise ValueError(name)


def fit_position(name, tr, hp, features=FEATURES, seed=SEED):
    if name == "bias":
        return BiasModel(hp["alpha"]).fit(tr)
    if name == "lambdarank":
        grp = tr.groupby("race_id", sort=False).size().values           # tr is sorted by race, so groups are contiguous
        n_race = tr.groupby("race_id").y_pos.transform("max").values
        rel = (n_race - tr.y_pos.values).astype(int)                    # best finisher gets the highest relevance
        m = lgb.LGBMRanker(objective="lambdarank", n_estimators=hp["n"], num_leaves=hp["leaves"], learning_rate=0.03,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, min_child_samples=30,
                           label_gain=list(range(0, 40)), n_jobs=2, random_state=seed, verbose=-1)
        m.fit(tr[features], rel, group=grp)
        return Wrap([m], features, ranker=True)
    n_seeds = 3 if name == "mlp" else 1                                  # small nets are noisy: average 3 seeds
    return Wrap([_fit(name, tr, hp, features, seed + s) for s in range(n_seeds)], features)


def grid(**kw):
    return [dict(zip(kw, v)) for v in itertools.product(*kw.values())]

POSITION_FAMILIES = {
    "bias":       grid(alpha=[1, 10, 100]),
    "ridge":      grid(alpha=[1, 10, 100, 300]),
    "gbm":        grid(depth=[2, 3], n=[100, 300], loss=["absolute_error"]),
    "rf":         grid(leaf=[10, 30], mf=[0.3, 0.6]),
    "extratrees": grid(leaf=[10, 30], mf=[0.3, 0.6]),
    "xgb":        grid(depth=[2, 3, 4], n=[200, 500], obj=["reg:absoluteerror"]),
    "lgbm":       grid(leaves=[4, 8, 16], n=[200, 500], obj=["l1"]),
    "catboost":   grid(depth=[3, 5], n=[300, 600]),
    "mlp":        grid(hidden=[(32,), (64, 32)], alpha=[0.1, 1.0]),
    "lambdarank": grid(leaves=[4, 8], n=[200, 500]),
}
LABELS = {"bias": "Bias model (driver+team+circuit)", "extratrees": "Extra trees", "catboost": "CatBoost","ridge": "Ridge", "gbm": "Gradient boosting (sklearn)", "rf": "Random forest", "xgb": "XGBoost",
          "lgbm": "LightGBM", "mlp": "MLP (sklearn)", "lambdarank": "LambdaRank (LightGBM)", "lstm": "LSTM (PyTorch)"}


# ---------------------------------------------------------------- classifiers (podium, top 10, DNF)
def fit_logit(tr, y_col, features=FEATURES, C=0.1):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(tr[features], tr[y_col])


def fit_classifier(name, tr, y_col, hp, features=FEATURES, seed=SEED):
    X, y = tr[features], tr[y_col]
    if name == "logit":
        return fit_logit(tr, y_col, features, hp["C"])
    if name == "gbm":
        return GradientBoostingClassifier(n_estimators=hp["n"], max_depth=hp["depth"], learning_rate=0.05, subsample=0.8,
                                          random_state=seed).fit(X, y)
    if name == "lgbm":
        return lgb.LGBMClassifier(n_estimators=hp["n"], num_leaves=hp["leaves"], learning_rate=0.03, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, min_child_samples=40, n_jobs=2,
                                  random_state=seed, verbose=-1).fit(X, y)
    if name == "xgb":
        return xgb.XGBClassifier(n_estimators=hp["n"], max_depth=hp["depth"], learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=5, n_jobs=2, random_state=seed,
                                 verbosity=0).fit(X, y)
    raise ValueError(name)

CLASSIFIER_FAMILIES = {
    "logit": grid(C=[0.003, 0.01, 0.03, 0.1, 0.3, 1.0]),
    "gbm":   grid(depth=[2, 3], n=[100, 200]),
    "lgbm":  grid(leaves=[4, 8], n=[100, 300]),
    "xgb":   grid(depth=[2, 3], n=[100, 300]),
}


def binary_metrics(d, p_col, y_col, k):
    """AUC, top-k hit rate (precision = recall for equal-size sets) and log loss for a predicted probability."""
    tmp = d.assign(_neg=-d[p_col])
    return {"auc": auc(d[y_col], d[p_col]),
            "hit_rate_topk": _hit_rate(tmp, "_neg", y_col, k),
            "log_loss": log_loss(d[y_col], d[p_col].clip(1e-6, 1 - 1e-6))}


# ---- kept for the ablations in 07_ablation.py ----
def fit_ridge(tr, features=FEATURES, alpha=10.0):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(tr[features], tr.y_pos)
