"""Model zoo with one interface, imbalance strategies, and hyperparameter tuning.

Engines: logistic (baseline) and sklearn HistGradientBoosting always work; LightGBM, XGBoost and
CatBoost are used when installed (pip install -e ".[ml]").
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraud.config import RANDOM_STATE

ENGINES = ["logistic", "hist_gb", "lightgbm", "xgboost", "catboost"]
IMBALANCE = ["none", "weights", "undersample"]


def available_engines() -> list[str]:
    ok = ["logistic", "hist_gb"]
    for name in ("lightgbm", "xgboost", "catboost"):
        try:
            __import__(name)
            ok.append(name)
        except (ImportError, OSError):  # OSError: LightGBM without libomp on macOS
            pass
    return ok


# ---------------------------------------------------------------- metrics
def recall_at_precision(y, p, precision: float = 0.5) -> float:
    order = np.argsort(-p)
    ys = np.asarray(y)[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    ok = prec >= precision
    return float(tp[ok].max() / ys.sum()) if ok.any() and ys.sum() else 0.0


def evaluate(y, p) -> dict:
    y = np.asarray(y)
    return {
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if 0 < y.mean() < 1 else None,
        "recall_at_p50": round(recall_at_precision(y, p, 0.5), 4),
        "brier": round(float(brier_score_loss(y, np.clip(p, 0, 1))), 5),
    }


# ---------------------------------------------------------------- the model wrapper
class Model:
    """fit(X, y, X_val, y_val) / predict_proba(X) -> P(fraud), for any engine and imbalance strategy."""

    def __init__(self, engine: str = "hist_gb", params: dict | None = None, imbalance: str = "weights",
                 onehot_cols: list[str] | None = None, undersample_ratio: float = 5.0):
        self.engine, self.params, self.imbalance = engine, dict(params or {}), imbalance
        self.onehot_cols = list(onehot_cols or [])
        self.undersample_ratio = undersample_ratio

    # --- imbalance
    def _resample(self, X, y):
        if self.imbalance != "undersample":
            return X, y
        rng = np.random.default_rng(RANDOM_STATE)
        pos = np.flatnonzero(y == 1)
        neg = np.flatnonzero(y == 0)
        keep_neg = rng.choice(neg, min(len(neg), int(len(pos) * self.undersample_ratio)), replace=False)
        idx = np.sort(np.concatenate([pos, keep_neg]))
        return X.iloc[idx], y[idx]

    def _pos_weight(self, y) -> float:
        return float((y == 0).sum() / max((y == 1).sum(), 1)) if self.imbalance == "weights" else 1.0

    # --- fit
    def fit(self, X: pd.DataFrame, y, X_val: pd.DataFrame | None = None, y_val=None) -> Model:
        y = np.asarray(y).astype(int)
        X, y = self._resample(X, y)
        w = self._pos_weight(y)
        sw = np.where(y == 1, w, 1.0)
        p, t0 = self.params, time.time()
        e = self.engine
        if e == "logistic":
            self.model_ = self._logistic(X, p).fit(X, y, clf__sample_weight=sw)
        elif e == "hist_gb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            self.model_ = HistGradientBoostingClassifier(
                learning_rate=p.get("learning_rate", 0.06), max_leaf_nodes=p.get("max_leaf_nodes", 31),
                min_samples_leaf=p.get("min_samples_leaf", 50), l2_regularization=p.get("l2_regularization", 1.0),
                max_features=p.get("max_features", 0.8), max_iter=1500, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=80, scoring="loss",
                random_state=RANDOM_STATE).fit(X, y, sample_weight=sw)
        elif e == "lightgbm":
            import lightgbm as lgb

            self.model_ = lgb.LGBMClassifier(
                n_estimators=4000, learning_rate=p.get("learning_rate", 0.05), num_leaves=p.get("num_leaves", 63),
                min_child_samples=p.get("min_child_samples", 100), subsample=p.get("subsample", 0.8),
                subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 0.6),
                reg_lambda=p.get("reg_lambda", 1.0), scale_pos_weight=w, random_state=RANDOM_STATE, verbose=-1)
            kw = {}
            if X_val is not None:
                kw = {"eval_set": [(X_val, np.asarray(y_val))], "eval_metric": "average_precision",
                      "callbacks": [lgb.early_stopping(150, verbose=False)]}
            self.model_.fit(X, y, **kw)
        elif e == "xgboost":
            import xgboost as xgb

            self.model_ = xgb.XGBClassifier(
                n_estimators=4000, learning_rate=p.get("learning_rate", 0.05), max_depth=p.get("max_depth", 8),
                min_child_weight=p.get("min_child_weight", 5), subsample=p.get("subsample", 0.8),
                colsample_bytree=p.get("colsample_bytree", 0.6), reg_lambda=p.get("reg_lambda", 1.0),
                scale_pos_weight=w, tree_method="hist", eval_metric="aucpr", random_state=RANDOM_STATE,
                early_stopping_rounds=150 if X_val is not None else None, n_jobs=-1)
            kw = {"eval_set": [(X_val, np.asarray(y_val))], "verbose": False} if X_val is not None else {}
            self.model_.fit(X, y, **kw)
        elif e == "catboost":
            from catboost import CatBoostClassifier

            self.model_ = CatBoostClassifier(
                iterations=4000, learning_rate=p.get("learning_rate", 0.06), depth=p.get("depth", 7),
                l2_leaf_reg=p.get("l2_leaf_reg", 3.0), scale_pos_weight=w, eval_metric="PRAUC",
                random_seed=RANDOM_STATE, verbose=0, od_type="Iter", od_wait=150, allow_writing_files=False)
            kw = {"eval_set": (X_val, np.asarray(y_val)), "use_best_model": True} if X_val is not None else {}
            self.model_.fit(X, y, **kw)
        else:
            raise ValueError(f"unknown engine {e}")
        self.fit_seconds_ = round(time.time() - t0, 1)
        self.feature_names_ = list(X.columns)
        return self

    def _logistic(self, X, p):
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

        cats = [c for c in self.onehot_cols if c in X]
        nums = [c for c in X.columns if c not in cats]
        pre = ColumnTransformer([
            ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True,
                                                       keep_empty_features=True)),
                              ("scale", QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                                            subsample=100_000, random_state=RANDOM_STATE))]), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cats),
        ])
        clf = LogisticRegression(C=p.get("C", 0.1), max_iter=2000)
        return Pipeline([("pre", pre), ("clf", clf)])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.feature_names_]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return self.model_.predict_proba(X)[:, 1]

    @property
    def is_tree(self) -> bool:
        return self.engine in ("lightgbm", "xgboost", "catboost", "hist_gb")


# ---------------------------------------------------------------- tuning
class _RandomTrial:
    """Mimics the bits of optuna.Trial used below, for when Optuna isn't installed."""

    def __init__(self, rng):
        self.rng = rng

    def suggest_float(self, name, lo, hi, log=False):
        return float(np.exp(self.rng.uniform(np.log(lo), np.log(hi)))) if log else float(self.rng.uniform(lo, hi))

    def suggest_int(self, name, lo, hi, log=False):
        return int(round(self.suggest_float(name, lo, hi, log)))


def search_space(engine: str, t) -> dict:
    if engine == "lightgbm":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "num_leaves": t.suggest_int("num_leaves", 15, 255, log=True),
                "min_child_samples": t.suggest_int("min_child_samples", 20, 400, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)}
    if engine == "xgboost":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.15, log=True),
                "max_depth": t.suggest_int("max_depth", 3, 12),
                "min_child_weight": t.suggest_float("min_child_weight", 1, 50, log=True),
                "subsample": t.suggest_float("subsample", 0.5, 1.0),
                "colsample_bytree": t.suggest_float("colsample_bytree", 0.3, 1.0),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 30, log=True)}
    if engine == "catboost":
        return {"learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "depth": t.suggest_int("depth", 4, 10),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 30, log=True)}
    if engine == "hist_gb":
        return {"learning_rate": t.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 15, 127, log=True),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 10, 300, log=True),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True),
                "max_features": t.suggest_float("max_features", 0.4, 1.0)}
    if engine == "logistic":
        return {"C": t.suggest_float("C", 1e-3, 10, log=True)}
    raise ValueError(engine)


def tune(engine: str, Xtr, ytr, Xva, yva, n_trials: int = 20, imbalance: str = "weights",
         onehot_cols=None, timeout: float | None = None) -> dict:
    """Maximize validation PR-AUC. Optuna (TPE) if installed, random search otherwise."""
    history = []

    def objective(trial):
        params = search_space(engine, trial)
        m = Model(engine, params, imbalance, onehot_cols).fit(Xtr, ytr, Xva, yva)
        score = average_precision_score(yva, m.predict_proba(Xva))
        history.append({**params, "pr_auc": round(float(score), 4)})
        return score

    try:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
        study.optimize(objective, n_trials=n_trials, timeout=timeout)
        best, method = study.best_params, "optuna_tpe"
    except ImportError:
        rng = np.random.default_rng(RANDOM_STATE)
        start, best_score, best = time.time(), -1.0, {}
        for _ in range(n_trials):
            trial = _RandomTrial(rng)
            score = objective(trial)
            if score > best_score:
                best_score, best = score, history[-1].copy()
                best.pop("pr_auc")
            if timeout and time.time() - start > timeout:
                break
        method = "random_search"
    return {"engine": engine, "method": method, "best_params": best, "trials": history}
