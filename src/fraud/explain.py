"""Why did the model flag this? Global and per-transaction explanations.

SHAP (TreeExplainer) is used for LightGBM / XGBoost / CatBoost when the shap package is installed.
Otherwise: permutation importance globally, and per-transaction "ablation": replace each feature with
its typical value and measure how much the fraud probability moves. Ablation works for any model and
is cheap enough to run inside the API on every request.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.config import RANDOM_STATE

SHAP_ENGINES = ("lightgbm", "xgboost", "catboost")


def _shap_explainer(model):
    import shap

    return shap.TreeExplainer(model.model_)


def global_importance(model, X: pd.DataFrame, y, n: int = 4000) -> tuple[pd.Series, str]:
    Xs = X.sample(min(n, len(X)), random_state=RANDOM_STATE)
    ys = pd.Series(np.asarray(y), index=X.index).loc[Xs.index].to_numpy()
    if model.engine in SHAP_ENGINES:
        try:
            sv = _shap_explainer(model).shap_values(Xs)
            sv = sv[1] if isinstance(sv, list) else sv
            return pd.Series(np.abs(sv).mean(axis=0), index=Xs.columns).sort_values(ascending=False), "mean_abs_shap"
        except Exception:  # shap missing or version mismatch: fall back below
            pass
    return permutation_importance(model, Xs, ys), "permutation_pr_auc"


def permutation_importance(model, X: pd.DataFrame, y, n_repeats: int = 3) -> pd.Series:
    """Drop in PR-AUC when one feature's values are shuffled (works with any model)."""
    from sklearn.metrics import average_precision_score

    rng = np.random.default_rng(RANDOM_STATE)
    base = average_precision_score(y, model.predict_proba(X))
    drops = {}
    for c in X.columns:
        scores = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[c] = rng.permutation(Xp[c].to_numpy())
            scores.append(base - average_precision_score(y, model.predict_proba(Xp)))
        drops[c] = float(np.mean(scores))
    return pd.Series(drops).sort_values(ascending=False)


def ablation_contributions(model, row: pd.DataFrame, reference: pd.Series, calibrate=None) -> pd.DataFrame:
    """For one row: change in P(fraud) when each feature is reset to its reference (median) value.

    Positive contribution = this feature's actual value pushed the probability up.
    """
    base = model.predict_proba(row)
    k = len(row.columns)
    arr = np.repeat(row.to_numpy(dtype="float64"), k, axis=0)
    arr[np.arange(k), np.arange(k)] = reference.reindex(row.columns).to_numpy(dtype="float64")
    variants = pd.DataFrame(arr, columns=row.columns)
    p = model.predict_proba(variants)
    if calibrate is not None:
        base, p = calibrate(base), calibrate(p)
    return pd.DataFrame({"feature": row.columns, "value": row.iloc[0].to_numpy(),
                         "contribution": base[0] - p}).sort_values("contribution", key=np.abs, ascending=False)


def local_explanation(model, row: pd.DataFrame, reference: pd.Series, calibrate=None, top: int = 6) -> list[dict]:
    if model.engine in SHAP_ENGINES:
        try:
            sv = _shap_explainer(model).shap_values(row)
            sv = (sv[1] if isinstance(sv, list) else sv)[0]
            d = pd.DataFrame({"feature": row.columns, "value": row.iloc[0].to_numpy(), "contribution": sv})
            d = d.sort_values("contribution", key=np.abs, ascending=False).head(top)
            unit = "log_odds"
        except Exception:
            d, unit = ablation_contributions(model, row, reference, calibrate).head(top), "probability"
    else:
        d, unit = ablation_contributions(model, row, reference, calibrate).head(top), "probability"
    return [{"feature": r.feature, "value": None if pd.isna(r.value) else float(r.value),
             "contribution": round(float(r.contribution), 5), "unit": unit} for r in d.itertuples()]
