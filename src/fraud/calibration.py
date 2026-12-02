"""Turn model scores into trustworthy probabilities.

Class weights and undersampling deliberately distort predicted probabilities, so a raw score of 0.3
is not a 30% chance of fraud. The cost rule needs real probabilities, so we calibrate on the
validation split (never the training data the model saw).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6


def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p)).reshape(-1, 1)


class Calibrator:
    def __init__(self, method: str = "isotonic"):
        assert method in ("none", "isotonic", "platt")
        self.method = method

    def fit(self, p, y) -> Calibrator:
        p, y = np.asarray(p, float), np.asarray(y, int)
        if self.method == "isotonic":
            self.model_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
        elif self.method == "platt":
            self.model_ = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(p), y)
        return self

    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, float)
        if self.method == "isotonic":
            return np.clip(self.model_.predict(p), 0, 1)
        if self.method == "platt":
            return self.model_.predict_proba(_logit(p))[:, 1]
        return np.clip(p, 0, 1)


def choose_calibration(p_valid, y_valid) -> tuple[Calibrator, pd.DataFrame]:
    """Fit each method on the earlier half of validation, score on the later half, refit the winner on all of it."""
    p_valid, y_valid = np.asarray(p_valid, float), np.asarray(y_valid, int)
    half = len(p_valid) // 2
    rows = []
    for m in ("none", "platt", "isotonic"):
        cal = Calibrator(m).fit(p_valid[:half], y_valid[:half])
        q = np.clip(cal.transform(p_valid[half:]), EPS, 1 - EPS)
        rows.append({"method": m, "brier": brier_score_loss(y_valid[half:], q),
                     "log_loss": log_loss(y_valid[half:], q, labels=[0, 1]),
                     "mean_pred": float(q.mean()), "actual_rate": float(y_valid[half:].mean())})
    table = pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)
    best = table.loc[0, "method"]
    return Calibrator(best).fit(p_valid, y_valid), table.round(5)


def reliability(p, y, bins: int = 10) -> pd.DataFrame:
    """Mean predicted vs observed fraud rate in equal-count bins (for the reliability plot)."""
    d = pd.DataFrame({"p": p, "y": y})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).reset_index()
