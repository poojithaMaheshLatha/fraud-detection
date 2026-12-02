"""Drift monitoring: is the data the model sees today still like the data it learned from?

Always computed here: Population Stability Index (PSI) and the Kolmogorov-Smirnov statistic per
feature, PSI of the model's own scores, and (since labels eventually arrive) PR-AUC per time slice.
If Evidently is installed, a full interactive HTML drift report is written as well.

PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift (investigate / retrain).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score

from fraud.config import AMOUNT, SECONDS_PER_DAY, TARGET, TIME_COL


def psi(ref, cur, bins: int = 10) -> float:
    """Population Stability Index over quantile bins of the reference, plus one bin for missing values
    (a broken upstream feed usually shows up as a sudden jump in missingness)."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    if len(ref) < 50 or len(cur) < 50:
        return float("nan")
    r_ok, c_ok = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    r_miss, c_miss = 1 - len(r_ok) / len(ref), 1 - len(c_ok) / len(cur)
    values = np.unique(r_ok)
    if 1 < len(values) <= 12:  # discrete feature (flags, codes): one bin per value
        r = np.array([(r_ok == v).sum() for v in values]) / len(ref)
        c = np.array([(c_ok == v).sum() for v in values]) / len(cur)
        r, c = np.append(r, r_miss), np.append(c, c_miss)
        r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
        return float(np.sum((c - r) * np.log(c / r)))
    if len(r_ok) >= 20 and len(c_ok) >= 1:
        edges = np.unique(np.quantile(r_ok, np.linspace(0, 1, bins + 1)))
        if len(edges) >= 3:
            edges[0], edges[-1] = -np.inf, np.inf
            r = np.histogram(r_ok, edges)[0] / len(ref)
            c = np.histogram(c_ok, edges)[0] / len(cur)
        else:  # (nearly) constant feature: one bin for all present values
            r, c = np.array([1 - r_miss]), np.array([1 - c_miss])
    else:
        r, c = np.array([1 - r_miss]), np.array([1 - c_miss])
    r, c = np.append(r, r_miss), np.append(c, c_miss)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        a, b = ref[c].to_numpy(float), cur[c].to_numpy(float)
        a2, b2 = a[~np.isnan(a)], b[~np.isnan(b)]
        ks = ks_2samp(a2, b2).statistic if len(a2) > 20 and len(b2) > 20 else np.nan
        rows.append({"feature": c, "psi": psi(a, b), "ks": ks,
                     "missing_ref": float(np.isnan(a).mean()), "missing_cur": float(np.isnan(b).mean())})
    out = pd.DataFrame(rows)
    out["status"] = pd.cut(out["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "significant"])
    return out.sort_values("psi", ascending=False).reset_index(drop=True)


def simulate_drift(df: pd.DataFrame, X: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A plausible bad week: amounts inflate 40% and the device-fingerprinting service goes down,
    so identity data is missing for all traffic."""
    df2, X2 = df.copy(), X.copy()
    df2[AMOUNT] = df2[AMOUNT] * 1.4
    for c in X2.columns:
        if c == AMOUNT:
            X2[c] = X2[c] * 1.4
        elif c == "amt_log":
            X2[c] = np.log1p(df2[AMOUNT].to_numpy())
        elif c.endswith("_amt_ratio"):
            X2[c] = X2[c] * 1.4
    lost = np.ones(len(X2), bool)
    for c in [c for c in X2.columns if c.startswith("id_") or c.startswith("Device")]:
        X2.loc[lost, c] = np.nan if not c.endswith(("_code", "_freq")) else (-2 if c.endswith("_code") else 0.0)
    if "has_identity" in X2:
        X2.loc[lost, "has_identity"] = 0
    return df2, X2


# business-critical inputs that are always watched, whatever the model's importance ranking says
MONITOR_ALWAYS = [AMOUNT, "amt_log", "has_identity", "card1_n_24h"]


def time_slices(df: pd.DataFrame, n: int = 4) -> list[tuple[str, np.ndarray]]:
    t = df[TIME_COL].to_numpy()
    edges = np.quantile(t, np.linspace(0, 1, n + 1))
    out = []
    for i in range(n):
        m = (t >= edges[i]) & ((t < edges[i + 1]) if i < n - 1 else (t <= edges[i + 1]))
        out.append((f"days {int(edges[i] // SECONDS_PER_DAY)}-{int(edges[i + 1] // SECONDS_PER_DAY)}", m))
    return out


def monitor(ref_X: pd.DataFrame, ref_scores, cur_df: pd.DataFrame, cur_X: pd.DataFrame, cur_scores,
            top_features: list[str], score_fn=None, n_slices: int = 4) -> dict:
    """Per time slice of the current data: score PSI, top-feature PSI, PR-AUC. Plus a simulated-drift slice."""
    slices = []
    for name, m in time_slices(cur_df, n_slices):
        fd = feature_drift(ref_X, cur_X[m], top_features)
        y = cur_df.loc[m, TARGET].to_numpy()
        slices.append({"slice": name, "rows": int(m.sum()), "fraud_rate": round(float(y.mean()), 4),
                       "score_psi": round(psi(ref_scores, np.asarray(cur_scores)[m]), 4),
                       "max_feature_psi": round(float(fd["psi"].max()), 4),
                       "features_drifting": int((fd["psi"] > 0.25).sum()),
                       "pr_auc": round(float(average_precision_score(y, np.asarray(cur_scores)[m])), 4) if y.sum() else None})
    report = {"slices": pd.DataFrame(slices)}
    if score_fn is not None:
        df_d, X_d = simulate_drift(cur_df, cur_X)
        s_d = score_fn(X_d)
        fd = feature_drift(ref_X, X_d, top_features)
        report["simulated"] = {"score_psi": round(psi(ref_scores, s_d), 4),
                               "features_drifting": int((fd["psi"] > 0.25).sum()),
                               "pr_auc": round(float(average_precision_score(df_d[TARGET], s_d)), 4),
                               "top": fd.head(8)}
    report["latest_features"] = feature_drift(ref_X, cur_X[time_slices(cur_df, n_slices)[-1][1]], top_features)
    return report


def evidently_report(ref: pd.DataFrame, cur: pd.DataFrame, out_html: Path) -> str | None:
    """Full HTML drift report via Evidently, if installed (handles both the old and new Evidently APIs)."""
    try:
        try:  # Evidently >= 0.7
            from evidently import Report
            from evidently.presets import DataDriftPreset

            snapshot = Report([DataDriftPreset()]).run(reference_data=ref, current_data=cur)
            snapshot.save_html(str(out_html))
        except ImportError:  # Evidently 0.4-0.6
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            r = Report(metrics=[DataDriftPreset()])
            r.run(reference_data=ref, current_data=cur)
            r.save_html(str(out_html))
        return str(out_html)
    except Exception as e:  # not installed, or an API change
        return f"skipped ({type(e).__name__}: {str(e)[:80]})"
