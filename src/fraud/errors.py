"""Where does the model fail? Recall, precision and missed dollars by segment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.config import AMOUNT, TARGET


def _segments(df: pd.DataFrame) -> dict[str, pd.Series]:
    seg = {}
    if "ProductCD" in df:
        seg["Product"] = df["ProductCD"].fillna("missing")
    seg["Amount"] = pd.cut(df[AMOUNT], [0, 25, 100, 500, np.inf], labels=["< $25", "$25-100", "$100-500", "> $500"])
    if "DeviceType" in df:
        seg["Device"] = df["DeviceType"].fillna("no identity data")
    if "card4" in df:
        seg["Card network"] = df["card4"].fillna("missing")
    if "card6" in df:
        seg["Card type"] = df["card6"].fillna("missing")
    if "P_emaildomain" in df:
        top = df["P_emaildomain"].value_counts().index[:6]
        seg["Email domain"] = df["P_emaildomain"].where(df["P_emaildomain"].isin(top), "other").fillna("missing")
    if "card1_n_before" in df:
        seg["Card history"] = pd.cut(df["card1_n_before"].fillna(0), [-1, 0, 5, np.inf],
                                     labels=["first seen", "1-5 before", "6+ before"])
    if "hour" in df:
        seg["Time of day"] = pd.cut(df["hour"], [-1, 5, 11, 17, 23], labels=["night", "morning", "afternoon", "evening"])
    return seg


def segment_report(df: pd.DataFrame, flag, min_frauds: int = 5) -> pd.DataFrame:
    """One row per segment value: fraud rate, recall, precision, and the dollars the model let through."""
    flag = np.asarray(flag, bool)
    y = df[TARGET].to_numpy().astype(bool)
    amt = df[AMOUNT].to_numpy()
    total_missed = float(amt[y & ~flag].sum()) or 1.0
    rows = []
    for name, s in _segments(df).items():
        for val in s.dropna().unique():
            m = (s == val).to_numpy()
            frauds = int((y & m).sum())
            if frauds < min_frauds:
                continue
            caught = int((y & m & flag).sum())
            missed_d = float(amt[y & m & ~flag].sum())
            rows.append({"segment": name, "value": str(val), "transactions": int(m.sum()),
                         "fraud_rate": round(float(y[m].mean()), 4), "frauds": frauds,
                         "recall": round(caught / frauds, 3),
                         "precision": round(caught / max(int((flag & m).sum()), 1), 3),
                         "missed_dollars": round(missed_d, 2),
                         "share_of_missed_dollars": round(missed_d / total_missed, 3)})
    out = pd.DataFrame(rows)
    return out.sort_values(["segment", "recall"]).reset_index(drop=True) if len(out) else out


def missed_vs_caught(df: pd.DataFrame, flag, cols: list[str] | None = None) -> pd.DataFrame:
    """Typical values for frauds the model caught vs. the ones it missed."""
    flag = np.asarray(flag, bool)
    y = df[TARGET].to_numpy().astype(bool)
    cols = cols or [c for c in [AMOUNT, "card1_n_before", "card1_secs_since_prev", "card1_n_24h", "D1",
                                "has_identity", "C1", "dist1"] if c in df]
    caught, missed = df.loc[y & flag, cols], df.loc[y & ~flag, cols]
    return pd.DataFrame({"caught_median": caught.median(numeric_only=True),
                         "missed_median": missed.median(numeric_only=True),
                         "caught_n": len(caught), "missed_n": len(missed)}).round(3)
