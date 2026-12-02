"""Feature engineering, built so nothing from the future (or from the label) leaks in.

Two kinds of features:

1. History features (per card and per inferred client) use only *earlier* transactions:
   count so far, time since the previous one, running mean amount, count in the last 24 hours.
   They're computed on the full time-ordered stream, which mirrors production: when a transaction
   arrives, its card's past is known, its future isn't.
2. Encodings (frequency, target, category codes) are *fit on the training split only* and then
   applied to validation and test. Target encoding inside the training split is out-of-fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from fraud.config import (
    AMOUNT,
    BASE_CATEGORICAL,
    HIGH_CARD_IDS,
    ID_COL,
    RANDOM_STATE,
    SECONDS_PER_DAY,
    TARGET,
    TIME_COL,
)

HISTORY_KEYS = ["card1", "uid"]
TARGET_ENCODE = ["card1", "addr1", "P_emaildomain", "uid", "DeviceInfo"]
LOW_CARD_FOR_ONEHOT = ["ProductCD", "card4", "card6", "M4", "DeviceType", "M1", "M2", "M3", "M5", "M6"]
MAX_CATEGORIES = 300


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    day = df[TIME_COL] // SECONDS_PER_DAY
    df["hour"] = (df[TIME_COL] // 3600) % 24
    df["weekday"] = day % 7
    df["amt_log"] = np.log1p(df[AMOUNT])
    df["amt_cents"] = (df[AMOUNT] - np.floor(df[AMOUNT])).round(2)
    df["has_identity"] = df["DeviceType"].notna().astype("int8") if "DeviceType" in df else 0
    if "P_emaildomain" in df and "R_emaildomain" in df:
        df["email_match"] = (df["P_emaildomain"] == df["R_emaildomain"]).astype("int8")
    else:
        df["email_match"] = 0
    # inferred client id: card + address + the day the account was opened (day - D1), a well-known IEEE-CIS trick
    if "D1" in df:
        opened = (day - df["D1"]).astype("float64")
        df["uid"] = (df["card1"].astype("string") + "_" + df["addr1"].astype("string").fillna("na") + "_"
                     + opened.astype("Int64").astype("string").fillna("na"))
    else:
        df["uid"] = df["card1"].astype("string")
    return df


def _window_count(times: np.ndarray, groups: np.ndarray, window: float) -> np.ndarray:
    """Number of earlier rows in the same group within `window` seconds (rows sorted by group, then time)."""
    span = float(times.max() - times.min() + window + 1)
    shifted = times + groups * span  # put each group on its own stretch of the number line
    left = np.searchsorted(shifted, shifted - window, side="left")
    return np.arange(len(times)) - left


def add_history_features(df: pd.DataFrame, keys=HISTORY_KEYS) -> pd.DataFrame:
    """Past-only aggregates per key. `df` must contain every transaction you'll score, in any order."""
    df = df.copy()
    order = np.lexsort((df[ID_COL].to_numpy(), df[TIME_COL].to_numpy()))  # stable time order
    for key in keys:
        if key not in df:
            continue
        d = df.iloc[order][[key, TIME_COL, AMOUNT]].copy()
        valid = d[key].notna().to_numpy()
        g = d.groupby(key, sort=False, dropna=True)
        cnt = g.cumcount().astype("float64")
        prev_t = g[TIME_COL].shift(1)
        prev_sum = g[AMOUNT].cumsum() - d[AMOUNT]
        mean_before = prev_sum / cnt.replace(0, np.nan)
        # 24-hour count needs rows grouped together: sort by (group, time)
        codes = pd.factorize(d[key])[0]
        o2 = np.lexsort((d[TIME_COL].to_numpy(), codes))
        c24 = np.empty(len(d))
        c24[o2] = _window_count(d[TIME_COL].to_numpy()[o2].astype("float64"), codes[o2], SECONDS_PER_DAY)
        out = pd.DataFrame({
            f"{key}_n_before": cnt,
            f"{key}_secs_since_prev": (d[TIME_COL] - prev_t).astype("float64"),
            f"{key}_amt_mean_before": mean_before,
            f"{key}_amt_ratio": d[AMOUNT] / mean_before,
            f"{key}_n_24h": c24,
        }, index=d.index)
        out.loc[~valid] = np.nan
        for c in out:
            df[c] = out[c].reindex(df.index).astype("float32")
    return df


class FeatureBuilder:
    """Fits encodings on the training split; transforms any split into one numeric matrix."""

    def __init__(self, n_folds: int = 5, smoothing: float = 50.0):
        self.n_folds, self.smoothing = n_folds, smoothing

    def fit(self, train: pd.DataFrame) -> FeatureBuilder:
        self.cat_cols_ = [c for c in BASE_CATEGORICAL if c in train]
        self.id_cols_ = [c for c in HIGH_CARD_IDS if c in train]
        self.freq_ = {c: train[c].value_counts(normalize=True) for c in self.cat_cols_ + self.id_cols_ + ["uid"]}
        self.codes_ = {}
        for c in self.cat_cols_:
            top = train[c].value_counts().index[:MAX_CATEGORIES]
            self.codes_[c] = {v: i for i, v in enumerate(top)}
        self.prior_ = float(train[TARGET].mean())
        self.te_cols_ = [c for c in TARGET_ENCODE if c in train]
        self.te_ = {c: self._te_table(train[c], train[TARGET]) for c in self.te_cols_}
        self._train_te = self._oof_target_encoding(train)  # used only when transforming the training split itself
        self._train_ids = set(train[ID_COL])
        drop = {ID_COL, TIME_COL, TARGET, "uid", *self.cat_cols_}
        self.numeric_cols_ = [c for c in train.columns if c not in drop and pd.api.types.is_numeric_dtype(train[c])]
        return self

    def _te_table(self, x: pd.Series, y: pd.Series) -> pd.Series:
        stats = y.groupby(x).agg(["sum", "count"])
        return (stats["sum"] + self.smoothing * self.prior_) / (stats["count"] + self.smoothing)

    def _oof_target_encoding(self, train: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=train.index, columns=[f"te_{c}" for c in self.te_cols_], dtype="float64")
        kf = KFold(self.n_folds, shuffle=True, random_state=RANDOM_STATE)
        for fit_idx, enc_idx in kf.split(train):
            part = train.iloc[fit_idx]
            for c in self.te_cols_:
                table = self._te_table(part[c], part[TARGET])
                out.iloc[enc_idx, out.columns.get_loc(f"te_{c}")] = (
                    train[c].iloc[enc_idx].map(table).astype("float64").fillna(self.prior_).to_numpy())
        out[ID_COL] = train[ID_COL].to_numpy()
        return out.set_index(ID_COL)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.numeric_cols_].astype("float32").copy()
        for c in self.cat_cols_:
            X[f"{c}_code"] = df[c].map(self.codes_[c]).astype("float64").fillna(-1).where(df[c].notna(), -2)
        for c, table in self.freq_.items():
            X[f"{c}_freq"] = df[c].map(table).astype("float64").fillna(0.0)
        is_train = df[ID_COL].isin(self._train_ids).to_numpy()
        for c in self.te_cols_:
            col = df[c].map(self.te_[c]).astype("float64").fillna(self.prior_).to_numpy().copy()
            if is_train.any():  # rows from the training split get their out-of-fold value instead
                oof = self._train_te[f"te_{c}"].reindex(df.loc[is_train, ID_COL]).to_numpy()
                col[is_train] = oof
            X[f"te_{c}"] = col
        return X.astype("float32")

    @property
    def feature_names(self) -> list[str]:
        return (self.numeric_cols_ + [f"{c}_code" for c in self.cat_cols_]
                + [f"{c}_freq" for c in self.freq_] + [f"te_{c}" for c in self.te_cols_])

    def onehot_columns(self) -> list[str]:
        return [f"{c}_code" for c in LOW_CARD_FOR_ONEHOT if c in self.cat_cols_]


def build_all(full: pd.DataFrame) -> pd.DataFrame:
    """Basic + history features on the whole time-ordered stream (past-only, so this is leak-free)."""
    return add_history_features(add_basic_features(full))
