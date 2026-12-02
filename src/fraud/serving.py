"""Everything needed to score transactions in production: the model bundle, input validation, and decisions.

A bundle is one folder (artifacts/model/) with the fitted model, feature encoders, calibrator, decision
policy and metadata. The FastAPI app and the MLflow pyfunc both load it through `Predictor`.

History features (e.g. how many times this card was used in the last 24 hours) come from a feature store
in production. The API accepts them as optional fields; when absent they're treated as unknown, which the
model handles like any missing value.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud.config import AMOUNT, ID_COL, TIME_COL, Costs
from fraud.cost import amount_aware_flags
from fraud.explain import local_explanation
from fraud.features import add_basic_features

FRIENDLY = {
    "card1_secs_since_prev": "Time since this card's previous transaction",
    "card1_n_24h": "Card transactions in the last 24 hours",
    "card1_n_before": "Card's transaction history length",
    "card1_amt_ratio": "Amount vs. this card's usual amount",
    "card1_amt_mean_before": "Card's average past amount",
    "uid_secs_since_prev": "Time since this client's previous transaction",
    "uid_n_24h": "Client transactions in the last 24 hours",
    "uid_n_before": "Client's transaction history length",
    "amt_log": "Transaction amount",
    "TransactionAmt": "Transaction amount",
    "amt_cents": "Cents part of the amount",
    "D1": "Days since the card was first seen",
    "has_identity": "Device/identity data present",
    "hour": "Hour of day",
    "dist1": "Distance between billing and other address",
    "te_card1": "Card's historical fraud rate",
    "te_uid": "Client's historical fraud rate",
    "te_P_emaildomain": "Email domain's historical fraud rate",
    "te_addr1": "Billing area's historical fraud rate",
    "te_DeviceInfo": "Device's historical fraud rate",
    "ProductCD_code": "Product type",
    "DeviceType_code": "Device type",
    "P_emaildomain_code": "Purchaser email domain",
}


RAW_NAMES = {"ProductCD": "product type", "card1": "card", "card2": "card issuer code", "card3": "card country code",
             "card4": "card network", "card5": "card category code", "card6": "card type", "addr1": "billing area",
             "addr2": "billing country", "P_emaildomain": "purchaser email domain", "R_emaildomain": "recipient email domain",
             "DeviceType": "device type", "DeviceInfo": "device", "uid": "client", "id_31": "browser"}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def _raw(name: str) -> str:
    if name in RAW_NAMES:
        return RAW_NAMES[name]
    if name[:1] == "M" and name[1:].isdigit():
        return f"match flag {name}"
    return name


def friendly(name: str) -> str:
    """Readable label for any model feature, so reasons make sense to an analyst."""
    if name in FRIENDLY:
        return FRIENDLY[name]
    if name.startswith("te_"):
        return f"Historical fraud rate of this {_raw(name[3:])}"
    if name.endswith("_freq"):
        return f"How common this {_raw(name[:-5])} is"
    if name.endswith("_code"):
        return _cap(_raw(name[:-5]))
    if name in RAW_NAMES:
        return _cap(_raw(name))
    if name.startswith("id_"):
        return f"Identity signal {name}"
    if name[:1] in "CDVM" and name[1:].isdigit():
        kind = {"C": "Count", "D": "Time-delta", "V": "Vesta engineered", "M": "Match"}[name[0]]
        return f"{kind} feature {name}"
    return name


# ---------------------------------------------------------------- API schemas
class Transaction(BaseModel):
    """One card transaction. Only the amount is required; anything else unknown can be left out.

    Extra IEEE-CIS columns (C1-C14, D2-D15, M1-M9, V..., id_..) are accepted as additional fields.
    """
    model_config = ConfigDict(extra="allow", json_schema_extra={"example": {
        "TransactionAmt": 249.99, "ProductCD": "C", "card1": 12345, "card4": "visa", "card6": "debit",
        "addr1": 315, "P_emaildomain": "anonymous.com", "DeviceType": "mobile", "D1": 0,
        "card1_n_24h": 3, "card1_secs_since_prev": 600}})

    transaction_id: str | None = Field(None, max_length=64, description="Your reference, echoed back")
    TransactionAmt: float = Field(..., gt=0, le=1_000_000, description="Amount in USD")
    TransactionDT: int | None = Field(None, ge=0, description="Seconds from the dataset's reference time")
    ProductCD: Literal["W", "C", "R", "H", "S"] | None = None
    card1: int | None = Field(None, ge=1, le=99_999)
    card2: float | None = None
    card3: float | None = None
    card4: Literal["visa", "mastercard", "american express", "discover"] | None = None
    card5: float | None = None
    card6: Literal["debit", "credit", "charge card", "debit or credit"] | None = None
    addr1: float | None = None
    addr2: float | None = None
    dist1: float | None = Field(None, ge=0)
    P_emaildomain: str | None = Field(None, max_length=64)
    R_emaildomain: str | None = Field(None, max_length=64)
    DeviceType: Literal["mobile", "desktop"] | None = None
    DeviceInfo: str | None = Field(None, max_length=128)
    D1: float | None = Field(None, ge=0, description="Days since the card was first seen")
    card1_n_before: float | None = Field(None, ge=0, description="Feature store: card's past transactions")
    card1_secs_since_prev: float | None = Field(None, ge=0, description="Feature store: seconds since previous")
    card1_n_24h: float | None = Field(None, ge=0, description="Feature store: card transactions in last 24h")
    card1_amt_mean_before: float | None = Field(None, ge=0, description="Feature store: card's mean past amount")

    @model_validator(mode="after")
    def _extras_are_scalars(self):
        for k, v in (self.model_extra or {}).items():
            if not (v is None or isinstance(v, (int, float, str, bool))):
                raise ValueError(f"field {k!r} must be a number, string or null")
            if isinstance(v, str) and len(v) > 128:
                raise ValueError(f"field {k!r} is too long")
        return self


class Reason(BaseModel):
    feature: str
    label: str
    value: float | None
    contribution: float
    unit: str


class Prediction(BaseModel):
    transaction_id: str | None
    fraud_probability: float = Field(..., description="Calibrated probability that this transaction is fraud")
    decision: Literal["review", "approve"]
    policy: str
    expected_loss_if_approved: float = Field(..., description="P(fraud) x (amount + chargeback fee)")
    review_cost: float
    threshold: float | None
    reasons: list[Reason]
    model_version: str


# ---------------------------------------------------------------- bundle
def save_bundle(path: Path, model, fb, calibrator, policy: str, threshold: float, costs: Costs,
                reference: pd.Series, metadata: dict) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    fb_light = copy.copy(fb)  # drop the training-split-only out-of-fold table: not needed to score new data
    fb_light._train_te = fb._train_te.iloc[0:0]
    fb_light._train_ids = set()
    joblib.dump({"model": model, "features": fb_light, "calibrator": calibrator}, path / "model.joblib", compress=3)
    meta = {**metadata, "policy": policy, "threshold": threshold, "costs": costs.as_dict(),
            "version": metadata.get("version") or time.strftime("%Y%m%d-%H%M%S")}
    (path / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    reference.to_frame("median").to_csv(path / "reference_medians.csv")
    return path


class Predictor:
    def __init__(self, model, fb, calibrator, meta: dict, reference: pd.Series):
        self.model, self.fb, self.cal, self.meta, self.reference = model, fb, calibrator, meta, reference
        self.costs = Costs(**meta["costs"])

    @classmethod
    def load(cls, path: Path) -> Predictor:
        if not (path / "model.joblib").exists():
            raise FileNotFoundError(f"No model in {path}. Train one first: `fraud demo` or `fraud train`.")
        try:
            obj = joblib.load(path / "model.joblib")
        except Exception as e:  # saved with different pandas/scikit-learn versions than installed here
            raise FileNotFoundError(
                f"Couldn't load the model in {path} ({type(e).__name__}: {str(e)[:120]}). It was probably saved with "
                "different library versions. Train one first on this machine: `fraud demo` (or `fraud train`).") from e
        meta = json.loads((path / "metadata.json").read_text())
        ref = pd.read_csv(path / "reference_medians.csv", index_col=0)["median"]
        return cls(obj["model"], obj["features"], obj["calibrator"], meta, ref)

    def features(self, records: pd.DataFrame) -> pd.DataFrame:
        raw = records.copy()
        if TIME_COL not in raw or raw[TIME_COL].isna().any():
            raw[TIME_COL] = raw.get(TIME_COL, pd.Series(np.nan, index=raw.index)).fillna(self.meta.get("last_dt", 0))
        raw[ID_COL] = -1 - np.arange(len(raw))  # never collides with a training id
        needed = set(self.fb.cat_cols_ + self.fb.id_cols_ + ["D1", "addr1", "P_emaildomain", "R_emaildomain", "DeviceType"])
        for c in needed - set(raw.columns):
            raw[c] = np.nan
        raw = add_basic_features(raw)
        for c in set(self.fb.numeric_cols_) - set(raw.columns):
            raw[c] = np.nan
        num = [c for c in self.fb.numeric_cols_ if c in raw]
        raw[num] = raw[num].apply(pd.to_numeric, errors="coerce")
        return self.fb.transform(raw)

    def probabilities(self, X: pd.DataFrame) -> np.ndarray:
        return self.cal.transform(self.model.predict_proba(X))

    def decide(self, p: np.ndarray, amount: np.ndarray) -> np.ndarray:
        if self.meta["policy"] == "amount_aware":
            return amount_aware_flags(p, amount, self.costs)
        return p >= self.meta["threshold"]

    def predict_frame(self, records: pd.DataFrame) -> pd.DataFrame:
        X = self.features(records)
        p = self.probabilities(X)
        amt = records[AMOUNT].to_numpy(float)
        return pd.DataFrame({"fraud_probability": p, "review": self.decide(p, amt),
                             "expected_loss_if_approved": p * (amt + self.costs.chargeback_fee)})

    def predict(self, txs: list[Transaction], explain: bool = True) -> list[Prediction]:
        ids = [t.transaction_id for t in txs]
        records = pd.DataFrame([t.model_dump(exclude={"transaction_id"}) for t in txs])
        X = self.features(records)
        p = self.probabilities(X)
        amt = records[AMOUNT].to_numpy(float)
        flags = self.decide(p, amt)
        out = []
        for i in range(len(records)):
            reasons = []
            if explain:
                for r in local_explanation(self.model, X.iloc[[i]], self.reference, self.cal.transform):
                    reasons.append(Reason(label=friendly(r["feature"]), **r))
            out.append(Prediction(
                transaction_id=ids[i], fraud_probability=round(float(p[i]), 6),
                decision="review" if flags[i] else "approve", policy=self.meta["policy"],
                expected_loss_if_approved=round(float(p[i] * (amt[i] + self.costs.chargeback_fee)), 2),
                review_cost=self.costs.review_fee,
                threshold=None if self.meta["policy"] == "amount_aware" else float(self.meta["threshold"]),
                reasons=reasons, model_version=str(self.meta["version"])))
        return out


# ---------------------------------------------------------------- MLflow pyfunc wrapper
try:
    from mlflow.pyfunc import PythonModel as _PyfuncBase
except Exception:  # MLflow not installed: a plain base class keeps this importable
    class _PyfuncBase:  # type: ignore[no-redef]
        pass


class MlflowFraudModel(_PyfuncBase):
    """Lets `mlflow models serve` / `mlflow.pyfunc.load_model` score with the same bundle as the API."""

    def load_context(self, context):
        self.predictor = Predictor.load(Path(context.artifacts["bundle"]))

    def predict(self, context, model_input, params=None):
        return self.predictor.predict_frame(pd.DataFrame(model_input))
