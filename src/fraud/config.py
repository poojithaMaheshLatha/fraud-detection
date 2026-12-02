"""Paths, business costs and column groups."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RANDOM_STATE = 42
SECONDS_PER_DAY = 86_400


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def raw(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def model(self) -> Path:
        return self.root / "artifacts" / "model"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def runs(self) -> Path:
        return self.root / "artifacts" / "runs"

    def ensure(self) -> Paths:
        for p in (self.raw, self.interim, self.model, self.figures, self.runs):
            p.mkdir(parents=True, exist_ok=True)
        return self


def get_paths() -> Paths:
    """All outputs live under FRAUD_WORKDIR (default: the repo), so tests and demos stay isolated."""
    return Paths(Path(os.getenv("FRAUD_WORKDIR", REPO_ROOT))).ensure()


@dataclass(frozen=True)
class Costs:
    """What each decision costs the business, in dollars.

    - Missed fraud (approved, turns out fraudulent): the transaction amount is lost, plus a chargeback fee.
    - Any flagged transaction: a manual review fee (analyst time + customer friction), fraud or not.
    - Caught fraud: the amount is saved; only the review fee is paid.
    """
    review_fee: float = 10.0
    chargeback_fee: float = 15.0

    def as_dict(self) -> dict:
        return asdict(self)


# IEEE-CIS column groups
ID_COL, TIME_COL, TARGET, AMOUNT = "TransactionID", "TransactionDT", "isFraud", "TransactionAmt"
BASE_CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
                    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9", "DeviceType", "DeviceInfo",
                    "id_12", "id_15", "id_16", "id_28", "id_29", "id_31", "id_35", "id_36", "id_37", "id_38"]
HIGH_CARD_IDS = ["card1", "card2", "card3", "card5", "addr1", "addr2"]  # numeric codes that are really categories
IDENTITY_NUMERIC = ["id_01", "id_02", "id_05", "id_06", "id_11", "id_13", "id_17", "id_19", "id_20"]
