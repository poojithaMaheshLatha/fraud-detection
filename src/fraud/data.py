"""Load IEEE-CIS (Kaggle) or generate data with the same shape, then split by time."""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud.config import AMOUNT, ID_COL, RANDOM_STATE, SECONDS_PER_DAY, TARGET, TIME_COL

KAGGLE_COMPETITION = "ieee-fraud-detection"
KAGGLE_HELP = """IEEE-CIS data needs a free Kaggle account. One-time setup:
  1. Join the competition and accept its rules: https://www.kaggle.com/competitions/ieee-fraud-detection/rules
  2. Kaggle -> Settings -> API -> "Create New Token". It downloads kaggle.json.
  3. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
  4. pip install kaggle   (or: pip install -e ".[all]")
Or download the zip manually from the competition's Data tab and unzip train_transaction.csv and
train_identity.csv into {raw}"""


# ---------------------------------------------------------------- real data
def download_kaggle(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if (raw_dir / "train_transaction.csv").exists():
        print(f"  already downloaded: {raw_dir / 'train_transaction.csv'}")
        return
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as e:
        raise SystemExit("The kaggle package isn't installed.\n" + KAGGLE_HELP.format(raw=raw_dir)) from e
    try:
        api = KaggleApi()
        api.authenticate()
        print("  downloading from Kaggle (about 120 MB zipped)")
        api.competition_download_files(KAGGLE_COMPETITION, path=str(raw_dir), quiet=False)
    except Exception as e:  # auth, rules not accepted, network
        raise SystemExit(f"Kaggle download failed: {e}\n" + KAGGLE_HELP.format(raw=raw_dir)) from e
    for z in raw_dir.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            for name in ("train_transaction.csv", "train_identity.csv"):
                if name in zf.namelist():
                    zf.extract(name, raw_dir)
    print(f"  saved to {raw_dir}")


def select_v_columns(sample: pd.DataFrame, max_missing: float = 0.3, max_corr: float = 0.95,
                     limit: int = 60) -> list[str]:
    """IEEE-CIS has 339 engineered V columns, mostly redundant. Keep well-populated, non-duplicate ones."""
    v = [c for c in sample.columns if c.startswith("V")]
    v = [c for c in v if sample[c].isna().mean() <= max_missing]
    v = sorted(v, key=lambda c: sample[c].nunique(), reverse=True)
    corr = sample[v].corr().abs()
    keep: list[str] = []
    for c in v:
        if all(corr.loc[c, k] < max_corr for k in keep):
            keep.append(c)
        if len(keep) >= limit:
            break
    return sorted(keep, key=lambda c: int(c[1:]))


def load_ieee(raw_dir: Path, sample_frac: float = 1.0, v_limit: int = 60) -> pd.DataFrame:
    tx_path, id_path = raw_dir / "train_transaction.csv", raw_dir / "train_identity.csv"
    if not tx_path.exists():
        raise SystemExit(f"{tx_path} not found. Run `fraud download` first.\n" + KAGGLE_HELP.format(raw=raw_dir))
    header = pd.read_csv(tx_path, nrows=0).columns
    probe = pd.read_csv(tx_path, nrows=100_000, usecols=[c for c in header if c.startswith("V")])
    v_keep = select_v_columns(probe, limit=v_limit)
    usecols = [c for c in header if not c.startswith("V")] + v_keep
    print(f"  reading {tx_path.name}: {len(usecols)} of {len(header)} columns ({len(v_keep)} V columns kept)")
    dtypes = {c: "float32" for c in usecols if c.startswith(("C", "D", "V", "dist"))}
    tx = pd.read_csv(tx_path, usecols=usecols, dtype=dtypes)
    if sample_frac < 1.0:
        # sample whole cards, not rows, so per-card history features stay intact
        cards = tx["card1"].dropna().unique()
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.choice(cards, int(len(cards) * sample_frac), replace=False)
        tx = tx[tx["card1"].isin(keep)]
    ident = pd.read_csv(id_path) if id_path.exists() else pd.DataFrame({ID_COL: []})
    ident.columns = [c.replace("-", "_") for c in ident.columns]  # id-01 -> id_01 in some versions
    df = tx.merge(ident, on=ID_COL, how="left")
    floats = df.select_dtypes("float64").columns
    df[floats] = df[floats].astype("float32")
    return df.sort_values(TIME_COL).reset_index(drop=True)


# ---------------------------------------------------------------- synthetic data with the same shape
def make_synthetic(n: int = 60_000, fraud_rate: float = 0.035, days: int = 180, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Transactions with IEEE-CIS column names and realistic structure.

    Fraud comes in bursts on compromised cards (so per-card history features matter), favors certain
    products, email domains and devices, and the pattern drifts in the last third of the period.
    """
    rng = np.random.default_rng(seed)
    n_cards = max(n // 10, 200)
    t0, span = SECONDS_PER_DAY, days * SECONDS_PER_DAY
    emails = np.array(["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com", "aol.com", "outlook.com",
                       "icloud.com", "comcast.net", "protonmail.com"])
    email_p = np.array([0.42, 0.17, 0.08, 0.07, 0.07, 0.07, 0.05, 0.05, 0.02])
    cards = pd.DataFrame({
        "card1": rng.choice(np.arange(1000, 18400), n_cards, replace=False),
        "card2": rng.integers(100, 600, n_cards).astype(float),
        "card3": rng.choice([150.0, 185.0, 144.0], n_cards, p=[0.88, 0.08, 0.04]),
        "card4": rng.choice(["visa", "mastercard", "american express", "discover"], n_cards, p=[.65, .3, .03, .02]),
        "card5": rng.choice([226.0, 224.0, 166.0, 102.0, 117.0, 138.0], n_cards),
        "card6": rng.choice(["debit", "credit"], n_cards, p=[0.75, 0.25]),
        "addr1": rng.integers(100, 540, n_cards).astype(float),
        "home_email": rng.choice(emails, n_cards, p=email_p),
        "start_day": rng.integers(0, 400, n_cards),
        "mobile": rng.random(n_cards) < 0.35,
        "weight": rng.pareto(1.5, n_cards) + 1,
    })

    # legitimate traffic
    n_fraud_target = int(n * fraud_rate)
    n_legit = n - n_fraud_target
    li = rng.choice(n_cards, n_legit, p=cards["weight"] / cards["weight"].sum())
    legit = pd.DataFrame({"card_idx": li, TIME_COL: rng.uniform(t0, t0 + span, n_legit), TARGET: 0})

    # fraud: bursts on compromised cards
    rows, made = [], 0
    while made < n_fraud_target:
        ci = int(rng.integers(n_cards))
        start = rng.uniform(t0, t0 + span - SECONDS_PER_DAY)
        k = 1 if rng.random() < 0.45 else int(rng.poisson(3) + 2)
        k = int(min(k, n_fraud_target - made))
        times = start + np.cumsum(rng.exponential(5400, k))
        rows.append(pd.DataFrame({"card_idx": ci, TIME_COL: times, TARGET: 1}))
        made += k
    df = pd.concat([legit, *rows], ignore_index=True)
    df = df.join(cards, on="card_idx")
    y = df[TARGET].to_numpy().astype(bool)
    late = ((df[TIME_COL] - t0) / span > 0.66).to_numpy()  # drift period
    m = len(df)

    product = rng.choice(["W", "C", "R", "H", "S"], m, p=[0.74, 0.11, 0.06, 0.06, 0.03])
    fraud_prod = np.where(late, rng.choice(["W", "H", "C"], m, p=[0.5, 0.3, 0.2]),
                          rng.choice(["C", "W", "S"], m, p=[0.55, 0.35, 0.1]))
    df["ProductCD"] = np.where(y & (rng.random(m) < 0.45), fraud_prod, product)
    base_amt = rng.lognormal(np.where(df["ProductCD"] == "W", 4.2, 3.6), 0.9)
    fraud_amt = rng.lognormal(np.where(late, 4.6, 4.35), 1.0)
    amt = np.where(y, fraud_amt, base_amt) * np.where(late, 1.08, 1.0)  # mild inflation drift
    df[AMOUNT] = np.round(np.clip(amt, 0.25, 30_000), 2)
    df.loc[rng.random(m) < 0.25, AMOUNT] = np.floor(df[AMOUNT]) + 0.95  # psychological pricing

    fraud_email = np.where(late, rng.choice(["protonmail.com", "outlook.com", "gmail.com"], m, p=[.45, .3, .25]),
                           rng.choice(["anonymous.com", "hotmail.com", "gmail.com"], m, p=[.5, .25, .25]))
    df["P_emaildomain"] = np.where(y & (rng.random(m) < 0.35), fraud_email, df["home_email"])
    df.loc[rng.random(m) < 0.15, "P_emaildomain"] = np.nan
    df["R_emaildomain"] = np.where(rng.random(m) < np.where(y, 0.38, 0.22), df["P_emaildomain"], np.nan)

    day = (df[TIME_COL] // SECONDS_PER_DAY).astype(int)
    df["D1"] = np.clip(day + df["start_day"] - day.min(), 0, 640).astype("float32")
    df.loc[y & (rng.random(m) < 0.2), "D1"] = 0.0  # new-looking accounts
    df.loc[~y & (rng.random(m) < 0.06), "D1"] = 0.0
    df["D4"] = np.where(rng.random(m) < 0.3, np.nan, rng.integers(0, 600, m)).astype("float32")
    df["D10"] = np.where(rng.random(m) < 0.1, np.nan, df["D1"] * rng.uniform(0.2, 1.0, m)).astype("float32")
    df["D15"] = np.where(rng.random(m) < 0.15, np.nan, df["D1"] * rng.uniform(0.5, 1.2, m)).astype("float32")
    df["addr2"] = 87.0
    df.loc[y & (rng.random(m) < 0.15), "addr1"] = np.nan
    df.loc[~y & (rng.random(m) < 0.08), "addr1"] = np.nan
    df["dist1"] = np.where(rng.random(m) < 0.6, np.nan, rng.exponential(np.where(y, 120, 40), m)).astype("float32")

    act = np.log1p(df["weight"].to_numpy())
    for c, scale in [("C1", 1.0), ("C2", 1.0), ("C5", 0.3), ("C6", 0.8), ("C13", 2.0), ("C14", 0.8)]:
        df[c] = rng.poisson(scale * (1 + act + 0.8 * y * rng.random(m))).astype("float32")
    for i in range(1, 13):
        signal = (0.35 if i <= 4 else 0.1) * y * (rng.random(m) < 0.5) * rng.random(m)
        df[f"V{i}"] = np.round(rng.gamma(1.0, 0.6, m) + signal * 2, 3).astype("float32")
    for i, p_t in zip(range(1, 7), [0.95, 0.85, 0.75, None, 0.5, 0.45], strict=False):
        if p_t is None:
            df[f"M{i}"] = np.where(y & (rng.random(m) < 0.25), "M2", rng.choice(["M0", "M1", "M2"], m, p=[.6, .3, .1]))
        else:
            df[f"M{i}"] = np.where(rng.random(m) < p_t - 0.12 * y, "T", "F")
        df.loc[rng.random(m) < 0.3, f"M{i}"] = np.nan

    has_id = rng.random(m) < np.where(y, 0.42, 0.22)
    mobile = (df["mobile"].to_numpy() | (y & (rng.random(m) < 0.4)))
    df["DeviceType"] = np.where(has_id, np.where(mobile, "mobile", "desktop"), None)
    dev_mobile = rng.choice(["iOS Device", "SM-G960U", "Moto G (5)", "SM-A520F"], m)
    dev_desktop = rng.choice(["Windows", "MacOS", "Trident/7.0", "Linux"], m, p=[.6, .25, .1, .05])
    df["DeviceInfo"] = np.where(has_id, np.where(mobile, dev_mobile, dev_desktop), None)
    df["id_01"] = np.where(has_id, -5.0 * rng.integers(0, 20, m) - 5 * y, np.nan).astype("float32")
    df["id_02"] = np.where(has_id, rng.lognormal(11, 1.2, m), np.nan).astype("float32")
    df["id_19"] = np.where(has_id, rng.integers(100, 680, m), np.nan).astype("float32")
    df["id_20"] = np.where(has_id, rng.integers(100, 600, m), np.nan).astype("float32")
    df["id_31"] = np.where(has_id, rng.choice(["chrome 63.0", "mobile safari 11.0", "chrome generic", "edge 16.0"], m), None)

    hour = (df[TIME_COL] // 3600) % 24
    night_combo = ((hour < 6) & (df["ProductCD"] == "C") & (df["DeviceType"] == "mobile")).to_numpy()
    flip = night_combo & ~y & (rng.random(m) < 0.25)  # these become fraud: an interaction, not a main effect
    df.loc[flip, TARGET] = 1

    df = df.drop(columns=["card_idx", "home_email", "start_day", "mobile", "weight"])
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    df[TIME_COL] = df[TIME_COL].round().astype("int64")
    df.insert(0, ID_COL, np.arange(2_987_000, 2_987_000 + len(df)))
    df[TARGET] = df[TARGET].astype("int8")
    return df


# ---------------------------------------------------------------- time-based split
@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def summary(self) -> pd.DataFrame:
        rows = []
        for name, d in [("train", self.train), ("valid", self.valid), ("test", self.test)]:
            rows.append({"split": name, "rows": len(d), "fraud_rate": round(float(d[TARGET].mean()), 4),
                         "first_day": int(d[TIME_COL].min() // SECONDS_PER_DAY),
                         "last_day": int(d[TIME_COL].max() // SECONDS_PER_DAY)})
        return pd.DataFrame(rows)


def time_split(df: pd.DataFrame, valid_frac: float = 0.15, test_frac: float = 0.15) -> Split:
    """Train on the past, tune on the next slice, test on the most recent slice. Never shuffle:
    fraud patterns drift, and a random split would leak future patterns into training."""
    df = df.sort_values(TIME_COL).reset_index(drop=True)
    t_valid, t_test = df[TIME_COL].quantile([1 - valid_frac - test_frac, 1 - test_frac])
    return Split(df[df[TIME_COL] < t_valid].reset_index(drop=True),
                 df[(df[TIME_COL] >= t_valid) & (df[TIME_COL] < t_test)].reset_index(drop=True),
                 df[df[TIME_COL] >= t_test].reset_index(drop=True))
