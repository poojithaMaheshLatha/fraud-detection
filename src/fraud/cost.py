"""From probabilities to decisions that minimize dollars lost.

Per transaction:
    flagged      -> pay the review fee (whether or not it's fraud); fraud caught, amount saved
    approved     -> if it was fraud, lose the amount plus a chargeback fee; otherwise nothing

Two policies are compared:
- one global threshold on P(fraud), chosen on validation to minimize total cost;
- the amount-aware rule: flag when P(fraud) x (amount + chargeback fee) > review fee, i.e. when the
  expected loss of approving exceeds the cost of a review. With calibrated probabilities this is the
  Bayes-optimal decision for each transaction, and it needs no tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud.config import Costs


def transaction_costs(y, amount, flag, costs: Costs) -> np.ndarray:
    y, amount, flag = np.asarray(y, bool), np.asarray(amount, float), np.asarray(flag, bool)
    return flag * costs.review_fee + (~flag & y) * (amount + costs.chargeback_fee)


def total_cost(y, amount, flag, costs: Costs) -> float:
    return float(transaction_costs(y, amount, flag, costs).sum())


def amount_aware_flags(p, amount, costs: Costs) -> np.ndarray:
    return np.asarray(p) * (np.asarray(amount) + costs.chargeback_fee) > costs.review_fee


def cost_curve(p, y, amount, costs: Costs, n: int = 200) -> pd.DataFrame:
    p = np.asarray(p, float)
    grid = np.unique(np.concatenate([np.quantile(p, np.linspace(0, 1, n)), np.linspace(0, 1, 101)]))
    rows = []
    for t in grid:
        flag = p >= t
        rows.append({"threshold": float(t), "cost": total_cost(y, amount, flag, costs), "flagged": int(flag.sum())})
    return pd.DataFrame(rows)


def best_threshold(p, y, amount, costs: Costs) -> tuple[float, pd.DataFrame]:
    curve = cost_curve(p, y, amount, costs)
    return float(curve.loc[curve["cost"].idxmin(), "threshold"]), curve


def f1_threshold(p, y) -> float:
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1[:-1])]) if len(thr) else 0.5


def summarize(name: str, y, amount, flag, costs: Costs, baseline_cost: float | None = None) -> dict:
    y, amount, flag = np.asarray(y, bool), np.asarray(amount, float), np.asarray(flag, bool)
    cost = total_cost(y, amount, flag, costs)
    caught = flag & y
    out = {
        "policy": name,
        "total_cost": round(cost, 2),
        "flagged": int(flag.sum()),
        "flag_rate": round(float(flag.mean()), 4),
        "frauds_caught": int(caught.sum()),
        "recall": round(float(caught.sum() / max(y.sum(), 1)), 4),
        "precision": round(float(caught.sum() / max(flag.sum(), 1)), 4),
        "fraud_dollars_caught": round(float(amount[caught].sum()), 2),
        "fraud_dollars_missed": round(float(amount[~flag & y].sum()), 2),
        "review_cost": round(float(flag.sum() * costs.review_fee), 2),
    }
    if baseline_cost:
        out["savings_vs_no_model"] = round(baseline_cost - cost, 2)
        out["savings_pct"] = round(100 * (baseline_cost - cost) / baseline_cost, 1)
    return out


def policy_table(p, y, amount, costs: Costs, t_cost: float, t_f1: float) -> pd.DataFrame:
    """Compare decision policies on the same transactions."""
    p = np.asarray(p, float)
    base = total_cost(y, amount, np.zeros(len(p), bool), costs)
    policies = [
        ("Approve everything (no model)", np.zeros(len(p), bool)),
        ("Review everything", np.ones(len(p), bool)),
        ("Threshold 0.5", p >= 0.5),
        (f"F1-optimal threshold ({t_f1:.3f})", p >= t_f1),
        (f"Cost-optimal threshold ({t_cost:.3f})", p >= t_cost),
        ("Amount-aware rule: p x (amount + fee) > review fee", amount_aware_flags(p, amount, costs)),
    ]
    return pd.DataFrame([summarize(n, y, amount, f, costs, base) for n, f in policies])
