"""The website's numbers: a compact, display-ready summary of the latest training run.

Built from reports/results.json when it exists, falling back to the model bundle's metadata, so a
deployed API can always show something true about the model it's serving.
"""
from __future__ import annotations

import json
from pathlib import Path

FIGURES = [
    ("pr_curves", "Precision–recall", "How clean the alerts are at each level of fraud caught, per model."),
    ("calibration", "Calibration", "Predicted probability vs. what actually happened, before and after calibration."),
    ("cost_curve", "Cost vs. threshold", "Total business cost at every possible cut-off on the validation period."),
    ("feature_importance", "What drives the model", "The signals the model relies on most."),
    ("segments", "Where fraud gets through", "Share of fraud caught, by product, amount, card history and device."),
    ("drift", "Drift monitoring", "Performance and score stability across recent time slices."),
    ("fraud_over_time", "The time-based split", "Weekly fraud rate, and where training, validation and test begin."),
]


SEGMENTS = ("Product", "Amount", "Card history", "Device")


def _importance(imp) -> list[dict]:
    from fraud.serving import friendly

    if not imp:
        return []
    items = sorted(imp.items(), key=lambda kv: kv[1] or 0, reverse=True)[:10]
    return [{"feature": k, "label": friendly(k), "value": float(v or 0)} for k, v in items]


def _num(v, default=None):
    try:
        return None if v is None else float(v)
    except (TypeError, ValueError):
        return default


def _test_counts(r: dict, chosen: dict | None) -> dict:
    """Size of the test period and how the deployed rule split it (for the waffle and waterfall charts)."""
    split = {d.get("split"): d for d in (r.get("split") or [])}
    rows = (split.get("test") or {}).get("rows")
    rate = (split.get("test") or {}).get("fraud_rate")
    caught = chosen and chosen.get("frauds_caught")
    recall = chosen and chosen.get("recall")
    frauds = round(caught / recall) if caught and recall else (round(rows * rate) if rows and rate else None)
    return {"rows": rows, "frauds": frauds, "caught": caught, "reviews": chosen and chosen.get("flagged"),
            "dollars_caught": _num(chosen and chosen.get("fraud_dollars_caught")),
            "dollars_missed": _num(chosen and chosen.get("fraud_dollars_missed")),
            "review_cost": _num(chosen and chosen.get("review_cost"))}


def build_summary(results: dict | None, meta: dict, figures_dir: Path | None = None) -> dict:
    r = results or {}
    data = r.get("data") or {"source": (meta.get("trained_on") or {}).get("source", "unknown"),
                             "rows": (meta.get("trained_on") or {}).get("rows"), "fraud_rate": None}
    policies = r.get("policies") or meta.get("test_policy_cost") or []
    deployed_key = "Amount-aware" if meta.get("policy") == "amount_aware" else "Cost-optimal"
    none = next((p for p in policies if p["policy"].startswith("Approve everything")), None)
    chosen = next((p for p in policies if p["policy"].startswith(deployed_key)), None)
    comparison = sorted(r.get("comparison") or [], key=lambda m: m.get("test_pr_auc") or 0, reverse=True)
    baseline = next((m for m in comparison if m.get("engine") == "logistic"), None)
    final = (r.get("final") or {}).get("test") or meta.get("test_metrics") or {}
    figures = []
    if figures_dir is not None:
        figures = [{"name": n, "title": t, "caption": c} for n, t, c in FIGURES if (figures_dir / f"{n}.png").exists()]
    return {
        "data": {"source": data.get("source"), "rows": data.get("rows"), "fraud_rate": _num(data.get("fraud_rate"))},
        "costs": meta.get("costs") or r.get("costs"),
        "headline": {
            "savings_pct": _num(chosen and chosen.get("savings_pct")),
            "cost_with_model": _num(chosen and chosen.get("total_cost")),
            "cost_without_model": _num(none and none.get("total_cost")),
            "recall": _num(chosen and chosen.get("recall")),
            "precision": _num(chosen and chosen.get("precision")),
            "reviews": chosen and chosen.get("flagged"),
            "pr_auc": _num(final.get("pr_auc")),
            "baseline_pr_auc": _num(baseline and baseline.get("test_pr_auc")),
        },
        "model": {"engine": meta.get("engine"), "label": (r.get("best_engine") or meta.get("engine")),
                  "imbalance": meta.get("imbalance"), "calibration": meta.get("calibration"),
                  "policy": meta.get("policy"), "threshold": _num(meta.get("threshold")),
                  "version": meta.get("version"), "tracking": r.get("registry")},
        "comparison": [{"model": m["model"], "test_pr_auc": _num(m.get("test_pr_auc")),
                        "valid_pr_auc": _num(m.get("valid_pr_auc"))} for m in comparison],
        "policies": [{k: p.get(k) for k in ("policy", "total_cost", "savings_pct", "flagged", "recall", "precision",
                                            "frauds_caught", "fraud_dollars_caught", "fraud_dollars_missed",
                                            "review_cost")} for p in policies],
        "test": _test_counts(r, chosen),
        "importance": _importance(r.get("importance")),
        "segments": [{k: g.get(k) for k in ("segment", "value", "recall", "frauds", "missed_dollars")}
                     for g in (r.get("segments") or []) if g.get("segment") in SEGMENTS],
        "cost_curve": r.get("cost_curve") or [],
        "drift": {"slices": (r.get("drift") or {}).get("slices") or [],
                  "simulated": (r.get("drift") or {}).get("simulated")},
        "figures": figures,
    }


def load_summary(reports_dir: Path, meta: dict) -> dict:
    path = reports_dir / "results.json"
    results = json.loads(path.read_text()) if path.exists() else None
    return build_summary(results, meta, reports_dir / "figures")
