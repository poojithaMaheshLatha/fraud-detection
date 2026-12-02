"""Write reports/results.md from the results dict: every table and number fills in automatically."""
from __future__ import annotations

import pandas as pd


def md_table(df: pd.DataFrame, cols: list[str] | None = None, rename: dict | None = None) -> str:
    d = df[cols] if cols else df
    d = d.rename(columns=rename or {})

    def fmt(v):
        if isinstance(v, float):
            if v != v:
                return "–"
            return f"{v:,.4f}" if abs(v) < 1 else f"{v:,.2f}"
        if isinstance(v, int):
            return f"{v:,}"
        return str(v)

    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def build(R: dict) -> str:
    L: list[str] = []
    add = L.append
    data = R["data"]
    add("# Results\n")
    if data["source"] == "synthetic":
        add("> **Synthetic demo data** with the same columns as IEEE-CIS. It exercises the full pipeline; "
            "run `fraud train` on the real Kaggle data for real results.\n")
    add(f"Data: {data['source']}, {data['rows']:,} transactions, {data['columns']} columns, "
        f"fraud rate {data['fraud_rate']:.2%}. Costs: review fee ${R['costs']['review_fee']:.0f} per flagged "
        f"transaction; a missed fraud costs its amount plus a ${R['costs']['chargeback_fee']:.0f} chargeback fee.\n")

    add("## 1. Time-based split\n")
    add("Fraud patterns drift, so the model trains on the past, is tuned on the next period, and is tested on the "
        "most recent one. A random split would let it learn from the future and overstate performance.\n")
    add(md_table(pd.DataFrame(R["split"])))
    add("\n![](figures/fraud_over_time.png)\n")
    add("High-cardinality categoricals (unique values in training): "
        + ", ".join(f"`{k}` {v:,}" for k, v in R["eda"]["cardinality"].items()) + ".\n")

    add("## 2. Model comparison (PR-AUC is the primary metric)\n")
    add(f"With {data['fraud_rate']:.1%} fraud, accuracy is meaningless (approve everything: {1 - data['fraud_rate']:.1%} "
        "accurate) and ROC-AUC looks flattering because it rewards ranking the huge pile of easy negatives. "
        "PR-AUC measures what matters: how clean the alerts are at each level of fraud caught.\n")
    add(md_table(pd.DataFrame(R["comparison"]),
                 ["model", "valid_pr_auc", "test_pr_auc", "test_roc_auc", "test_recall_at_p50", "fit_seconds"],
                 {"valid_pr_auc": "PR-AUC (valid)", "test_pr_auc": "PR-AUC (test)", "test_roc_auc": "ROC-AUC (test)",
                  "test_recall_at_p50": "Recall @ 50% precision", "fit_seconds": "Fit (s)"}))
    add("\n![](figures/model_comparison.png)\n\n![](figures/pr_curves.png)\n")

    add(f"## 3. Imbalance handling ({R['best_engine']})\n")
    add(md_table(pd.DataFrame(R["imbalance"]), ["strategy", "valid_pr_auc", "test_pr_auc"],
                 {"valid_pr_auc": "PR-AUC (valid)", "test_pr_auc": "PR-AUC (test)"}))
    add(f"\nChosen: **{R['best_imbalance']}**. Undersampling throws away information; class weights keep every "
        "legitimate transaction while making fraud count more. Either way, the probabilities are distorted, which is "
        "why calibration comes next.\n")

    t = R["tuning"]
    add(f"## 4. Tuning\n\n{t['method'].replace('_', ' ')} over {len(t['trials'])} trials on validation PR-AUC. "
        f"Best parameters: `{t['best_params']}`. Final model PR-AUC: validation {R['final']['valid']['pr_auc']}, "
        f"test **{R['final']['test']['pr_auc']}**.\n")

    add("## 5. Calibration\n")
    add(md_table(pd.DataFrame(R["calibration"]["table"])))
    add(f"\nChosen: **{R['calibration']['method']}**. Test Brier score {R['calibration']['test_brier_raw']} → "
        f"{R['calibration']['test_brier_calibrated']}.\n\n![](figures/calibration.png)\n")

    add("## 6. Decisions that minimize cost (test period)\n")
    add("Thresholds are chosen on validation and applied, untouched, to the test period.\n")
    add(md_table(pd.DataFrame(R["policies"]),
                 ["policy", "total_cost", "savings_pct", "flagged", "recall", "precision", "fraud_dollars_missed"],
                 {"total_cost": "Total cost ($)", "savings_pct": "Saved vs no model (%)", "flagged": "Reviews",
                  "fraud_dollars_missed": "Fraud $ missed"}))
    add(f"\nDeployed policy: **{R['deployed_policy']}**. {R['policy_note']}\n")
    add("\n![](figures/policy_costs.png)\n\n![](figures/cost_curve.png)\n")

    add(f"## 7. What drives the model ({R['importance_method'].replace('_', ' ')})\n")
    add("![](figures/feature_importance.png)\n")
    add("Example explanations from the test period:\n")
    for ex in R["examples"]:
        reasons = "; ".join(f"`{r['feature']}` {'↑' if r['contribution'] > 0 else '↓'}" for r in ex["reasons"][:4])
        add(f"- **{ex['label']}** (${ex['amount']:,.2f}, P(fraud) = {ex['probability']:.3f}): {reasons}")
    add("")

    add("## 8. Error analysis: where fraud gets through\n")
    seg = pd.DataFrame(R["segments"])
    if len(seg):
        worst = seg.sort_values("missed_dollars", ascending=False).head(10)
        add(md_table(worst, ["segment", "value", "frauds", "recall", "precision", "missed_dollars", "share_of_missed_dollars"],
                     {"missed_dollars": "Missed $", "share_of_missed_dollars": "Share of missed $"}))
    add("\n![](figures/segments.png)\n")
    mc = pd.DataFrame(R["missed_vs_caught"])
    add("Typical values, caught vs. missed fraud:\n")
    add(md_table(mc, ["feature", "caught_median", "missed_median"]))
    add("")

    add("## 9. Drift monitoring\n")
    add("Reference: the validation period (what the deployed model was calibrated on). Current: test period, in slices. "
        "Watched features: the 15 most important plus amount, identity presence and card velocity.\n")
    add(md_table(pd.DataFrame(R["drift"]["slices"])))
    sim = R["drift"].get("simulated")
    if sim:
        add(f"\nSimulated incident (amounts +40% and a device-fingerprinting outage: identity data missing for all traffic): score PSI "
            f"**{sim['score_psi']}**, {sim['features_drifting']} top features with PSI > 0.25, PR-AUC {sim['pr_auc']}. "
            "This is the kind of shift the monitor should alert on.\n")
    add(f"Evidently report: {R['drift']['evidently']}\n\n![](figures/drift.png)\n")

    add("## 10. What I'd do differently in production\n")
    add("- **Label delay.** Chargebacks arrive weeks later, so recent performance is unknown; monitor score and "
        "feature drift immediately and performance once labels land.\n"
        "- **Feature store.** History features must be computed identically online and offline; serve them from a "
        "low-latency store keyed by card and client.\n"
        "- **Feedback loop.** Reviewed transactions get labels faster than approved ones, which biases retraining; "
        "keep a small random audit sample of approvals.\n"
        "- **Costs aren't fixed.** Review capacity is limited; with a daily budget, rank by expected loss instead of "
        "using a fixed rule.\n"
        "- **Retraining.** Retrain on a schedule and when drift alerts fire, with the same time-based validation.\n")
    add(f"\n_Tracking: {R['tracking']}. Model registry: {R['registry']}._\n")
    return "\n".join(L)
