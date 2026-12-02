"""The whole project in order: data -> features -> models -> calibration -> cost decisions -> explanations ->
error analysis -> drift -> tracking -> model bundle -> report."""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, precision_recall_curve

from fraud import plotting as plot
from fraud.calibration import choose_calibration, reliability
from fraud.config import AMOUNT, REPO_ROOT, TARGET, TIME_COL, Costs, Paths, get_paths
from fraud.cost import best_threshold, f1_threshold, policy_table, total_cost
from fraud.data import load_ieee, make_synthetic, time_split
from fraud.errors import missed_vs_caught, segment_report
from fraud.explain import global_importance, local_explanation
from fraud.features import FeatureBuilder, build_all
from fraud.io import write_table
from fraud.models import IMBALANCE, Model, available_engines, evaluate, tune
from fraud.monitor import MONITOR_ALWAYS, evidently_report, monitor
from fraud.report import build as build_report
from fraud.serving import save_bundle
from fraud.tracking import Tracker

LABELS = {"logistic": "Logistic regression (baseline)", "hist_gb": "sklearn HistGradientBoosting",
          "lightgbm": "LightGBM", "xgboost": "XGBoost", "catboost": "CatBoost"}


def _step(msg: str, t0: float) -> None:
    print(f"\n[{time.time() - t0:6.0f}s] {msg}", flush=True)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    if isinstance(o, pd.Series):
        return o.to_dict()
    return str(o)


def run(source: str = "synthetic", n_synthetic: int = 80_000, sample_frac: float = 1.0, trials: int = 8,
        engines: list[str] | None = None, costs: Costs | None = None, paths: Paths | None = None) -> dict:
    t0 = time.time()
    paths = paths or get_paths()
    costs = costs or Costs()
    figs = paths.figures
    R: dict = {"costs": costs.as_dict()}

    # ---------------------------------------------------------------- 1. data
    _step("1/9 Loading data", t0)
    df = make_synthetic(n_synthetic) if source == "synthetic" else load_ieee(paths.raw, sample_frac)
    R["data"] = {"source": source, "rows": len(df), "columns": df.shape[1], "fraud_rate": float(df[TARGET].mean())}
    print(f"  {len(df):,} transactions, {df.shape[1]} columns, fraud rate {df[TARGET].mean():.2%}")

    # ---------------------------------------------------------------- 2. features + split + EDA
    _step("2/9 History features, time split, EDA", t0)
    full = build_all(df)
    sp = time_split(full)
    R["split"] = sp.summary()
    print(sp.summary().to_string(index=False))
    cat_like = [c for c in ["card1", "card2", "addr1", "P_emaildomain", "DeviceInfo", "id_31", "uid"] if c in sp.train]
    R["eda"] = {"cardinality": {c: int(sp.train[c].nunique()) for c in cat_like},
                "most_missing": df.isna().mean().sort_values(ascending=False).head(10).round(3).to_dict()}
    plot.fraud_over_time(full, TIME_COL, TARGET, figs / "fraud_over_time.png",
                         {"valid": sp.valid[TIME_COL].min(), "test": sp.test[TIME_COL].min()})
    plot.missingness(df, figs / "missingness.png")
    write_table(full, paths.interim / "transactions_features")

    fb = FeatureBuilder().fit(sp.train)
    X = {k: fb.transform(getattr(sp, k)) for k in ("train", "valid", "test")}
    y = {k: getattr(sp, k)[TARGET].to_numpy() for k in X}
    amt = {k: getattr(sp, k)[AMOUNT].to_numpy() for k in X}
    oh = fb.onehot_columns()
    print(f"  {X['train'].shape[1]} model features")

    # ---------------------------------------------------------------- 3. baseline + comparison
    _step("3/9 Baseline and model comparison", t0)
    engines = engines or available_engines()
    comp, test_scores = [], {}
    for e in engines:
        m = Model(e, imbalance="weights", onehot_cols=oh).fit(X["train"], y["train"], X["valid"], y["valid"])
        pv, pt = m.predict_proba(X["valid"]), m.predict_proba(X["test"])
        mv, mt = evaluate(y["valid"], pv), evaluate(y["test"], pt)
        comp.append({"engine": e, "model": LABELS[e], "valid_pr_auc": mv["pr_auc"], "test_pr_auc": mt["pr_auc"],
                     "test_roc_auc": mt["roc_auc"], "test_recall_at_p50": mt["recall_at_p50"],
                     "fit_seconds": m.fit_seconds_})
        test_scores[LABELS[e]] = pt
        print(f"  {LABELS[e]:32s} PR-AUC valid {mv['pr_auc']:.4f}  test {mt['pr_auc']:.4f}  ({m.fit_seconds_}s)")
    comp_df = pd.DataFrame(comp)
    R["comparison"] = comp_df
    plot.model_comparison(comp_df, figs / "model_comparison.png")
    curves = {}
    for name, p in test_scores.items():
        prec, rec, _ = precision_recall_curve(y["test"], p)
        curves[name] = (rec, prec)
    plot.pr_curves(curves, float(y["test"].mean()), figs / "pr_curves.png")
    trees = comp_df[comp_df["engine"] != "logistic"]
    best_engine = trees.sort_values("valid_pr_auc", ascending=False)["engine"].iloc[0]
    R["best_engine"] = LABELS[best_engine]

    # ---------------------------------------------------------------- 4. imbalance strategies
    _step(f"4/9 Imbalance strategies on {LABELS[best_engine]}", t0)
    imb = []
    for strat in IMBALANCE:
        m = Model(best_engine, imbalance=strat, onehot_cols=oh).fit(X["train"], y["train"], X["valid"], y["valid"])
        imb.append({"strategy": strat, "valid_pr_auc": evaluate(y["valid"], m.predict_proba(X["valid"]))["pr_auc"],
                    "test_pr_auc": evaluate(y["test"], m.predict_proba(X["test"]))["pr_auc"]})
        print(f"  {strat:12s} PR-AUC valid {imb[-1]['valid_pr_auc']:.4f}  test {imb[-1]['test_pr_auc']:.4f}")
    imb_df = pd.DataFrame(imb)
    R["imbalance"] = imb_df
    best_imb = imb_df.sort_values("valid_pr_auc", ascending=False)["strategy"].iloc[0]
    R["best_imbalance"] = best_imb

    # ---------------------------------------------------------------- 5. tuning
    _step(f"5/9 Tuning {LABELS[best_engine]} ({trials} trials)", t0)
    tuned = tune(best_engine, X["train"], y["train"], X["valid"], y["valid"], n_trials=trials,
                 imbalance=best_imb, onehot_cols=oh)
    default_valid = float(imb_df.loc[imb_df["strategy"] == best_imb, "valid_pr_auc"].iloc[0])
    best_trial = max((t["pr_auc"] for t in tuned["trials"]), default=0)
    params = tuned["best_params"] if best_trial >= default_valid else {}
    if not params:
        tuned["best_params"] = "defaults (no trial beat them)"
    R["tuning"] = tuned
    final = Model(best_engine, params, best_imb, oh).fit(X["train"], y["train"], X["valid"], y["valid"])
    raw = {k: final.predict_proba(X[k]) for k in X}
    R["final"] = {"engine": best_engine, "params": params, "imbalance": best_imb,
                  "valid": evaluate(y["valid"], raw["valid"]), "test": evaluate(y["test"], raw["test"])}
    print(f"  method {tuned['method']}; final PR-AUC valid {R['final']['valid']['pr_auc']}, test {R['final']['test']['pr_auc']}")

    # ---------------------------------------------------------------- 6. calibration + costs
    _step("6/9 Calibration and cost-optimal decisions", t0)
    cal, cal_table = choose_calibration(raw["valid"], y["valid"])
    p = {k: cal.transform(raw[k]) for k in raw}
    R["calibration"] = {"method": cal.method, "table": cal_table,
                        "test_brier_raw": round(float(brier_score_loss(y["test"], raw["test"])), 5),
                        "test_brier_calibrated": round(float(brier_score_loss(y["test"], p["test"])), 5)}
    plot.calibration(reliability(raw["test"], y["test"]), reliability(p["test"], y["test"]), cal.method,
                     figs / "calibration.png")
    t_cost, curve = best_threshold(p["valid"], y["valid"], amt["valid"], costs)
    c = curve[curve["threshold"] > 0].sort_values("threshold")
    keep = np.unique(np.searchsorted(c["threshold"].to_numpy(), np.geomspace(c["threshold"].min(), 1, 90)).clip(0, len(c) - 1))
    R["cost_curve"] = c.iloc[keep][["threshold", "cost", "flagged"]].round(6)
    t_f1 = f1_threshold(p["valid"], y["valid"])
    base_valid = total_cost(y["valid"], amt["valid"], np.zeros(len(p["valid"]), bool), costs)
    plot.cost_curve(curve, t_cost, base_valid, figs / "cost_curve.png")
    val_pol = policy_table(p["valid"], y["valid"], amt["valid"], costs, t_cost, t_f1)
    aware_valid, thr_valid = val_pol["total_cost"].iloc[5], val_pol["total_cost"].iloc[4]
    deployed = "amount_aware" if aware_valid <= thr_valid else "threshold"
    test_pol = policy_table(p["test"], y["test"], amt["test"], costs, t_cost, t_f1)
    R["policies"] = test_pol
    R["threshold"] = t_cost
    R["deployed_policy"] = ("Amount-aware rule: review when P(fraud) x (amount + chargeback fee) > review fee"
                            if deployed == "amount_aware" else f"Single threshold {t_cost:.3f}")
    R["policy_note"] = (f"On validation the amount-aware rule cost ${aware_valid:,.0f} vs ${thr_valid:,.0f} for the "
                        f"best single threshold, so it was deployed." if deployed == "amount_aware" else
                        f"On validation the best single threshold cost ${thr_valid:,.0f} vs ${aware_valid:,.0f} for "
                        "the amount-aware rule, so the threshold was deployed.")
    plot.policy_costs(test_pol, figs / "policy_costs.png")
    print(test_pol[["policy", "total_cost", "flagged", "recall", "precision"]].to_string(index=False))
    flags_test = (p["test"] * (amt["test"] + costs.chargeback_fee) > costs.review_fee) if deployed == "amount_aware" \
        else p["test"] >= t_cost

    # ---------------------------------------------------------------- 7. explanations + errors
    _step("7/9 Explanations and error analysis", t0)
    imp, method = global_importance(final, X["test"], y["test"])
    R["importance_method"], R["importance"] = method, imp.head(25).round(6)
    plot.importance(imp, method, figs / "feature_importance.png")
    reference = X["train"].median()
    examples = []
    yt = y["test"].astype(bool)
    picks = [("Caught fraud", np.flatnonzero(yt & flags_test), "p"),
             ("Missed fraud", np.flatnonzero(yt & ~flags_test), "amt"),
             ("False alarm", np.flatnonzero(~yt & flags_test), "p")]
    for label, idx, key in picks:
        if len(idx) == 0:
            continue
        i = idx[np.argmax(p["test"][idx] if key == "p" else amt["test"][idx])]
        examples.append({"label": label, "amount": float(amt["test"][i]), "probability": float(p["test"][i]),
                         "reasons": local_explanation(final, X["test"].iloc[[i]], reference, cal.transform)})
    R["examples"] = examples
    seg = segment_report(sp.test, flags_test)
    R["segments"] = seg
    R["missed_vs_caught"] = missed_vs_caught(sp.test, flags_test).reset_index(names="feature")
    plot.segments(seg, figs / "segments.png")

    # ---------------------------------------------------------------- 8. drift
    _step("8/9 Drift monitoring", t0)
    top = list(dict.fromkeys(list(imp.index[:15]) + [c for c in MONITOR_ALWAYS if c in X["test"]]))
    mon = monitor(X["valid"], p["valid"], sp.test, X["test"], p["test"], top,
                  score_fn=lambda Xd: cal.transform(final.predict_proba(Xd)))
    R["drift"] = {"slices": mon["slices"], "simulated": {k: v for k, v in mon["simulated"].items() if k != "top"}}
    R["drift"]["evidently"] = evidently_report(X["valid"][top], X["test"][top], paths.reports / "drift_report.html")
    plot.drift(mon["slices"], figs / "drift.png")
    print(mon["slices"].to_string(index=False))

    # ---------------------------------------------------------------- 9. bundle + tracking + report
    _step("9/9 Model bundle, experiment tracking, report", t0)
    meta = {"engine": best_engine, "params": params, "imbalance": best_imb, "calibration": cal.method,
            "test_metrics": R["final"]["test"], "n_features": X["train"].shape[1],
            "test_policy_cost": test_pol.to_dict(orient="records"),
            "trained_on": {"source": source, "rows": len(df), "train_rows": len(sp.train),
                           "train_days": [int(sp.train[TIME_COL].min() // 86400), int(sp.train[TIME_COL].max() // 86400)]},
            "last_dt": int(full[TIME_COL].max())}
    save_bundle(paths.model, final, fb, cal, deployed, t_cost, costs, reference, meta)
    with Tracker(paths.root) as tr:
        tr.log_params({"source": source, "engine": best_engine, "imbalance": best_imb, "calibration": cal.method,
                       "policy": deployed, "threshold": round(t_cost, 5), **costs.as_dict(),
                       **{f"param_{k}": v for k, v in params.items()}})
        tr.log_metrics({"valid": R["final"]["valid"], "test": R["final"]["test"]})
        tr.log_metrics({"test_cost": float(test_pol["total_cost"].iloc[5 if deployed == "amount_aware" else 4]),
                        "test_savings_pct": float(test_pol["savings_pct"].iloc[5 if deployed == "amount_aware" else 4])})
        for r in comp:
            tr.log_metrics({f"compare_{r['engine']}_valid_pr_auc": r["valid_pr_auc"],
                            f"compare_{r['engine']}_test_pr_auc": r["test_pr_auc"]})
        R["registry"] = tr.register_model(paths.model, REPO_ROOT / "src" / "fraud")
        R["tracking"] = tr.status
        (paths.reports / "results.json").write_text(json.dumps(R, indent=2, default=_json_default))
        (paths.reports / "results.md").write_text(build_report(json.loads(json.dumps(R, default=_json_default))))
        tr.log_artifacts(paths.reports)
    print(f"\nDone in {time.time() - t0:.0f}s.\n  Report: {paths.reports / 'results.md'}\n  Model:  {paths.model}"
          f"\n  Tracking: {R['tracking']} · registry: {R['registry']}")
    return R
