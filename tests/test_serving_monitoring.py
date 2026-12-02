"""Serving (bundle, validation, decisions, reasons), drift monitoring, and the API when FastAPI is installed."""
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from fraud.calibration import choose_calibration
from fraud.config import Costs
from fraud.explain import ablation_contributions, global_importance
from fraud.models import Model
from fraud.monitor import feature_drift, monitor, psi, simulate_drift
from fraud.serving import Predictor, Transaction, friendly, save_bundle


@pytest.fixture(scope="module")
def bundle(prepared, tmp_path_factory):
    sp, fb, X, y = prepared
    m = Model("hist_gb", onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"], X["valid"], y["valid"])
    cal, _ = choose_calibration(m.predict_proba(X["valid"]), y["valid"])
    path = tmp_path_factory.mktemp("model")
    save_bundle(path, m, fb, cal, "amount_aware", 0.05, Costs(), X["train"].median(),
                {"engine": "hist_gb", "last_dt": int(sp.test["TransactionDT"].max())})
    return path


RISKY = {"TransactionAmt": 349, "ProductCD": "C", "card1": 9500, "card6": "credit", "P_emaildomain": "anonymous.com",
         "DeviceType": "mobile", "D1": 0, "card1_n_24h": 4, "card1_secs_since_prev": 600, "transaction_id": "t1"}


def test_bundle_roundtrip_and_prediction(bundle):
    p = Predictor.load(bundle)
    out = p.predict([Transaction(**RISKY), Transaction(TransactionAmt=12.5)])
    assert out[0].transaction_id == "t1" and out[1].transaction_id is None
    assert 0 <= out[0].fraud_probability <= 1 and out[0].decision in ("review", "approve")
    assert len(out[0].reasons) > 0 and all(r.label for r in out[0].reasons)
    assert out[0].expected_loss_if_approved == pytest.approx(out[0].fraud_probability * (349 + 15), abs=0.01)


def test_decision_follows_amount_aware_rule(bundle):
    p = Predictor.load(bundle)
    o = p.predict([Transaction(**RISKY)], explain=False)[0]
    assert (o.decision == "review") == (o.expected_loss_if_approved > o.review_cost)


def test_validation_rejects_bad_input():
    for bad in [{"TransactionAmt": -1}, {"TransactionAmt": 5, "ProductCD": "Z"}, {}, {"TransactionAmt": 5, "V1": [1]},
                {"TransactionAmt": 5, "card4": "unknown-network"}]:
        with pytest.raises(ValidationError):
            Transaction(**bad)
    assert Transaction(TransactionAmt=5, C1=3, V7=0.2, M4="M2").model_extra == {"C1": 3, "V7": 0.2, "M4": "M2"}


def test_missing_bundle_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Train one first"):
        Predictor.load(tmp_path)


def test_friendly_labels():
    assert friendly("card1_n_24h") == "Card transactions in the last 24 hours"
    assert friendly("te_card2").startswith("Historical fraud rate") and friendly("C13") == "Count feature C13"
    assert friendly("ProductCD_freq") == "How common this product type is" and friendly("card4_code") == "Card network"


def test_explanations(prepared):
    sp, fb, X, y = prepared
    m = Model("logistic", onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"])
    imp, method = global_importance(m, X["valid"], y["valid"], n=1500)
    assert method == "permutation_pr_auc" and imp.index[0] in X["valid"].columns
    row = X["test"].iloc[[int(np.argmax(m.predict_proba(X["test"])))]]
    contrib = ablation_contributions(m, row, X["train"].median())
    assert contrib["contribution"].abs().max() > 0


def test_psi_behaviour():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    b = a.copy()
    b[:1700] = np.nan
    assert psi(a, a) == pytest.approx(0, abs=1e-9)
    assert psi(a, a + 1) > 0.25
    assert psi(a, b) > 0.25  # a third of values going missing is an alert


def test_monitor_flags_simulated_drift(prepared):
    sp, fb, X, y = prepared
    m = Model("logistic", onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"])
    pv, pt = m.predict_proba(X["valid"]), m.predict_proba(X["test"])
    top = ["TransactionAmt", "amt_log", "id_01", "id_02", "DeviceType_code", "has_identity", "card1_n_24h"]
    top = [c for c in top if c in X["test"]]
    rep = monitor(X["valid"], pv, sp.test, X["test"], pt, top, score_fn=m.predict_proba, n_slices=2)
    assert len(rep["slices"]) == 2
    assert rep["simulated"]["features_drifting"] >= 2
    _, Xd = simulate_drift(sp.test, X["test"])
    fd = feature_drift(X["test"], Xd, top)
    assert set(fd.loc[fd["psi"] > 0.25, "feature"]) & {"TransactionAmt", "amt_log", "id_01", "id_02"}


def test_api_end_to_end(bundle, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FRAUD_MODEL_DIR", str(bundle))
    from fraud import api

    api._state.clear()
    c = TestClient(api.app)
    assert c.get("/health").json()["model_loaded"] is True
    r = c.post("/predict", json={k: v for k, v in RISKY.items()})
    assert r.status_code == 200 and r.json()["decision"] in ("review", "approve") and r.json()["reasons"]
    assert c.post("/predict", json={"TransactionAmt": -3}).status_code == 422
    b = c.post("/predict/batch", json={"transactions": [RISKY, {"TransactionAmt": 20}]})
    assert b.status_code == 200 and len(b.json()) == 2 and b.json()[1]["reasons"] == []
    assert "Stop the fraud that costs the most" in c.get("/").text
    s = c.get("/api/summary")
    assert s.status_code == 200 and "headline" in s.json()
    assert c.get("/model-info").json()["policy"] == "amount_aware"


@pytest.mark.slow
def test_full_pipeline_demo(paths):
    from fraud.pipeline import run

    R = run("synthetic", n_synthetic=15_000, trials=2, engines=["logistic", "hist_gb"], paths=paths)
    assert (paths.reports / "results.md").read_text().startswith("# Results")
    assert (paths.model / "model.joblib").exists()
    assert len(list(paths.figures.glob("*.png"))) >= 9
    pol = pd.DataFrame(R["policies"])
    assert pol["total_cost"].iloc[5] < pol["total_cost"].iloc[0]  # the deployed-style rule beats no model
    assert R["drift"]["simulated"]["features_drifting"] >= 1


def test_psi_on_binary_flag():
    ref = np.r_[np.ones(230), np.zeros(770)]
    assert psi(ref, ref) == pytest.approx(0, abs=1e-9)
    assert psi(ref, np.zeros(1000)) > 0.25  # the flag stops firing entirely


def test_summary_from_results_and_fallback(tmp_path):
    from fraud.summary import build_summary

    pols = [{"policy": "Approve everything (no model)", "total_cost": 1000.0, "savings_pct": 0.0, "flagged": 0,
             "recall": 0.0, "precision": 0.0},
            {"policy": "Amount-aware rule: p x (amount + fee) > review fee", "total_cost": 250.0, "savings_pct": 75.0,
             "flagged": 40, "recall": 0.8, "precision": 0.4}]
    results = {"data": {"source": "synthetic", "rows": 100, "fraud_rate": 0.035}, "policies": pols,
               "comparison": [{"engine": "logistic", "model": "LR", "test_pr_auc": 0.4, "valid_pr_auc": 0.41},
                              {"engine": "xgboost", "model": "XGB", "test_pr_auc": 0.7, "valid_pr_auc": 0.72}],
               "final": {"test": {"pr_auc": 0.71}}}
    (tmp_path / "pr_curves.png").write_bytes(b"x")
    s = build_summary(results, {"policy": "amount_aware", "engine": "xgboost"}, tmp_path)
    assert s["headline"]["savings_pct"] == 75.0 and s["headline"]["cost_without_model"] == 1000.0
    assert s["headline"]["baseline_pr_auc"] == 0.4 and s["comparison"][0]["model"] == "XGB"
    assert [f["name"] for f in s["figures"]] == ["pr_curves"]
    # a deployed API with no reports folder still answers from the bundle's metadata
    s2 = build_summary(None, {"policy": "amount_aware", "test_policy_cost": pols, "test_metrics": {"pr_auc": 0.7}})
    assert s2["headline"]["savings_pct"] == 75.0 and s2["headline"]["pr_auc"] == 0.7 and s2["figures"] == []
