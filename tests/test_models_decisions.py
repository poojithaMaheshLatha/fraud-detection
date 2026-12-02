"""Models learn, calibration improves probabilities, and the cost logic does what the business asked."""
import numpy as np
import pytest

from fraud.calibration import Calibrator, choose_calibration
from fraud.config import Costs
from fraud.cost import amount_aware_flags, best_threshold, policy_table, total_cost, transaction_costs
from fraud.models import Model, available_engines, evaluate, recall_at_precision, tune


@pytest.fixture(scope="module")
def fitted(prepared):
    sp, fb, X, y = prepared
    m = Model("hist_gb", imbalance="weights", onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"], X["valid"], y["valid"])
    return m


def test_engines_listed():
    assert {"logistic", "hist_gb"} <= set(available_engines())


def test_boosting_beats_baseline_and_chance():
    """Needs enough test-period fraud for PR-AUC to be stable, so it uses a larger sample than other tests."""
    from fraud.data import make_synthetic, time_split
    from fraud.features import FeatureBuilder, build_all

    sp = time_split(build_all(make_synthetic(50_000, seed=11)))
    fb = FeatureBuilder().fit(sp.train)
    X = {k: fb.transform(getattr(sp, k)) for k in ("train", "valid", "test")}
    y = {k: getattr(sp, k)["isFraud"].to_numpy() for k in X}
    base = Model("logistic", onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"])
    # unweighted: with sklearn's booster, class weights make early stopping erratic (the pipeline picks the
    # imbalance strategy on validation for exactly this reason)
    gbm = Model("hist_gb", imbalance="none").fit(X["train"], y["train"], X["valid"], y["valid"])
    pb, pg = base.predict_proba(X["test"]), gbm.predict_proba(X["test"])
    rate = y["test"].mean()
    assert evaluate(y["test"], pb)["pr_auc"] > 3 * rate
    assert evaluate(y["test"], pg)["pr_auc"] > evaluate(y["test"], pb)["pr_auc"]


@pytest.mark.parametrize("strategy", ["none", "weights", "undersample"])
def test_imbalance_strategies_run(prepared, strategy):
    sp, fb, X, y = prepared
    m = Model("logistic", imbalance=strategy, onehot_cols=fb.onehot_columns()).fit(X["train"], y["train"])
    p = m.predict_proba(X["valid"])
    assert p.shape == (len(X["valid"]),) and np.all((p >= 0) & (p <= 1))


def test_tuning_returns_params(prepared):
    sp, fb, X, y = prepared
    out = tune("logistic", X["train"], y["train"], X["valid"], y["valid"], n_trials=2, onehot_cols=fb.onehot_columns())
    assert "C" in out["best_params"] and len(out["trials"]) == 2


def test_calibration_fixes_weighted_probabilities(prepared, fitted):
    sp, fb, X, y = prepared
    raw_v, raw_t = fitted.predict_proba(X["valid"]), fitted.predict_proba(X["test"])
    cal, table = choose_calibration(raw_v, y["valid"])
    assert cal.method in ("platt", "isotonic")
    assert table.loc[0, "brier"] <= table.loc[table["method"] == "none", "brier"].item()
    # class weights inflate scores; calibrated mean should be much closer to the true fraud rate
    rate = y["test"].mean()
    assert abs(cal.transform(raw_t).mean() - rate) < abs(raw_t.mean() - rate)


def test_calibrators_are_monotone():
    p = np.linspace(0.01, 0.99, 200)
    y = (np.random.default_rng(0).random(200) < p).astype(int)
    for m in ("platt", "isotonic"):
        q = Calibrator(m).fit(p, y).transform(p)
        assert np.all(np.diff(q) >= -1e-12)


def test_cost_arithmetic():
    c = Costs(review_fee=10, chargeback_fee=15)
    y = np.array([1, 1, 0, 0])
    amt = np.array([100.0, 50.0, 20.0, 30.0])
    flag = np.array([True, False, True, False])
    # caught fraud: review fee; missed fraud: 50 + 15; false alarm: review fee; clean approve: 0
    assert transaction_costs(y, amt, flag, c).tolist() == [10, 65, 10, 0]
    assert total_cost(y, amt, flag, c) == 85


def test_amount_aware_rule():
    c = Costs(review_fee=10, chargeback_fee=15)
    # 10% fraud chance: worth reviewing a $200 purchase (expected loss 21.5) but not a $50 one (6.5)
    assert amount_aware_flags([0.1, 0.1], [200, 50], c).tolist() == [True, False]


def test_cost_optimal_threshold_beats_fixed_ones(prepared, fitted):
    sp, fb, X, y = prepared
    cal, _ = choose_calibration(fitted.predict_proba(X["valid"]), y["valid"])
    pv = cal.transform(fitted.predict_proba(X["valid"]))
    amt = sp.valid["TransactionAmt"].to_numpy()
    t, curve = best_threshold(pv, y["valid"], amt, Costs())
    assert curve["cost"].min() <= total_cost(y["valid"], amt, pv >= 0.5, Costs())
    table = policy_table(pv, y["valid"], amt, Costs(), t, 0.5)
    assert table.loc[4, "total_cost"] == pytest.approx(curve["cost"].min())
    assert table.loc[4, "total_cost"] < table.loc[0, "total_cost"]  # better than no model


def test_recall_at_precision():
    y = np.array([1, 1, 0, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.2, 0.1])
    assert recall_at_precision(y, p, 0.75) == pytest.approx(1.0)  # top 4: 3 fraud, precision .75
    assert recall_at_precision(y, p, 1.0) == pytest.approx(2 / 3)
