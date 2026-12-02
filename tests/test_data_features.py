"""Data shape, the time split, and, most importantly, that no feature can see the future or the label."""
import numpy as np
import pandas as pd

from fraud.config import AMOUNT, ID_COL, TARGET, TIME_COL
from fraud.data import make_synthetic, select_v_columns, time_split
from fraud.features import FeatureBuilder, add_basic_features, add_history_features, build_all


def test_synthetic_looks_like_ieee(raw):
    for c in [ID_COL, TIME_COL, TARGET, AMOUNT, "ProductCD", "card1", "card4", "P_emaildomain", "D1", "C1", "V1",
              "M4", "DeviceType", "id_01"]:
        assert c in raw
    assert 0.02 < raw[TARGET].mean() < 0.06
    assert raw[TIME_COL].is_monotonic_increasing and raw[ID_COL].is_unique


def test_time_split_is_ordered_and_complete(raw):
    sp = time_split(raw)
    assert sp.train[TIME_COL].max() <= sp.valid[TIME_COL].min()
    assert sp.valid[TIME_COL].max() <= sp.test[TIME_COL].min()
    assert len(sp.train) + len(sp.valid) + len(sp.test) == len(raw)
    assert set(sp.summary()["split"]) == {"train", "valid", "test"}


def test_history_features_never_look_ahead(raw):
    """Changing or deleting *future* transactions must not change any earlier row's features."""
    base = add_history_features(add_basic_features(raw))
    cut = raw[TIME_COL].quantile(0.6)
    future = raw[TIME_COL] > cut
    altered = raw.copy()
    altered.loc[future, AMOUNT] *= 7
    altered = altered.drop(altered[future].sample(frac=0.5, random_state=0).index)
    alt = add_history_features(add_basic_features(altered))
    cols = [c for c in base if c.startswith(("card1_", "uid_"))]
    past_ids = raw.loc[~future, ID_COL]
    a = base.set_index(ID_COL).loc[past_ids, cols]
    b = alt.set_index(ID_COL).loc[past_ids, cols]
    pd.testing.assert_frame_equal(a, b)


def test_history_features_are_correct_on_a_tiny_example():
    df = pd.DataFrame({ID_COL: [1, 2, 3, 4], TIME_COL: [0, 100, 90_000, 90_050], AMOUNT: [10.0, 30.0, 20.0, 40.0],
                       "card1": [5, 5, 5, 6], TARGET: 0, "D1": 0.0, "addr1": 1.0})
    out = add_history_features(add_basic_features(df)).set_index(ID_COL)
    assert out["card1_n_before"].tolist() == [0, 1, 2, 0]
    assert np.isnan(out.loc[1, "card1_secs_since_prev"]) and out.loc[2, "card1_secs_since_prev"] == 100
    assert out.loc[3, "card1_amt_mean_before"] == 20.0  # mean of 10 and 30
    assert out["card1_n_24h"].tolist() == [0, 1, 0, 0]  # tx 3 is >24h after tx 2


def test_encoders_are_fit_on_train_only_and_target_encoding_is_out_of_fold(prepared):
    sp, fb, X, y = prepared
    assert list(X["train"].columns) == list(X["test"].columns) == fb.feature_names
    # out-of-fold: a training row's encoding doesn't come from its own label
    full_fit = X["train"]["te_card1"].corr(pd.Series(y["train"], index=X["train"].index))
    assert full_fit < 0.6
    # unseen categories in test fall back to the prior, not to an error
    unseen = sp.test.copy()
    unseen["card1"] = 999_999
    enc = fb.transform(unseen)
    assert np.allclose(enc["te_card1"], fb.prior_)
    assert (enc["card1_freq"] == 0).all()


def test_select_v_columns_drops_sparse_and_duplicate():
    rng = np.random.default_rng(0)
    a = rng.normal(size=1000)
    df = pd.DataFrame({"V1": a, "V2": a * 2 + 0.001, "V3": rng.normal(size=1000), "V4": np.nan})
    keep = select_v_columns(df)
    assert "V4" not in keep and len({"V1", "V2"} & set(keep)) == 1 and "V3" in keep


def test_feature_build_handles_missing_identity():
    df = make_synthetic(3000, seed=3)
    df.loc[:, "DeviceType"] = None
    out = build_all(df)
    assert (out["has_identity"] == 0).all()
    assert FeatureBuilder().fit(time_split(out).train).transform(out).notna().any().all()
