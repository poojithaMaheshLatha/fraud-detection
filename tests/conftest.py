import pytest

from fraud.config import get_paths


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_WORKDIR", str(tmp_path))
    return get_paths()


@pytest.fixture(scope="session")
def raw():
    from fraud.data import make_synthetic

    return make_synthetic(20_000, seed=7)


@pytest.fixture(scope="session")
def prepared(raw):
    from fraud.data import time_split
    from fraud.features import FeatureBuilder, build_all

    sp = time_split(build_all(raw))
    fb = FeatureBuilder().fit(sp.train)
    X = {k: fb.transform(getattr(sp, k)) for k in ("train", "valid", "test")}
    y = {k: getattr(sp, k)["isFraud"].to_numpy() for k in X}
    return sp, fb, X, y
