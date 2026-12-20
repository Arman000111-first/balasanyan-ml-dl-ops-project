import pandas as pd
import pytest

from mlops.core import split_data, make_model, save_model, load_model, evaluate
from mlops.batch import score_batch, predict_prices
from mlops.core import read_data
from fastapi.testclient import TestClient


@pytest.fixture
def data():
    return pd.DataFrame({
        "id": range(40),
        "amount": [float(i % 7) for i in range(40)],
        "category": ["a", "b"] * 20,
        "target": [0, 1] * 20,
        "date": pd.date_range("2025-01-01", periods=40),
    })


def test_temporal_split(data):
    train, test, y_train, y_test = split_data(data, "target", "date", ["id"])
    assert len(train) + len(test) == len(data)
    assert "target" not in train and "date" not in train and "id" not in train
    assert y_train.index.max() < y_test.index.min()


def test_missing_target_rejected(data):
    with pytest.raises(ValueError, match="Target"):
        split_data(data.drop(columns="target"), "target")


def test_roundtrip_and_unseen_category(data, tmp_path):
    X_train, X_test, y_train, y_test = split_data(data, "target", "date", ["id"])
    model = make_model(X_train, trees=5).fit(X_train, y_train)
    path = tmp_path / "model.pkl"
    save_model(model, path)
    loaded = load_model(path)
    assert list(loaded.predict(X_test)) == list(model.predict(X_test))
    changed = X_test.copy()
    changed["category"] = "new"
    assert len(loaded.predict(changed)) == len(changed)
    assert 0 <= evaluate(loaded, X_test, y_test, "classification")["accuracy"] <= 1


def test_batch_top_fraction(data):
    X_train, X_test, y_train, _ = split_data(data, "target", "date", ["id"])
    model = make_model(X_train, trees=5).fit(X_train, y_train)
    batch = X_test.assign(id=range(len(X_test)))
    result = score_batch(model, batch, "id")
    assert list(result.columns) == ["id", "risk", "top_20pct"]
    assert result.top_20pct.sum() == 2
    assert result.risk.between(0, 1).all()


def test_batch_regression(data):
    X_train, X_test, y_train, _ = split_data(data, "target", "date", ["id"], "regression")
    model = make_model(X_train, "regression", trees=5).fit(X_train, y_train)
    result = predict_prices(model, X_test.assign(id=range(len(X_test))), "id")
    assert list(result.columns) == ["id", "prediction"]
    assert len(result) == len(X_test)


def test_read_and_prepare_local_csv(data, tmp_path, monkeypatch):
    path = tmp_path / "sample.csv"
    data.to_csv(path, index=False)
    monkeypatch.setenv("LOCAL_CSV", str(path))
    loaded = read_data()
    X_train, X_test, y_train, y_test = split_data(loaded, "target", "date", ["id"])
    assert len(X_train) + len(X_test) == len(data)
    assert len(y_train) == len(X_train) and len(y_test) == len(X_test)


def test_predict_endpoint(data, tmp_path, monkeypatch):
    from mlops.api import app

    X_train, X_test, y_train, _ = split_data(data, "target", "date", ["id"])
    model = make_model(X_train, trees=5).fit(X_train, y_train)
    path = tmp_path / "model.pkl"
    save_model(model, path)
    monkeypatch.setenv("MODEL_PATH", str(path))
    features = X_test.iloc[0].to_dict()
    with TestClient(app) as client:
        response = client.post("/predict", json={"features": features})
        assert response.status_code == 200
        assert response.json()["prediction"] == model.predict(X_test.iloc[[0]])[0]
        assert client.post("/predict", json={"features": {}}).status_code == 422
