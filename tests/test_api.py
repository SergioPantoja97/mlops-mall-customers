import pandas as pd
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


class FakeModel:
    def predict(self, frame):
        assert list(frame.columns) == [
            "gender",
            "age",
            "annual_income_k",
            "spending_score",
        ]
        return [2]


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert "message" in response.json()


def test_predict_returns_segment_and_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(app.state, "model", FakeModel(), raising=False)
    import api.main as api_main

    monkeypatch.setattr(api_main, "MONITORING_DIR", tmp_path)
    response = client.post(
        "/predict",
        json={
            "gender": "Male",
            "age": 28,
            "annual_income_k": 60,
            "spending_score": 80,
        },
    )

    assert response.status_code == 200
    assert response.json()["customer_segment"] == 2
    logged = pd.read_csv(tmp_path / "api_predictions_log.csv")
    assert logged.loc[0, "customer_segment"] == 2


def test_predict_returns_503_when_model_is_unavailable(monkeypatch):
    monkeypatch.setattr(app.state, "model", None, raising=False)
    response = client.post(
        "/predict",
        json={
            "gender": "Male",
            "age": 28,
            "annual_income_k": 60,
            "spending_score": 80,
        },
    )
    assert response.status_code == 503


def test_predict_rejects_invalid_gender(monkeypatch):
    monkeypatch.setattr(app.state, "model", FakeModel(), raising=False)
    response = client.post(
        "/predict",
        json={
            "gender": "unknown",
            "age": 28,
            "annual_income_k": 60,
            "spending_score": 80,
        },
    )
    assert response.status_code == 422


def test_predict_rejects_out_of_range_score(monkeypatch):
    monkeypatch.setattr(app.state, "model", FakeModel(), raising=False)
    response = client.post(
        "/predict",
        json={
            "gender": "Male",
            "age": 28,
            "annual_income_k": 60,
            "spending_score": 101,
        },
    )
    assert response.status_code == 422
