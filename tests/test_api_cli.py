import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churnops.cli import main
from churnops.serving.app import create_app

REQ = json.loads((Path(__file__).parent.parent / "examples" / "request.json").read_text())


@pytest.fixture
def client(bundle):
    with TestClient(create_app(str(bundle[0]))) as c:
        yield c


def test_health_and_model(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json()["model_version"] == "v0001"
    assert client.get("/v1/model").json()["threshold"] > 0


def test_predict_orders_risk_sensibly(client, caplog):
    caplog.set_level("INFO", logger="churnops.predictions")
    r = client.post("/v1/predict", json=REQ)
    assert r.status_code == 200
    risky, safe = r.json()["predictions"]
    assert risky["customer_id"] == "C-1001" and risky["churn_probability"] > safe["churn_probability"]
    assert risky["flag_for_retention"] and not safe["flag_for_retention"]
    logged = [json.loads(m) for m in caplog.messages if '"prediction"' in m]
    assert len(logged) == 2 and logged[0]["model_version"] == "v0001" and "features" in logged[0]


def test_predict_validation(client):
    assert client.post("/v1/predict", json={"instances": []}).status_code == 422
    bad = {"instances": [{**REQ["instances"][0], "plan": "platinum"}]}
    assert client.post("/v1/predict", json=bad).status_code == 422
    assert client.post("/v1/predict", json={**REQ, "customer_ids": ["only-one"]}).status_code == 422


def test_metrics_endpoint(client):
    client.post("/v1/predict", json=REQ)
    assert "churn_predictions_total" in client.get("/metrics").text


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)  # keep test output out of the CI job summary
    assert main(["generate", "--out", "train.parquet", "--n", "8000", "--months", "8", "--seed", "2"]) == 0
    assert main(["train", "--data", "train.parquet", "--trials", "3", "--no-mlflow"]) == 0
    assert main(["gate", "--candidate", "v0001", "--data", "train.parquet", "--promote"]) == 0
    assert main(["generate", "--out", "ok.parquet", "--n", "2000", "--months", "1", "--seed", "3"]) == 0
    assert main(["monitor", "--data", "ok.parquet"]) == 0
    assert main(["generate", "--out", "drift.parquet", "--n", "2000", "--months", "1", "--seed", "4", "--drift"]) == 0
    assert main(["monitor", "--data", "drift.parquet", "--report", "drift.json"]) == 2
    assert json.loads(Path("drift.json").read_text())["performance"]["status"] == "alert"
    assert main(["export", "--out", "build/model"]) == 0
    assert (tmp_path / "build" / "model" / "model.joblib").exists()
