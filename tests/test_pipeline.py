"""Automated checks. CI runs these on every push. No green tests, no promotion."""
import sys, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "phases"))

def test_validated_data_has_no_bad_rows():
    df = pd.read_csv(ROOT / "data" / "features.csv")
    assert (df["size_sqft"] > 0).all()
    assert df["sold_price"].notna().all()
    assert df["bedrooms"].between(1, 10).all()
    assert not df.duplicated().any()

def test_champion_meets_target():
    import mlflow, model
    from common import MODEL_NAME, FEATURES, TARGET, TARGET_MAPE
    model.setup_mlflow()
    mv = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    assert float(mv.tags["test_mape"]) <= TARGET_MAPE

def test_api_returns_a_price():
    sys.path.insert(0, str(ROOT / "serving"))
    from fastapi.testclient import TestClient
    import app
    c = TestClient(app.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", json={"size_sqft": 1800, "bedrooms": 3, "age_years": 10}).json()
    assert 400_000 <= r["estimated_price"] <= 520_000
    from common import MAX_LATENCY_MS
    assert r["latency_ms"] < MAX_LATENCY_MS     # the speed target from project.yaml
    bad = c.post("/predict", json={"size_sqft": -5, "bedrooms": 3, "age_years": 10})
    assert bad.status_code == 422          # invalid input is rejected, not guessed
    page = c.get("/")                      # the House Price App page is served by the same container
    assert page.status_code == 200 and "Get price" in page.text
