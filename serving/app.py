"""The house-price API: loads the approved model and returns a price in milliseconds."""
import json, time
from pathlib import Path
import joblib, pandas as pd
from fastapi import FastAPI, Response
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

MODEL_DIR = Path(__file__).parent / "model"
model = joblib.load(MODEL_DIR / "model.joblib")
info = json.loads((MODEL_DIR / "model_info.json").read_text())
# Warm-up: one dummy prediction at startup, so the first real request is fast (not the cold path).
model.predict(pd.DataFrame([{"size_sqft": 1800, "bedrooms": 3, "age_years": 10}]))

PREDICTIONS = Counter("predictions_total", "Prices returned", ["model_version"])
LATENCY = Histogram("prediction_latency_seconds", "Time to return a price")

app = FastAPI(title="House Price API", version=str(info["version"]))

class House(BaseModel):
    size_sqft: int = Field(..., gt=0, examples=[1800])
    bedrooms: int = Field(..., ge=1, le=10, examples=[3])
    age_years: int = Field(..., ge=0, le=200, examples=[10])

@app.get("/", response_class=HTMLResponse)
def home():
    # The House Price App: a small web page that calls /predict (open port 8000 in the browser)
    return (Path(__file__).parent / "index.html").read_text()

@app.get("/health")
def health():
    return {"status": "ok", "model_version": info["version"]}

@app.post("/predict")
def predict(house: House):
    t0 = time.perf_counter()
    price = float(model.predict(pd.DataFrame([house.model_dump()]))[0])
    ms = (time.perf_counter() - t0) * 1000
    LATENCY.observe(ms / 1000); PREDICTIONS.labels(info["version"]).inc()
    return {"estimated_price": int(round(price, -3)), "model_version": info["version"], "latency_ms": round(ms, 1)}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
