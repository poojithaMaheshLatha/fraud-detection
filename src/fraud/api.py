"""FastAPI service.

    uvicorn fraud.api:app --port 8000          (or: fraud serve)

GET  /            website: live scoring, results, method, API guide
GET  /api/summary numbers from the latest training run (feeds the website)
GET  /health      liveness + whether a model is loaded
GET  /model-info  version, policy, costs, test metrics
POST /predict     one transaction  -> decision, calibrated probability, top reasons
POST /predict/batch  up to 1,000 transactions
Interactive docs at /docs.
"""
from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fraud.config import get_paths
from fraud.serving import Prediction, Predictor, Transaction
from fraud.summary import load_summary
from fraud.web import SITE_HTML

app = FastAPI(title="Fraud detection API", version="0.1.0",
              description="Cost-aware fraud decisions: calibrated probability, review/approve, and reasons.")
_state: dict = {}
# report figures for the website gallery (created by `fraud demo` / `fraud train`)
app.mount("/figures", StaticFiles(directory=str(get_paths().figures), check_dir=False), name="figures")


def predictor() -> Predictor:
    if "predictor" not in _state:
        path = Path(os.getenv("FRAUD_MODEL_DIR", get_paths().model))
        try:
            _state["predictor"] = Predictor.load(path)
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
    return _state["predictor"]


class Batch(BaseModel):
    transactions: list[Transaction] = Field(..., min_length=1, max_length=1000)
    explain: bool = Field(False, description="Include reasons (slower for large batches)")


@app.get("/health")
def health():
    try:
        p = predictor()
        return {"status": "ok", "model_loaded": True, "model_version": p.meta["version"]}
    except HTTPException:
        return {"status": "ok", "model_loaded": False}


@app.get("/model-info")
def model_info():
    m = predictor().meta
    keys = ["version", "engine", "imbalance", "calibration", "policy", "threshold", "costs",
            "test_metrics", "test_policy_cost", "trained_on", "n_features"]
    return {k: m.get(k) for k in keys}


@app.post("/predict", response_model=Prediction)
def predict(tx: Transaction):
    return predictor().predict([tx], explain=True)[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch):
    return predictor().predict(batch.transactions, explain=batch.explain)


@app.get("/api/summary")
def summary():
    """Display-ready numbers from the latest training run, for the website."""
    return load_summary(get_paths().reports, predictor().meta)


@app.get("/", response_class=HTMLResponse)
def website():
    return SITE_HTML
