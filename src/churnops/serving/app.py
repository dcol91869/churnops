"""FastAPI scoring service (Cloud Run).

- Model bundle is loaded once at startup from MODEL_DIR (baked into the image by CI), so cold
  starts don't depend on network fetches and the served artefact is immutable per revision.
- Every prediction is emitted as one structured JSON log line. On Cloud Run, stdout goes to Cloud
  Logging, and a log sink (infra/terraform) streams those lines into BigQuery for drift monitoring.
- /metrics exposes Prometheus counters/histograms (Cloud Monitoring's managed Prometheus can scrape).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

from .. import __version__
from ..model import load_bundle
from ..schema import CustomerFeatures

MAX_BATCH = int(os.environ.get("MAX_BATCH", "1000"))

PRED_COUNT = Counter("churn_predictions_total", "Predictions served", ["model_version", "decision"])
LATENCY = Histogram(
    "churn_request_seconds", "Request latency", ["endpoint"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5)
)
ERRORS = Counter("churn_request_errors_total", "Failed requests", ["endpoint", "kind"])

_pred_log = logging.getLogger("churnops.predictions")
_pred_log.setLevel(logging.INFO)
_pred_log.propagate = False
if not _pred_log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    _pred_log.addHandler(_h)


class PredictRequest(BaseModel):
    instances: list[CustomerFeatures] = Field(min_length=1)
    customer_ids: list[str] | None = None


class Prediction(BaseModel):
    customer_id: str | None
    churn_probability: float
    flag_for_retention: bool


class PredictResponse(BaseModel):
    model_version: str
    threshold: float
    request_id: str
    predictions: list[Prediction]


def create_app(model_dir: str | None = None) -> FastAPI:
    state: dict[str, Any] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        path = model_dir or os.environ.get("MODEL_DIR", "/app/model")
        state["model"], state["meta"], _ = load_bundle(path)
        yield
        state.clear()

    app = FastAPI(title="churnops scoring API", version=__version__, lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        if "model" not in state:
            raise HTTPException(503, "model not loaded")
        return {"status": "ready", "model_version": state["meta"].version}

    @app.get("/v1/model")
    def model_info():
        m = state["meta"]
        return {
            "version": m.version,
            "trained_at": m.trained_at,
            "git_sha": m.git_sha,
            "threshold": m.threshold,
            "metrics": m.metrics,
            "features": m.features,
        }

    @app.post("/v1/predict", response_model=PredictResponse)
    def predict(req: PredictRequest, request: Request):
        start = time.perf_counter()
        if len(req.instances) > MAX_BATCH:
            ERRORS.labels("predict", "batch_too_large").inc()
            raise HTTPException(413, f"max {MAX_BATCH} instances per request")
        if req.customer_ids is not None and len(req.customer_ids) != len(req.instances):
            ERRORS.labels("predict", "bad_request").inc()
            raise HTTPException(422, "customer_ids must match instances in length")

        model, meta = state["model"], state["meta"]
        records = [i.model_dump() for i in req.instances]
        try:
            probs = model.score_records(records)
        except Exception as exc:  # pragma: no cover - defensive
            ERRORS.labels("predict", "scoring").inc()
            raise HTTPException(500, "scoring failed") from exc

        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        ids = req.customer_ids or [None] * len(records)
        preds = []
        for cid, rec, p in zip(ids, records, probs, strict=True):
            flag = bool(p >= model.threshold)
            preds.append(Prediction(customer_id=cid, churn_probability=round(float(p), 5), flag_for_retention=flag))
            PRED_COUNT.labels(meta.version, "flag" if flag else "no_flag").inc()
            _pred_log.info(
                json.dumps(
                    {
                        "event": "prediction",
                        "request_id": rid,
                        "model_version": meta.version,
                        "customer_id": cid,
                        "score": round(float(p), 6),
                        "flag": flag,
                        "features": rec,
                        "severity": "INFO",
                    }
                )
            )
        LATENCY.labels("predict").observe(time.perf_counter() - start)
        return PredictResponse(
            model_version=meta.version, threshold=round(float(model.threshold), 5), request_id=rid, predictions=preds
        )

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


def app_factory() -> FastAPI:
    return create_app()
