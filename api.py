import json
import os
import urllib.request
from pathlib import Path
from typing import Optional

import mlflow
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from river.drift import ADWIN

app = FastAPI(
    title="DriftGuard AI — Model Fall & Renewal API",
    description="Monitor online concept drift (ADWIN), trigger retraining webhooks, and log model renewals to MLflow.",
    version="1.0.0",
)

Path("app_state").mkdir(parents=True, exist_ok=True)
MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "").strip() or "sqlite:///app_state/mlflow.db"

PROJECT_MONITORS: dict[str, dict] = {}


class RegisterProjectRequest(BaseModel):
    project_id: str = Field(..., min_length=2, max_length=64)
    model_version: str = Field(default="v1.0")
    baseline_scores: list[float] = Field(..., min_length=10)
    adwin_delta: float = Field(default=0.01, gt=0.0, lt=1.0)
    webhook_url: Optional[str] = Field(default=None)


class MonitorBatchRequest(BaseModel):
    project_id: str
    scores: list[float] = Field(..., min_length=1)


class RenewModelRequest(BaseModel):
    project_id: str
    new_model_version: str
    new_baseline_scores: list[float] = Field(..., min_length=10)
    metrics: dict[str, float] = Field(default_factory=dict)


def _fire_webhook(url: str, payload: dict) -> bool:
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


@app.get("/health")
def health_check():
    return {"status": "healthy", "registered_projects": len(PROJECT_MONITORS)}


@app.post("/register")
def register_project(req: RegisterProjectRequest):
    arr = np.asarray(req.baseline_scores, dtype=float)
    med = float(np.median(arr))
    p99 = float(np.quantile(arr, 0.99))
    scale = max(p99 - med, 1e-6)

    adwin = ADWIN(delta=req.adwin_delta, clock=5)
    for val in arr:
        adwin.update(float((val - med) / scale))

    PROJECT_MONITORS[req.project_id] = {
        "project_id": req.project_id,
        "model_version": req.model_version,
        "med": med,
        "scale": scale,
        "adwin_delta": req.adwin_delta,
        "adwin": adwin,
        "webhook_url": req.webhook_url,
        "total_points": len(arr),
        "drift_count": 0,
        "status": "HEALTHY",
    }

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(f"DriftGuard-External-{req.project_id}")
    with mlflow.start_run(run_name=f"register-{req.model_version}") as run:
        mlflow.set_tag("event_type", "REGISTERED")
        mlflow.log_params(
            {
                "project_id": req.project_id,
                "model_version": req.model_version,
                "baseline_samples": len(arr),
                "adwin_delta": req.adwin_delta,
            }
        )
        mlflow.log_metrics(
            {
                "baseline_median_error": round(med, 4),
                "baseline_p99_error": round(p99, 4),
            }
        )
        run_id = run.info.run_id

    return {
        "message": f"Registered '{req.project_id}' ({req.model_version}).",
        "baseline_median": round(med, 4),
        "baseline_p99": round(p99, 4),
        "mlflow_run_id": run_id,
    }


@app.post("/monitor")
def monitor_predictions(req: MonitorBatchRequest):
    state = PROJECT_MONITORS.get(req.project_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project '{req.project_id}' not registered. Call POST /register first.",
        )

    adwin: ADWIN = state["adwin"]
    med, scale = state["med"], state["scale"]
    drift_points = []

    for idx, raw_val in enumerate(req.scores):
        norm_val = float((raw_val - med) / scale)
        adwin.update(norm_val)
        state["total_points"] += 1
        if adwin.drift_detected:
            state["drift_count"] += 1
            state["status"] = "DRIFT_DETECTED_RENEWAL_REQUIRED"
            drift_points.append(
                {
                    "batch_index": idx,
                    "raw_error_value": round(float(raw_val), 4),
                    "normalized_drift_score": round(norm_val, 4),
                }
            )

    webhook_triggered = False
    if drift_points:
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment(f"DriftGuard-External-{req.project_id}")
        with mlflow.start_run(run_name=f"drift-alert-{state['model_version']}"):
            mlflow.set_tag("event_type", "DRIFT_DETECTED")
            mlflow.log_metrics(
                {
                    "drift_events_in_batch": len(drift_points),
                    "mean_batch_error": round(float(np.mean(req.scores)), 4),
                    "max_batch_error": round(float(np.max(req.scores)), 4),
                }
            )

        if state["webhook_url"]:
            webhook_triggered = _fire_webhook(
                state["webhook_url"],
                {
                    "event": "MODEL_FALL_DETECTED",
                    "project_id": req.project_id,
                    "fallen_model_version": state["model_version"],
                    "drift_points": drift_points,
                },
            )

    return {
        "project_id": req.project_id,
        "active_model_version": state["model_version"],
        "status": state["status"],
        "drift_detected": len(drift_points) > 0,
        "drift_events": drift_points,
        "webhook_triggered": webhook_triggered,
        "action_required": (
            "Retrain your model on recent data and call POST /renew"
            if drift_points
            else "None"
        ),
    }


@app.post("/renew")
def renew_model(req: RenewModelRequest):
    state = PROJECT_MONITORS.get(req.project_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Project '{req.project_id}' not registered.",
        )

    old_version = state["model_version"]
    arr = np.asarray(req.new_baseline_scores, dtype=float)
    med = float(np.median(arr))
    p99 = float(np.quantile(arr, 0.99))
    scale = max(p99 - med, 1e-6)

    new_adwin = ADWIN(delta=state["adwin_delta"], clock=5)
    for val in arr:
        new_adwin.update(float((val - med) / scale))

    state["model_version"] = req.new_model_version
    state["med"] = med
    state["scale"] = scale
    state["adwin"] = new_adwin
    state["status"] = "HEALTHY"

    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment(f"DriftGuard-External-{req.project_id}")
    with mlflow.start_run(run_name=f"renewed-{req.new_model_version}") as run:
        mlflow.set_tag("event_type", "MODEL_RENEWED")
        mlflow.log_params(
            {
                "replaced_model_version": old_version,
                "new_model_version": req.new_model_version,
                "new_baseline_samples": len(arr),
            }
        )
        log_payload = {
            "new_baseline_median_error": round(med, 4),
            "new_baseline_p99_error": round(p99, 4),
        }
        log_payload.update(req.metrics)
        mlflow.log_metrics(log_payload)
        run_id = run.info.run_id

    return {
        "message": f"Replaced fallen model '{old_version}' with '{req.new_model_version}'.",
        "status": "HEALTHY",
        "mlflow_run_id": run_id,
    }


@app.get("/projects")
def list_projects():
    return [
        {
            "project_id": p["project_id"],
            "active_model_version": p["model_version"],
            "status": p["status"],
            "total_points_monitored": p["total_points"],
            "total_drift_events": p["drift_count"],
        }
        for p in PROJECT_MONITORS.values()
    ]