"""The model-serving API (what runs in the Docker image).

It serves the same model.pkl that training exports and the course validator
checks, so the deployed model is exactly the validated one.

    GET  /health       {"status": "ok"} once the model is loaded
    GET  /version      which model version is deployed
    POST /invocations  classify images (raw image bytes, or JSON with base64)
    POST /infer        same as /invocations
    GET  /drift        KS drift check over the logged requests (src/monitoring.py)

Run locally (after training):  uv run uvicorn serving.app:app --port 5001
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import cloudpickle
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from src.config import (
    DRIFT_BASELINE_STATS_PATH,
    DRIFT_DEFAULT_DAYS,
    MODEL_PICKLE_PATH,
)
from src.config import INFERENCE_LOG_PATH as DEFAULT_INFERENCE_LOG_PATH
from src.monitoring import detect_drift, load_baseline, load_inference_logs

# Paths can be changed with environment variables (handy for tests and Docker)
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_PICKLE_PATH))
BASELINE_PATH = Path(os.getenv("DRIFT_BASELINE_PATH", DRIFT_BASELINE_STATS_PATH))
INFERENCE_LOG_PATH = Path(os.getenv("INFERENCE_LOG_PATH", DEFAULT_INFERENCE_LOG_PATH))
MODEL_VERSION = os.getenv("MODEL_VERSION", "dev")  # the image tag (commit SHA) in production

model = None  # set at startup


def load_model(path: Path = MODEL_PATH):
    with open(path, "rb") as f:
        return cloudpickle.load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    try:
        model = load_model(MODEL_PATH)
    except (OSError, EOFError) as e:
        print(f"Could not load the model from {MODEL_PATH}: {e}")
    yield


app = FastAPI(lifespan=lifespan)


def log_inference(prediction: int, confidence: float) -> None:
    """Append one entry per prediction. /drift reads this file."""
    INFERENCE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        logs = json.loads(INFERENCE_LOG_PATH.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        logs = []
    logs.append(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction": prediction,
            "confidence": confidence,
        }
    )
    INFERENCE_LOG_PATH.write_text(json.dumps(logs))


async def read_images(request: Request) -> list:
    """Raw image bytes in the body, or JSON: {"instances": [base64, ...]} or {"image": base64}."""
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="empty request body")

    if not request.headers.get("content-type", "").startswith("application/json"):
        return [body]  # binary image payload

    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(status_code=400, detail="body is not valid JSON")
    if isinstance(data, dict) and isinstance(data.get("instances"), list) and data["instances"]:
        return data["instances"]
    if isinstance(data, dict) and isinstance(data.get("image"), str):
        return [data["image"]]
    raise HTTPException(status_code=400, detail='send an image, or JSON {"instances": [base64 images]}')


@app.get("/health")
def health():
    if model is None:
        return JSONResponse(status_code=503, content={"status": "error", "detail": "model not loaded"})
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"model_version": MODEL_VERSION}


@app.post("/invocations")
@app.post("/infer")
async def invocations(request: Request):
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")

    result = model.predict(None, {"instances": await read_images(request)})
    if None in result["predictions"]:
        raise HTTPException(status_code=400, detail="at least one input is not a valid image")

    for prediction, confidence in zip(result["predictions"], result["confidences"]):
        log_inference(prediction, confidence)
    return result


@app.get("/drift")
def drift(days: int = Query(default=DRIFT_DEFAULT_DAYS, ge=1)):
    """Compare the requests of the last `days` days with the validation baseline.

    Without a baseline or without logged requests there is nothing to compare
    yet: it answers "no drift" with the reason, instead of an error.
    """
    baseline = load_baseline(BASELINE_PATH)
    if baseline is None:
        return {"overall_drift_detected": False, "num_samples": 0, "reason": "no drift baseline yet"}
    return detect_drift(load_inference_logs(INFERENCE_LOG_PATH), baseline, days)
