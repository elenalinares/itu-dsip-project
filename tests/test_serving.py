import base64
from io import BytesIO
import json

from PIL import Image
import pytest
from fastapi.testclient import TestClient
import torch

import serving.app as app_module
from serving.app import app
from src.modeling.model import SimpleCNN
from src.modeling.predict import VialModel, export_pickle
from src.monitoring import save_baseline

client = TestClient(app)


def image_bytes() -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (80, 80), (180, 180, 180)).save(buffer, format="JPEG")
    return buffer.getvalue()


def image_base64() -> str:
    return base64.b64encode(image_bytes()).decode()


@pytest.fixture(autouse=True)
def setup(tmp_path, monkeypatch):
    # A small untrained model, and the log + baseline in a temporary folder
    model = VialModel()
    model.model = SimpleCNN().eval()
    monkeypatch.setattr(app_module, "model", model)
    monkeypatch.setattr(app_module, "INFERENCE_LOG_PATH", tmp_path / "inference_log.json")
    monkeypatch.setattr(app_module, "BASELINE_PATH", tmp_path / "baseline.json")


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_without_model(monkeypatch):
    monkeypatch.setattr(app_module, "model", None)
    assert client.get("/health").status_code == 503


def test_version():
    response = client.get("/version")
    assert response.status_code == 200
    assert "model_version" in response.json()


def test_invocations_binary_image():
    response = client.post("/invocations", content=image_bytes(), headers={"content-type": "image/jpeg"})
    assert response.status_code == 200
    result = response.json()
    assert result["num_samples"] == 1
    assert result["predictions"][0] in (0, 1)
    assert 0 <= result["confidences"][0] <= 1


def test_invocations_json_instances():
    response = client.post("/invocations", json={"instances": [image_base64(), image_base64()]})
    assert response.status_code == 200
    assert response.json()["num_samples"] == 2


def test_infer_works_like_invocations():
    response = client.post("/infer", json={"image": image_base64()})
    assert response.status_code == 200
    assert response.json()["num_samples"] == 1


@pytest.mark.parametrize("kwargs", [
    {"json": {"image": "not an image!!"}},
    {"json": {"something": "else"}},
    {"content": b"not an image", "headers": {"content-type": "image/jpeg"}},
    {"content": b""},
])
def test_invalid_input_gives_400(kwargs):
    assert client.post("/invocations", **kwargs).status_code == 400


def test_invocations_writes_log_entry(tmp_path):
    client.post("/invocations", json={"instances": [image_base64(), image_base64()]})
    logs = json.loads((tmp_path / "inference_log.json").read_text())
    assert len(logs) == 2
    assert logs[0]["prediction"] in (0, 1)
    assert 0 <= logs[0]["confidence"] <= 1


def test_drift_without_baseline_says_no_drift():
    response = client.get("/drift")
    assert response.status_code == 200
    assert response.json()["overall_drift_detected"] is False


def test_drift_without_requests_says_no_drift(tmp_path):
    save_baseline({"confidences": [0.4, 0.6]}, tmp_path / "baseline.json")
    response = client.get("/drift")
    assert response.status_code == 200
    assert response.json()["num_samples"] == 0
    assert response.json()["overall_drift_detected"] is False


def test_drift_uses_logged_requests(tmp_path):
    save_baseline(
        {
            "confidences": [0.4, 0.5, 0.6],
            "prediction_distribution": {"pred_0_count": 2, "pred_1_count": 1, "total": 3},
        },
        tmp_path / "baseline.json",
    )
    client.post("/invocations", json={"instances": [image_base64()] * 3})

    result = client.get("/drift?days=7").json()
    assert result["num_samples"] == 3
    assert "overall_drift_detected" in result


def test_model_loads_from_pickle(tmp_path):
    # The same file training exports: load it the way the API does at startup
    checkpoint = tmp_path / "vial_cnn_model.pth"
    torch.save({"model_state_dict": SimpleCNN().state_dict()}, checkpoint)
    model = app_module.load_model(export_pickle(checkpoint, tmp_path / "model.pkl"))
    assert model.predict(None, {"instances": [image_base64()]})["num_samples"] == 1
