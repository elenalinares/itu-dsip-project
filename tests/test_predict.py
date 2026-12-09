import base64
from io import BytesIO

import mlflow.pyfunc
from PIL import Image
import pytest
import torch

from src.modeling.model import SimpleCNN
from src.modeling.predict import VialModel, export_model, load_model, read_image, to_list


def image_bytes(color=(200, 200, 200)) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (80, 80), color).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture
def checkpoint(tmp_path):
    """A small untrained checkpoint in the same format training saves."""
    path = tmp_path / "vial_cnn_model.pth"
    torch.save({"model_state_dict": SimpleCNN().state_dict(), "threshold": 0.3}, path)
    return path


@pytest.fixture
def vial_model(checkpoint):
    model = VialModel()
    model.model = load_model(checkpoint)
    return model


def test_load_model_returns_cnn_in_eval_mode(checkpoint):
    model = load_model(checkpoint)
    assert isinstance(model, SimpleCNN)
    assert not model.training


def test_load_model_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.pth")


@pytest.mark.parametrize("make_input", [
    lambda b, p: b,                                  # raw bytes (binary payload)
    lambda b, p: base64.b64encode(b).decode(),       # base64 string
    lambda b, p: str(p),                             # file path
])
def test_read_image_accepts_bytes_base64_and_path(tmp_path, make_input):
    raw = image_bytes()
    path = tmp_path / "vial.jpg"
    path.write_bytes(raw)
    image = read_image(make_input(raw, path))
    assert image.mode == "RGB"


@pytest.mark.parametrize("bad_input", ["not an image", b"not an image", 123])
def test_read_image_rejects_invalid_input(bad_input):
    with pytest.raises(ValueError):
        read_image(bad_input)


@pytest.mark.parametrize("model_input, expected", [
    ({"instances": ["a", "b"]}, ["a", "b"]),
    (["a"], ["a"]),
    ("a", ["a"]),
])
def test_to_list(model_input, expected):
    assert to_list(model_input) == expected


def test_predict_output_is_consistent(vial_model):
    result = vial_model.predict(None, [image_bytes(), image_bytes((10, 10, 10))])
    assert result["num_samples"] == 2
    for prediction, confidence in zip(result["predictions"], result["confidences"]):
        assert 0.0 <= confidence <= 1.0
        assert prediction == int(confidence >= vial_model.threshold)


def test_predict_bad_input_gives_none_and_keeps_going(vial_model):
    result = vial_model.predict(None, ["not an image", image_bytes()])
    assert result["predictions"][0] is None
    assert result["predictions"][1] in (0, 1)


def test_exported_model_loads_and_predicts(checkpoint, tmp_path):
    export_dir = export_model(checkpoint, tmp_path / "model")
    model = mlflow.pyfunc.load_model(str(export_dir))
    result = model.predict([image_bytes()])
    assert result["num_samples"] == 1
    assert result["predictions"][0] in (0, 1)
