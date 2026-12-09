import base64
from io import BytesIO
import json
import random
import subprocess
import sys

import mlflow.pyfunc
from PIL import Image
import pytest
import torch

from src.modeling.model import SimpleCNN
from src.modeling.predict import VialModel, export_model, export_pickle, load_model, read_image, to_list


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


def test_read_image_accepts_long_base64():
    # A real vial photo is far bigger than the small test images: its base64
    # string is longer than the maximum path length, and checking it as a file
    # path raised OSError on Linux. Random noise does not compress, so this
    # JPEG gives a base64 string of well over 4096 characters.
    noise = Image.frombytes("RGB", (200, 200), random.Random(0).randbytes(200 * 200 * 3))
    buffer = BytesIO()
    noise.save(buffer, format="JPEG", quality=95)
    long_base64 = base64.b64encode(buffer.getvalue()).decode()
    assert len(long_base64) > 4096

    assert read_image(long_base64).size == (200, 200)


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


def test_pickled_model_follows_the_validator_contract(checkpoint, tmp_path):
    # Same call as the model validator action: cloudpickle.load, then
    # predict(None, {"instances": [base64 images]}) -> {"predictions": [0|1, ...]}.
    # It runs in a separate, isolated interpreter (-I ignores PYTHONPATH and the
    # current folder), from tmp_path, like on the validator's runner.
    pickle_path = export_pickle(checkpoint, tmp_path / "model.pkl")
    image_path = tmp_path / "vial.jpg"
    image_path.write_bytes(image_bytes())

    script = (
        "import base64, json, sys, cloudpickle\n"
        "model = cloudpickle.load(open(sys.argv[1], 'rb'))\n"
        "image = base64.b64encode(open(sys.argv[2], 'rb').read()).decode()\n"
        "print(json.dumps(model.predict(None, {'instances': [image, image]})['predictions']))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(pickle_path), str(image_path)],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )

    assert result.returncode == 0, result.stderr
    predictions = json.loads(result.stdout.strip().splitlines()[-1])
    assert len(predictions) == 2
    assert all(isinstance(p, int) and p in (0, 1) for p in predictions)


def test_exported_model_loads_and_predicts(checkpoint, tmp_path):
    export_dir = export_model(checkpoint, tmp_path / "model")
    model = mlflow.pyfunc.load_model(str(export_dir))
    result = model.predict([image_bytes()])
    assert result["num_samples"] == 1
    assert result["predictions"][0] in (0, 1)
