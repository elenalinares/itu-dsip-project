"""Inference step: turn the trained checkpoint into the model the API serves.

This is the decomposed version of the SimpleLoggingWrapper cell in
notebooks/01_training.ipynb. Training saves a checkpoint
(artifacts/vial_cnn_model.pth); here we:

1. load_model     - rebuild the CNN from that checkpoint
2. VialModel      - an MLflow pyfunc model that takes images (raw bytes,
                    base64 or a file path) and returns predictions + confidences
3. export_model   - save VialModel to models/model. That folder is the
                    "model artifact" the GitHub workflow uploads and the
                    Docker image serves.
4. export_pickle  - save VialModel, with the weights already loaded, as a
                    single cloudpickle file (artifacts/model.pkl). This is the
                    format the course's model validator action expects.

Images get the same eval transform as in training (src/features.py), so
there is no training/serving skew. Inference logging for drift is done by the
API (serving/app.py), so it is not repeated here.

Try it with:
    uv run python -m src.modeling.predict export
    uv run python -m src.modeling.predict export-pickle
    uv run python -m src.modeling.predict predict data/test/<image>.jpg
"""

import base64
import binascii
from io import BytesIO
import logging
from pathlib import Path

import cloudpickle
from loguru import logger
import mlflow.pyfunc
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import torch
import typer

import src
from src.config import MODEL_PICKLE_PATH, PROJ_ROOT, PYTORCH_MODEL_PATH, THRESHOLD
from src.features import get_transforms
from src.modeling.model import SimpleCNN

MODEL_EXPORT_DIR = PROJ_ROOT / "models" / "model"

# VialModel.predict uses the standard logging module instead of loguru: the
# pickled model has to load where only torch, mlflow, pillow, numpy and pandas
# are installed (the model validator action), and loguru is not one of them.
predict_log = logging.getLogger(__name__)

app = typer.Typer()


def load_model(model_path: Path = PYTORCH_MODEL_PATH, device: str = "cpu") -> SimpleCNN:
    """Rebuild the CNN from the checkpoint that training saved."""
    if not Path(model_path).exists():
        raise FileNotFoundError(f"{model_path} not found, train the model first")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model = SimpleCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()  # turns off dropout
    return model


def is_existing_file(value) -> bool:
    """True if value is the path of an existing file.

    A base64 image is a long string, and on Linux checking it as a path raises
    OSError ("File name too long") instead of returning False, so any error
    here means "not a file".
    """
    try:
        return Path(value).is_file()
    except (OSError, ValueError):
        return False


def read_image(image_input) -> Image.Image:
    """Accept raw bytes, a base64 string or a file path and return an RGB image."""
    try:
        if isinstance(image_input, bytes):
            return Image.open(BytesIO(image_input)).convert("RGB")
        if isinstance(image_input, (str, Path)) and is_existing_file(image_input):
            return Image.open(image_input).convert("RGB")
        if isinstance(image_input, str):
            return Image.open(BytesIO(base64.b64decode(image_input, validate=True))).convert("RGB")
    except (OSError, binascii.Error, ValueError, UnidentifiedImageError) as e:
        raise ValueError("input is not a valid image") from e
    raise ValueError(f"unsupported input type: {type(image_input).__name__}")


def to_list(model_input) -> list:
    """MLflow can hand us a dict, DataFrame, array, list or a single value. Make it a flat list."""
    if isinstance(model_input, dict):
        model_input = model_input.get("instances", model_input.get("data", []))
    if isinstance(model_input, pd.DataFrame):
        model_input = model_input.to_numpy().ravel().tolist()
    if isinstance(model_input, np.ndarray):
        model_input = model_input.ravel().tolist()
    if not isinstance(model_input, (list, tuple)):
        model_input = [model_input]
    return list(model_input)


class VialModel(mlflow.pyfunc.PythonModel):
    """The served model: images in, {predictions, confidences} out."""

    def __init__(self, threshold: float = THRESHOLD):
        # The original wrapper serves with the config threshold (0.5), not the
        # tuned one stored in the checkpoint, so we keep that behaviour.
        self.threshold = threshold
        self.model = None

    def load_context(self, context):
        """Called by MLflow when the exported model is loaded."""
        self.model = load_model(context.artifacts["checkpoint"])

    def predict_one(self, image: Image.Image) -> tuple[int, float]:
        _, eval_transforms = get_transforms()
        batch = eval_transforms(image).unsqueeze(0)  # 1 x 3 x 64 x 64
        with torch.no_grad():
            confidence = torch.sigmoid(self.model(batch)).item()
        return int(confidence >= self.threshold), round(confidence, 4)

    def predict(self, context, model_input, params=None) -> dict:
        predictions, confidences = [], []
        for item in to_list(model_input):
            try:
                prediction, confidence = self.predict_one(read_image(item))
            except ValueError as e:
                predict_log.warning(f"skipping input: {e}")
                prediction, confidence = None, None
            predictions.append(prediction)
            confidences.append(confidence)
        return {
            "predictions": predictions,
            "confidences": confidences,
            "raw_outputs": confidences,  # same key as the original wrapper
            "num_samples": len(predictions),
        }


def export_model(checkpoint_path: Path = PYTORCH_MODEL_PATH, export_dir: Path = MODEL_EXPORT_DIR) -> Path:
    """Save VialModel (with the checkpoint and our src code inside) to export_dir."""
    if Path(export_dir).exists():
        raise FileExistsError(f"{export_dir} already exists, delete it first")
    mlflow.pyfunc.save_model(
        path=str(export_dir),
        python_model=VialModel(),
        artifacts={"checkpoint": str(checkpoint_path)},
        code_paths=[str(PROJ_ROOT / "src")],  # so the model loads without the repo
    )
    return Path(export_dir)


def export_pickle(checkpoint_path: Path = PYTORCH_MODEL_PATH, pickle_path: Path = MODEL_PICKLE_PATH) -> Path:
    """Save VialModel with the trained weights loaded as one cloudpickle file.

    register_pickle_by_value puts our own code (src.*) inside the file, so it
    loads without this repository installed. Only third-party libraries
    (torch, torchvision, PIL, numpy, pandas, mlflow) must be present.
    """
    model = VialModel()
    model.model = load_model(checkpoint_path)
    pickle_path = Path(pickle_path)
    pickle_path.parent.mkdir(parents=True, exist_ok=True)

    cloudpickle.register_pickle_by_value(src)
    try:
        with open(pickle_path, "wb") as f:
            cloudpickle.dump(model, f)
    finally:
        cloudpickle.unregister_pickle_by_value(src)
    return pickle_path


@app.command("export-pickle")
def export_pickle_command(checkpoint_path: Path = PYTORCH_MODEL_PATH, pickle_path: Path = MODEL_PICKLE_PATH):
    """Export the trained checkpoint as artifacts/model.pkl (for the model validator)."""
    logger.info(f"Model pickled to {export_pickle(checkpoint_path, pickle_path)}")


@app.command()
def export(checkpoint_path: Path = PYTORCH_MODEL_PATH, export_dir: Path = MODEL_EXPORT_DIR):
    """Export the trained checkpoint as the servable model."""
    logger.info(f"Model exported to {export_model(checkpoint_path, export_dir)}")


@app.command()
def predict(image_path: Path, model_dir: Path = MODEL_EXPORT_DIR):
    """Predict one image file with the exported model."""
    model = mlflow.pyfunc.load_model(str(model_dir))
    logger.info(f"{image_path.name}: {model.predict([image_path.read_bytes()])}")


if __name__ == "__main__":
    app()
