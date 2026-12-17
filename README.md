# Vial defect classifier – MLOps project (group Yap-IT)

A small CNN that looks at a photo of a pharmaceutical glass vial and says whether it is **clean (0)** or **defective (1)**.

The teachers gave us the model as two Jupyter notebooks. Our job is to turn them into a production pipeline: Python modules in a standard project structure, data versioned with DVC, experiments tracked with MLflow, a Dagger pipeline in Go run by GitHub Actions, and the model served as an API.

The original assignment is in [docs/assignment.md](docs/assignment.md). The dataset is described in [docs/pharmaceutical-vial-dataset.md](docs/pharmaceutical-vial-dataset.md).

## Team

| Member | Part |
| --- | --- |
| Ruben Coloma Garcia | Project structure, data pipeline, drift detection and `/drift`, Go tests |
| Elena Linares Leal | Model, training and evaluation |
| Diego Plaza Vinuesa | Dagger pipeline and GitHub Actions |
| Andrea Cela | Serving API and deployment |

We work with short branches, semantic commit messages and pull requests that another member reviews before merging.

## Project structure

The layout follows [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/):

```
├── data/
│   ├── images/
│   │   ├── metadata.csv.dvc   <- which image is clean/defective (versioned with DVC)
│   │   └── raw/               <- the 730 images (downloaded, not in git)
│   ├── test/                  <- 10 extra test images + their metadata (DVC)
│   └── processed/             <- train/val/test split csv files (generated, not in git)
├── docs/                      <- assignment, dataset description, baseline metrics, diagrams
├── notebooks/                 <- the original notebooks from the teachers (kept for comparison)
├── src/
│   ├── config.py              <- all paths and settings in one place
│   ├── dataset.py             <- step 1: download the images
│   ├── features.py            <- step 2: validate the data, split it, transforms + PyTorch Dataset
│   ├── monitoring.py          <- drift detection (baseline + KS tests)
│   └── modeling/              <- model, training, evaluation, export of the served model
├── serving/app.py             <- the API (FastAPI)
├── Dockerfile                 <- the serving image (API + trained model)
├── dagger/
│   ├── main.go                <- the pipeline (Dagger, Go)
│   └── pipeline/              <- the training steps as plain Go + their tests
├── .github/workflows/         <- GitHub Actions: ci.yml (test + publish + deploy), train.yml (train + validate)
├── infra/digitalocean/        <- the original DigitalOcean spec from the teachers (not used, see Deployment)
├── artifacts/                 <- model and training outputs (generated, not in git)
├── tests/                     <- pytest tests
├── pyproject.toml             <- project info and dependencies
└── uv.lock                    <- exact versions of every dependency
```

## Setup

You need [uv](https://docs.astral.sh/uv/) (it installs Python 3.13 for you).

```bash
git clone https://github.com/elenalinares/itu-dsip-project.git
cd itu-dsip-project
uv sync            # creates .venv with the exact versions from uv.lock
uv run dvc pull    # gets the metadata csv files tracked by DVC
```

## How to run

Run every step as a module (`python -m src.<step>`) from the project root.

### 1. Data

```bash
uv run python -m src.dataset    # downloads the images listed in the metadata (skips the ones already there)
uv run python -m src.features   # validates the metadata and writes data/processed/{train,val,test}.csv
```

The split is stratified 70/15/15 with seed 42, the same as the original notebook: 510 train, 108 validation, 112 test images, each set with about 21% clean images.

### 2. Training

```bash
uv run python -m src.modeling.train          # train, tune the threshold, evaluate -> artifacts/
uv run python -m src.modeling.predict export-pickle   # package the model -> artifacts/model.pkl
```

Training takes about a minute on a CPU. It writes to `artifacts/`:

| File | What it is |
| --- | --- |
| `vial_cnn_model.pth` | the trained weights and the tuned threshold |
| `model.pkl` | the model ready to serve (the file the API and the course validator load) |
| `model_results.json` | test metrics |
| `drift_baseline_stats.json` | what normal predictions look like, used by `/drift` |
| `class_names.json`, `image_statistics.json` | extra info from training |

Runs are also logged to MLflow (a local SQLite database in `mlflow-state/`).

**Model** (`src/modeling/model.py`): `SimpleCNN`, a small CNN. Input: a 64x64 RGB image. Output: one number (a logit): positive means defective. Two convolution layers (32 and 64 filters of 3x3) with ReLU and 2x2 max pooling, then two fully connected layers (16384 -> 128 -> 1) with 30% dropout.

**Training** (`src/modeling/train.py`):
- Only the training set is augmented (flip, small rotation, colour jitter).
- Loss: binary cross-entropy with `pos_weight` = clean/defective count (0.2655), because the classes are imbalanced.
- Adam, learning rate 0.0003, batch size 32, at most 5 epochs. The learning rate is halved when the validation macro-F1 stops improving, and training stops early after 2 epochs without improvement.
- DataLoaders use `num_workers=2`, the fix the teaching team gave for the model validator (the notebook had 0).
- All settings live in `src/config.py`.

**Evaluation** (`src/modeling/evaluate.py`): `tune_threshold` picks the threshold with the best macro-F1 on the validation set, and `evaluate_cnn_model` measures accuracy, F1, precision, recall, ROC-AUC and the confusion matrix on the test set.

**Results** on the 112 test images (full details in [docs/baseline.md](docs/baseline.md)):

| Accuracy | F1 (defective) | Precision | Recall | ROC-AUC |
| --- | --- | --- | --- | --- |
| 0.884 | 0.920 | 1.000 | 0.852 | 0.978 |

All 24 clean vials are classified correctly; 13 of the 88 defective ones are missed.

### 3. Pipeline (Dagger + GitHub Actions)

The whole pipeline is a Dagger module written in Go (`dagger/main.go`). Every step runs in a container, so it works the same on a laptop and in GitHub Actions.

| Dagger function | What it does |
| --- | --- |
| `test` | runs the pytest suite |
| `train` | `dvc pull` -> `src.dataset` -> `src.features` -> `src.modeling.train` -> `export-pickle`, and returns `artifacts/` |
| `image` | runs `train`, then builds the serving Docker image with the trained model inside |
| `publish` | pushes that image to `ghcr.io/elenalinares/model-serve:<commit SHA>` |
| `deploy` | updates the Azure Container App to the new image, then waits until `/version` shows the new commit and `/health` is ok |

Run it locally (needs Docker and the [Dagger CLI](https://docs.dagger.io/install) v0.19.6):

```bash
dagger call test
dagger call train export --path artifacts                  # the model artifact on your machine
dagger call image --tag dev as-service up --ports 5001:5001  # the API with the trained model
```

GitHub Actions runs it automatically:

- **`.github/workflows/ci.yml`**: on every push, `dagger call test`. On `main`, it then runs `dagger call publish`, which trains the model and pushes the serving image, and then `dagger call deploy` updates the app on Azure.
- **`.github/workflows/train.yml`**: on every pull request and push to `main`, `dagger call train`. It uploads the model as two workflow artifacts: `model-artifacts` (everything in `artifacts/`) and `model` (`model.pkl`). Then the course's [model validator](https://github.com/lasselundstenjensen/itu-sdse-project-model-validator) checks that the model classifies its test images correctly.

### 4. Serving

The API is in `serving/app.py` (FastAPI). It loads `artifacts/model.pkl`, the same file the validator checks, so the deployed model is exactly the validated one.

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | `{"status": "ok"}` once the model is loaded |
| `GET /version` | the deployed model version (the commit SHA of the image) |
| `POST /invocations` | predictions for a binary image, or for JSON `{"instances": [base64 images]}` |
| `POST /infer` | same as `/invocations` |
| `GET /drift?days=7` | drift check over the requests of the last 7 days (see Monitoring) |

Run it locally after training:

```bash
uv run uvicorn serving.app:app --port 5001
curl -X POST --data-binary @data/test/<image>.jpg -H "Content-Type: image/jpeg" localhost:5001/invocations
# answer, for example: {"predictions": [1], "confidences": [0.83], "raw_outputs": [0.83], "num_samples": 1}
```

`predictions` is 0 for clean and 1 for defective; `confidences` is the model's probability that the vial is defective. Every prediction is appended to `artifacts/inference_log.json`, which `/drift` reads.

**Deployment.** `docs/assignment.md` asks for DigitalOcean, but the teachers later moved the project hosting to Azure in their repository, so we deploy there. The image from `ghcr.io/elenalinares/model-serve` runs on Azure Container Apps (resource group `mlops-itu-rg`, Sweden Central, because Azure for Students blocks Norway East).

Deployment is automatic: after every merge to `main`, `ci.yml` runs the tests, builds and pushes the image, and then deploys that exact image to Azure. The deploy job only passes once `/version` shows the new commit and `/health` is ok.

To let GitHub log in to Azure we use a service principal (a login for the pipeline that only has access to our resource group). It was created once with:

```bash
az ad sp create-for-rbac --name yap-it-deploy --role contributor \
  --scopes /subscriptions/<subscription id>/resourceGroups/mlops-itu-rg
```

and its details are stored in the repo settings as secrets (`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`) plus the variable `AZURE_RESOURCE_GROUP`.

To check which version is live:

```bash
az containerapp show -n model-serve -g mlops-itu-rg --query "properties.template.containers[0].image" -o tsv
```

Live endpoint: https://model-serve.gentleforest-6c2d52bb.swedencentral.azurecontainerapps.io

The endpoint is registered on the course's [monitoring dashboard](https://sdse-event-engine-r5ih8.ondigitalocean.app/) with our group login.

## Monitoring (drift detection)

`src/monitoring.py` checks whether the requests the API receives still look like the data the model was trained on.

- After training, `compute_baseline_statistics` runs the model on the validation set and saves a baseline (image statistics, prediction counts, confidence scores) to `artifacts/drift_baseline_stats.json`.
- `detect_drift` compares the requests logged in the last 7 days with that baseline using Kolmogorov-Smirnov tests on the confidence scores and on the predicted classes. A p-value below 0.05, or a mean confidence that moved by more than 0.1, is reported as drift.
- The `/drift` endpoint runs this check. With no baseline or no requests yet it answers "no drift" with the reason.

## Tests

```bash
uv run pytest                                    # Python: data, model, monitoring, API
cd dagger && go test -v ./pipeline/...           # Go: order and commands of the pipeline steps
```

Both run in GitHub Actions on every push, and the image is only published when both pass.
