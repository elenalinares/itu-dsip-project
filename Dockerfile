# Model-serving image. The build context needs artifacts/model.pkl and
# artifacts/drift_baseline_stats.json: Dagger's Publish trains the model
# first and puts them there (locally: run the training step first).
FROM python:3.13-slim

WORKDIR /app

# CPU-only torch, same versions as the training container in dagger/main.go
RUN pip install --no-cache-dir torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY serving/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY serving/ serving/
COPY artifacts/model.pkl artifacts/drift_baseline_stats.json artifacts/

# Shown by /version, so we can see which build is deployed
ARG MODEL_VERSION=dev
ENV MODEL_VERSION=$MODEL_VERSION

EXPOSE 5001

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "5001"]
