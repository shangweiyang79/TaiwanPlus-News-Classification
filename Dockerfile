# Cloud Run Job image for the monthly classification pipeline.
#
# The DistilBERT weights (257 MB) are baked into the image rather than fetched
# from GCS at start-up: a Cloud Run Job has no warm layer to cache them in, so
# pulling at run time would pay the download on every single execution while
# also making the run depend on one more thing being present. Baking them in
# also makes the image itself the model artifact — `docker inspect` tells you
# exactly which weights produced a given month's labels.
#
# Build:  gcloud builds submit --tag <region>-docker.pkg.dev/<proj>/<repo>/news-classify
# Run:    see deploy/README.md

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# CPU-only torch. The default wheel pulls ~2 GB of CUDA libraries that a Cloud
# Run Job can never use — this cuts the image roughly in half.
COPY requirements-pipeline.txt .
RUN pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        -r requirements-pipeline.txt

# Code and model. `data/splits/train.csv` is not test data here — it is where
# the Gemini few-shot examples are drawn from, so the prompt cannot be built
# without it.
COPY pipeline/            ./pipeline/
COPY scripts/             ./scripts/
COPY configs/             ./configs/
COPY models/improved_model_distilbert/  ./models/improved_model_distilbert/
COPY data/splits/train.csv              ./data/splits/train.csv

# Fingerprint the weights ONCE, at build time. The running job then reads a
# 12-char file instead of hashing 257 MB on every execution, and the value is
# frozen into the image alongside the weights it describes.
RUN python -c "import hashlib, pathlib; w = pathlib.Path('models/improved_model_distilbert/model.safetensors'); d = hashlib.sha256(w.read_bytes()).hexdigest(); pathlib.Path('models/improved_model_distilbert/weights.sha256').write_text(d); print('weights sha256:', d[:12])"

# Fail the build rather than the 03:00 run if an import or artifact is missing.
RUN python -c "import pipeline.run_month, pipeline.storage" \
 && python -m pipeline.test_enrich \
 && python -m pipeline.test_program \
 && python -m pipeline.test_bq_inputs \
 && python -m pipeline.test_topics \
 && python -c "\
from pathlib import Path; import joblib; \
le = joblib.load('models/improved_model_distilbert/label_encoder.pkl'); \
n = len(le.classes_); \
assert n == 9, f'label encoder has {n} classes, expected 9'; \
assert Path('data/splits/train.csv').exists(); \
print('image check ok:', n, 'classes')"  && python -c "from pipeline import config as C; print('model_version:', C.MODEL_VERSION)"

ENTRYPOINT ["python", "-m", "pipeline.run_month"]
