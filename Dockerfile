# CPU serving image — torch-free (ONNX Runtime only), ~600 MB.
#
# GPU variant (optional, untested here): swap base for
# nvidia/cuda:12.1-runtime-ubuntu22.04 + onnxruntime-gpu and run with --gpus all.

FROM python:3.10-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Serving needs only a small dependency subset — keep the image lean.
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Code + configs + exported models
COPY src/ src/
COPY configs/ configs/
COPY models/onnx/ models/onnx/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
