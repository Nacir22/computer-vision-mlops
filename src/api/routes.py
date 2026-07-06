"""API routes. Model loading lives in services.ModelRegistry (app.state)."""
from __future__ import annotations

import time

import numpy as np
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from src.api.schemas import (
    BenchmarkResponse,
    ClassificationResponse,
    DetectionResponse,
    HealthResponse,
    ModelInfoResponse,
    SegmentationResponse,
)
from src.api.services import ModelRegistry, decode_upload

router = APIRouter()


def _registry(request: Request) -> ModelRegistry:
    return request.app.state.registry


def _require(registry: ModelRegistry, task: str) -> None:
    if task not in registry.models:
        raise HTTPException(status_code=503,
                            detail=f"{task} model not loaded — export it first "
                                   f"(src/inference/export_onnx.py --task {task})")


async def _read_image(registry: ModelRegistry, file: UploadFile):
    if file.content_type not in registry.cfg.api.allowed_content_types:
        raise HTTPException(status_code=415,
                            detail=f"Unsupported content type {file.content_type}; "
                                   f"use one of {list(registry.cfg.api.allowed_content_types)}")
    data = await file.read()
    try:
        return decode_upload(data, registry.cfg.api.max_upload_mb)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", models_loaded=_registry(request).loaded())


@router.get("/model/info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    return ModelInfoResponse(models=_registry(request).info())


@router.post("/predict/classification", response_model=ClassificationResponse)
async def predict_classification(request: Request,
                                 file: UploadFile = File(...)) -> ClassificationResponse:
    registry = _registry(request)
    _require(registry, "classification")
    image = await _read_image(registry, file)
    return registry.predict_classification(image)


@router.post("/predict/detection", response_model=DetectionResponse)
async def predict_detection(request: Request,
                            file: UploadFile = File(...)) -> DetectionResponse:
    registry = _registry(request)
    _require(registry, "detection")
    image = await _read_image(registry, file)
    return registry.predict_detection(image)


@router.post("/predict/segmentation", response_model=SegmentationResponse)
async def predict_segmentation(
    request: Request,
    file: UploadFile = File(...),
    return_mask: bool = Query(False, description="Include base64 PNG of the mask"),
) -> SegmentationResponse:
    registry = _registry(request)
    _require(registry, "segmentation")
    image = await _read_image(registry, file)
    return registry.predict_segmentation(image, return_mask=return_mask)


@router.post("/benchmark", response_model=BenchmarkResponse)
def benchmark(request: Request,
              task: str = Query("classification"),
              iterations: int = Query(50, ge=1, le=500)) -> BenchmarkResponse:
    """Quick in-process latency benchmark of a loaded model."""
    registry = _registry(request)
    _require(registry, task)
    model = registry.models[task]

    shape_cfg = {"classification": (1, 3, registry.cfg.models.classification.image_size,
                                    registry.cfg.models.classification.image_size),
                 "segmentation": (1, 3, registry.cfg.models.segmentation.image_size,
                                  registry.cfg.models.segmentation.image_size),
                 "detection": (1, 3, 600, 800)}
    batch = np.random.rand(*shape_cfg[task]).astype(np.float32)

    for _ in range(5):  # warmup
        model.run(batch)
    times = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        model.run(batch)
        times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(times)
    return BenchmarkResponse(task=task, provider=model.provider, iterations=iterations,
                             mean_ms=round(float(arr.mean()), 2),
                             p95_ms=round(float(np.percentile(arr, 95)), 2),
                             fps=round(float(1000 / arr.mean()), 1))
