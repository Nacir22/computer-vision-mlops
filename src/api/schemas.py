"""Pydantic response/request schemas for the inference API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    models_loaded: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    task: str
    path: str
    provider: str
    input_shape: list[int | str]
    loaded: bool


class ModelInfoResponse(BaseModel):
    models: list[ModelInfo]


class ClassPrediction(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)


class ClassificationResponse(BaseModel):
    predictions: list[ClassPrediction]
    threshold: float
    latency_ms: float
    model: str = "classification"


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    box: list[float] = Field(description="[x1, y1, x2, y2] in original image pixels")


class DetectionResponse(BaseModel):
    detections: list[Detection]
    score_threshold: float
    latency_ms: float
    model: str = "detection"


class SegmentationResponse(BaseModel):
    class_percentages: dict[str, float] = Field(
        description="Fraction of pixels per predicted class (background omitted)")
    mask_shape: list[int]
    mask_png_base64: str | None = Field(
        default=None, description="Optional colorized mask (set ?return_mask=true)")
    latency_ms: float
    model: str = "segmentation"


class BenchmarkResponse(BaseModel):
    task: str
    provider: str
    iterations: int
    mean_ms: float
    p95_ms: float
    fps: float


class ErrorResponse(BaseModel):
    detail: str
