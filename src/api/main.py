"""FastAPI inference service.

Run locally:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.routes import router
from src.api.services import ModelRegistry
from src.utils.logger import get_logger

logger = get_logger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    config_path = os.getenv("INFERENCE_CONFIG", "configs/inference.yaml")
    app.state.registry = ModelRegistry(config_path)
    logger.info("API ready — models loaded: %s", app.state.registry.loaded())
    yield


app = FastAPI(
    title="CV MLOps — Pascal VOC inference API",
    description="ONNX Runtime serving for classification / detection / segmentation "
                "models fine-tuned on Pascal VOC. Portfolio project.",
    version="0.1.0",
    lifespan=lifespan,
)
app.include_router(router)
