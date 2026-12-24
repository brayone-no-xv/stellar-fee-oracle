"""Entrypoint for the Stellar Fee Oracle FastAPI microservice.

Run locally:
    uvicorn main:app --app-dir ai-services/fastapi --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from core.config import settings
from routers.fee import router as fee_router
from services.predictor import FeePredictorService


@asynccontextmanager
async def lifespan(app: FastAPI):
    predictor = FeePredictorService(
        artifact_path=settings.model_artifact_path,
        metadata_path=settings.model_metadata_path,
    )
    predictor.load()
    app.state.predictor = predictor
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    app.include_router(fee_router)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"error": "internal inference error"})

    return app


app = create_app()

