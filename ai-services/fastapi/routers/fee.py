"""HTTP routes for health checks and Stellar fee predictions."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from schemas.fee import FeePredictionRequest, FeePredictionResponse, HealthResponse
from services.predictor import FeePredictorService

router = APIRouter()


def _get_predictor(request: Request) -> FeePredictorService:
    predictor: FeePredictorService | None = getattr(request.app.state, "predictor", None)
    if predictor is None or not predictor.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="fee prediction model is not loaded",
        )
    return predictor


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: FeePredictorService | None = getattr(request.app.state, "predictor", None)
    loaded = bool(predictor and predictor.is_loaded)
    if not loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="fee prediction model is not loaded",
        )
    return HealthResponse(
        ok=True,
        model_loaded=True,
        model_version=predictor.model_version,
        selected_model=predictor.selected_model,
    )


@router.post("/v1/predict/fee", response_model=FeePredictionResponse)
def predict_fee_endpoint(payload: FeePredictionRequest, request: Request) -> FeePredictionResponse:
    predictor = _get_predictor(request)
    return predictor.predict(payload)

