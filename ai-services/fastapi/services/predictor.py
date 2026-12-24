"""Model loading and fee prediction service.

Appends ``ai-services`` to the END of ``sys.path`` (never index 0) so ``import fastapi`` always resolves to the
installed library rather than the local ``ai-services/fastapi`` directory, while ``ml.*`` stays importable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib

from core.config import AI_SERVICES_DIR

if str(AI_SERVICES_DIR) not in sys.path:
    sys.path.append(str(AI_SERVICES_DIR))

from ml.features import build_inference_frame  # noqa: E402
from ml.train import predict_fee  # noqa: E402
from schemas.fee import FeePredictionRequest, FeePredictionResponse  # noqa: E402

STROOPS_PER_XLM = 10_000_000


def classify_congestion(fee_per_op_stroops: int) -> str:
    if fee_per_op_stroops <= 200:
        return "normal"
    if fee_per_op_stroops <= 5_000:
        return "elevated"
    return "surge"


class FeePredictorService:
    def __init__(self, artifact_path: Path, metadata_path: Path) -> None:
        self.artifact_path = artifact_path
        self.metadata_path = metadata_path
        self.artifact: dict[str, Any] | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return self.artifact is not None

    @property
    def model_version(self) -> str | None:
        return None if self.artifact is None else str(self.artifact.get("version", "unknown"))

    @property
    def selected_model(self) -> str | None:
        return None if self.artifact is None else str(self.artifact.get("selected_model", "unknown"))

    def load(self) -> None:
        if not self.artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.artifact_path}")
        self.artifact = joblib.load(self.artifact_path)
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def predict(self, request: FeePredictionRequest) -> FeePredictionResponse:
        if self.artifact is None:
            raise RuntimeError("Model artifact is not loaded")

        failed_ops = request.prior_operation_count - request.prior_successful_operation_count
        payload = {
            "prior_operation_count": request.prior_operation_count,
            "prior_successful_operation_count": request.prior_successful_operation_count,
            "prior_failed_operation_count": failed_ops,
            "prior_successful_transaction_count": request.prior_successful_transaction_count,
            "prior_failed_transaction_count": request.prior_failed_transaction_count,
            "prior_avg_fee": request.prior_avg_fee,
            "fee_bid_buckets": request.fee_bid_buckets.model_dump(),
        }
        frame = build_inference_frame(payload)
        raw_prediction = float(predict_fee(self.artifact, frame)[0])
        floor_stroops = int(round(float(self.artifact.get("base_fee_floor", 100.0))))
        fee_per_op = max(floor_stroops, int(round(raw_prediction)))
        total_stroops = fee_per_op * request.operation_count

        return FeePredictionResponse(
            operation_count=request.operation_count,
            predicted_fee_per_op_stroops=fee_per_op,
            recommended_total_fee_stroops=total_stroops,
            recommended_total_fee_xlm=f"{total_stroops / STROOPS_PER_XLM:.7f}",
            congestion_level=classify_congestion(fee_per_op),
            target_metric=str(self.artifact.get("target_source_column", "p90_fee_per_op")),
            selected_model=str(self.artifact.get("selected_model", "unknown")),
            model_version=str(self.artifact.get("version", "unknown")),
        )

