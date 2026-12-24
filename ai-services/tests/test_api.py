"""Unit and API tests for the Stellar Fee Oracle FastAPI microservice."""
from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

FASTAPI_DIR = Path(__file__).resolve().parents[1] / "fastapi"
if str(FASTAPI_DIR) not in sys.path:
    sys.path.insert(0, str(FASTAPI_DIR))

from main import app  # noqa: E402

VALID_PAYLOAD = {
    "operation_count": 5,
    "prior_avg_fee": 5056,
    "prior_operation_count": 513,
    "prior_successful_operation_count": 500,
    "prior_successful_transaction_count": 120,
    "prior_failed_transaction_count": 3,
    "fee_bid_buckets": {
        "bid_100": 350,
        "bid_1k_10k": 100,
        "bid_10k_20k": 30,
        "bid_20k_100k": 25,
        "bid_100k_1m": 8,
        "bid_ge_1m": 0,
    },
}


def test_health_reports_loaded_model() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["ok"] is True
        assert data["model_loaded"] is True
        assert data["model_version"] == "stellar-fee-v1"
        assert isinstance(data["selected_model"], str) and len(data["selected_model"]) > 0


def test_predict_fee_valid_request() -> None:
    with TestClient(app) as client:
        response = client.post("/v1/predict/fee", json=VALID_PAYLOAD)
        assert response.status_code == 200
        data = response.json()
        assert data["operation_count"] == 5
        assert isinstance(data["predicted_fee_per_op_stroops"], int)
        assert data["predicted_fee_per_op_stroops"] >= 100
        assert data["recommended_total_fee_stroops"] == data["predicted_fee_per_op_stroops"] * 5
        assert data["recommended_total_fee_xlm"] == f"{data['recommended_total_fee_stroops'] / 10_000_000:.7f}"
        assert data["congestion_level"] in {"normal", "elevated", "surge"}
        assert data["target_metric"] == "p90_fee_per_op"
        assert data["model_version"] == "stellar-fee-v1"


def test_predict_fee_default_buckets() -> None:
    payload = {k: v for k, v in VALID_PAYLOAD.items() if k != "fee_bid_buckets"}
    with TestClient(app) as client:
        response = client.post("/v1/predict/fee", json=payload)
        assert response.status_code == 200
        assert response.json()["predicted_fee_per_op_stroops"] >= 100


def test_predict_fee_rejects_invalid_payloads() -> None:
    invalid_cases = [
        {"note": "missing fee prediction telemetry"},
        {**VALID_PAYLOAD, "operation_count": 0},
        {**VALID_PAYLOAD, "operation_count": 101},
        {**VALID_PAYLOAD, "prior_avg_fee": 50},
        {**VALID_PAYLOAD, "prior_successful_operation_count": 600},
        {
            **VALID_PAYLOAD,
            "fee_bid_buckets": {
                "bid_100": 600,
                "bid_1k_10k": 0,
                "bid_10k_20k": 0,
                "bid_20k_100k": 0,
                "bid_100k_1m": 0,
                "bid_ge_1m": 0,
            },
        },
        {**VALID_PAYLOAD, "unexpected_field": 123},
    ]
    with TestClient(app) as client:
        for bad_payload in invalid_cases:
            response = client.post("/v1/predict/fee", json=bad_payload)
            assert response.status_code == 422, f"expected 422 for {bad_payload}"

