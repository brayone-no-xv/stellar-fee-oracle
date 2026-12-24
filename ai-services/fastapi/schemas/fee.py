"""Pydantic v2 request/response contracts for the Stellar Fee Oracle API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class FeeBidBuckets(BaseModel):
    """Operation counts in the previous ledger grouped by max fee bid per operation (stroops)."""

    model_config = ConfigDict(extra="forbid")

    bid_100: int = Field(default=0, ge=0, le=100_000)
    bid_1k_10k: int = Field(default=0, ge=0, le=100_000)
    bid_10k_20k: int = Field(default=0, ge=0, le=100_000)
    bid_20k_100k: int = Field(default=0, ge=0, le=100_000)
    bid_100k_1m: int = Field(default=0, ge=0, le=100_000)
    bid_ge_1m: int = Field(default=0, ge=0, le=100_000)

    def total_operations(self) -> int:
        return (
            self.bid_100
            + self.bid_1k_10k
            + self.bid_10k_20k
            + self.bid_20k_100k
            + self.bid_100k_1m
            + self.bid_ge_1m
        )


class FeePredictionRequest(BaseModel):
    """Telemetry from the prior closed Stellar ledger plus the caller's target transaction size."""

    model_config = ConfigDict(extra="forbid")

    operation_count: int = Field(..., ge=1, le=100, description="Operations in the transaction to submit (1..100).")
    prior_avg_fee: float = Field(..., ge=100.0, le=10_000_000.0, description="Prior ledger P90 fee per op in stroops.")
    prior_operation_count: int = Field(..., ge=0, le=100_000, description="Total operations in the prior ledger.")
    prior_successful_operation_count: int = Field(
        ..., ge=0, le=100_000, description="Successful operations in the prior ledger."
    )
    prior_successful_transaction_count: int = Field(
        ..., ge=0, le=50_000, description="Successful transactions in the prior ledger."
    )
    prior_failed_transaction_count: int = Field(
        ..., ge=0, le=50_000, description="Failed transactions in the prior ledger."
    )
    fee_bid_buckets: FeeBidBuckets = Field(default_factory=FeeBidBuckets)

    @model_validator(mode="after")
    def validate_consistency(self) -> "FeePredictionRequest":
        if self.prior_successful_operation_count > self.prior_operation_count:
            raise ValueError("prior_successful_operation_count cannot exceed prior_operation_count")
        bucket_sum = self.fee_bid_buckets.total_operations()
        if bucket_sum > self.prior_operation_count:
            raise ValueError("sum of fee_bid_buckets cannot exceed prior_operation_count")
        return self


class FeePredictionResponse(BaseModel):
    operation_count: int
    predicted_fee_per_op_stroops: int
    recommended_total_fee_stroops: int
    recommended_total_fee_xlm: str
    congestion_level: Literal["normal", "elevated", "surge"]
    target_metric: str
    selected_model: str
    model_version: str


class HealthResponse(BaseModel):
    ok: bool
    model_loaded: bool
    model_version: str | None = None
    selected_model: str | None = None

