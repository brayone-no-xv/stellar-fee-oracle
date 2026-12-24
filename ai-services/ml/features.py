"""Feature engineering shared by training and serving.

Every feature for a target ledger t is computed from ledger t-1 only (``shift(1)``), so nothing from the future leaks
into the model, and the same 12 columns can be built at request time from the previous ledger's telemetry.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import BASE_FEE_FLOOR_STROOPS, BID_COLUMNS, DEFAULT_TARGET_SOURCE, FEATURE_COLUMNS

# horizon column (ledger t-1)  ->  feature column (for ledger t)
_LAG_MAP = {
    "tx_operation_count": "prior_operation_count",
    **{column: column for column in BID_COLUMNS},
    "successful_operation_count": "prior_successful_operation_count",
    "failed_operation_count": "prior_failed_operation_count",
    "successful_transaction_count": "prior_successful_transaction_count",
    "failed_transaction_count": "prior_failed_transaction_count",
}

Prepared = tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]


def prepare_horizon_dataset(df: pd.DataFrame, target_col: str = DEFAULT_TARGET_SOURCE) -> Prepared:
    """Build (X, y, sample_weight, ledger_sequence) from the Horizon ledger table, in chronological order."""
    missing = [c for c in [*_LAG_MAP, target_col, "ledger_sequence"] if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing columns: {missing}")
    ordered = df.sort_values("ledger_sequence").reset_index(drop=True)
    features = pd.DataFrame({new: ordered[old].shift(1) for old, new in _LAG_MAP.items()})
    features["prior_avg_fee"] = ordered[target_col].shift(1)
    features = features[FEATURE_COLUMNS].astype(float)

    target = ordered[target_col].astype(float).clip(lower=BASE_FEE_FLOOR_STROOPS)
    weight = np.maximum(1.0, ordered["tx_operation_count"].astype(float) ** 2)

    keep = features.notna().all(axis=1) & target.notna()
    return (
        features[keep].reset_index(drop=True),
        target[keep].reset_index(drop=True).rename("target_avg_fee"),
        weight[keep].reset_index(drop=True).rename("sample_weight"),
        ordered.loc[keep, "ledger_sequence"].reset_index(drop=True),
    )


def prepare_kaggle_sdf_dataset(data: pd.DataFrame) -> Prepared:
    """The transform of the original Kaggle sdf-dsi-2022 notebook, fixed for pandas 2.x.

    ``data`` is the transaction table (train and test rows together, as the competition notebook did: the per-ledger
    aggregates need the neighbouring ledger). Split the result by ledger sequence afterwards, never by row.
    """
    data = data.copy()
    data["new_operations"] = data["transaction_operation_count"] + data["fee_account"].notna().astype(int)

    per_ledger = data.groupby("prior_ledger_sequence")[["prior_min_fee_charged", "new_operations"]].min()
    per_ledger["avg_fee"] = per_ledger["prior_min_fee_charged"].shift(-1) / per_ledger["new_operations"]
    per_ledger["avg_fee"] = per_ledger["avg_fee"].fillna(BASE_FEE_FLOOR_STROOPS)
    data = data.merge(per_ledger[["avg_fee"]], left_on="prior_ledger_sequence", right_index=True)

    data["new_max_fee_bid"] = data["new_max_fee_bid"].fillna(0) * data["transaction_operation_count"]
    data["max_fee_bid"] = np.maximum(data["new_max_fee_bid"], data["max_fee_bid"])
    data["ave_max_fee_bid"] = data["max_fee_bid"] / data["transaction_operation_count"]

    ops = data["transaction_operation_count"]
    bid = data["ave_max_fee_bid"]
    data["bid_100"] = (bid < 1_000) * ops
    data["bid_1k_10k"] = ((bid >= 1_000) & (bid < 10_000)) * ops
    data["bid_10k_20k"] = ((bid >= 10_000) & (bid < 20_000)) * ops
    data["bid_20k_100k"] = ((bid >= 20_000) & (bid < 100_000)) * ops
    data["bid_100k_1m"] = ((bid >= 100_000) & (bid < 1_000_000)) * ops
    data["bid_ge_1m"] = (bid >= 1_000_000) * ops
    data["prior_failed_operation_count"] = data["prior_operation_count"] - data["prior_successful_operation_count"]
    data["weight"] = ops**2

    agg = {
        "transaction_operation_count": "sum",
        "avg_fee": "min",
        **{column: "sum" for column in BID_COLUMNS},
        "prior_successful_operation_count": "min",
        "prior_failed_operation_count": "min",
        "prior_successful_transaction_count": "min",
        "prior_failed_transaction_count": "min",
        "weight": "sum",
    }
    ledgers = data.groupby("prior_ledger_sequence").agg(agg)
    ledgers["prior_avg_fee"] = ledgers["avg_fee"].shift(1)
    ledgers["prior_operation_count"] = ledgers["transaction_operation_count"].shift(1)
    for column in BID_COLUMNS:
        ledgers[column] = ledgers[column].shift(1)
    ledgers = ledgers.dropna()

    features = ledgers[FEATURE_COLUMNS].astype(float)
    target = ledgers["avg_fee"].astype(float).rename("target_avg_fee")
    weight = ledgers["weight"].astype(float).rename("sample_weight")
    sequence = pd.Series(ledgers.index, name="ledger_sequence")
    return features.reset_index(drop=True), target.reset_index(drop=True), weight.reset_index(drop=True), sequence


def build_inference_frame(payload: Mapping[str, Any]) -> pd.DataFrame:
    """One request payload (the previous ledger's telemetry) -> a 1-row frame with FEATURE_COLUMNS in order.

    Bids may be given directly (``bid_100`` ...) or under ``fee_bid_buckets``. Range validation belongs to the API layer.
    """
    values: dict[str, float] = {}
    buckets = payload.get("fee_bid_buckets") or {}
    for column in FEATURE_COLUMNS:
        if column in payload:
            values[column] = float(payload[column])
        elif column in buckets:
            values[column] = float(buckets[column])
        elif column in BID_COLUMNS:
            values[column] = 0.0
        else:
            raise ValueError(f"missing feature: {column}")
    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def postprocess_fee_prediction(y_pred: np.ndarray | pd.Series, base_fee_floor: float = BASE_FEE_FLOOR_STROOPS) -> np.ndarray:
    """A fee per operation can never be below the network minimum."""
    return np.maximum(base_fee_floor, np.asarray(y_pred, dtype=float))
