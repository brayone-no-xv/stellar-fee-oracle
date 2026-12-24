"""Central configuration for the Stellar fee ML pipeline.

The dataset lives OUTSIDE the repository (default: ``../../wasit-ml-data`` relative to ``ai-services``) because
``test/safety.test.mjs`` scans every file in the repo for 64-hex values, which raw ledger data could contain.
Override with the ``DATASET_DIR`` environment variable.
"""
from __future__ import annotations

import os
from pathlib import Path

AI_SERVICES_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("DATASET_DIR", str(AI_SERVICES_DIR.parent.parent / "wasit-ml-data")))

HORIZON_DATASET_PATH = DATA_DIR / "stellar_ledgers.csv"
EDA_REPORT_PATH = DATA_DIR / "eda_report.json"

MODEL_DIR = AI_SERVICES_DIR / "fastapi" / "models"
MODEL_ARTIFACT_PATH = MODEL_DIR / "stellar_fee_model.joblib"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

HORIZON_MAINNET_URL = os.getenv("STELLAR_HORIZON_URL", "https://horizon.stellar.org")

# The Stellar network minimum fee per operation, in stroops. A fee prediction below it is meaningless.
BASE_FEE_FLOOR_STROOPS = 100.0

BID_COLUMNS = ["bid_100", "bid_1k_10k", "bid_10k_20k", "bid_20k_100k", "bid_100k_1m", "bid_ge_1m"]

FEATURE_COLUMNS = [
    "prior_operation_count",
    *BID_COLUMNS,
    "prior_successful_operation_count",
    "prior_failed_operation_count",
    "prior_successful_transaction_count",
    "prior_failed_transaction_count",
    "prior_avg_fee",
]
TARGET_COLUMN = "target_avg_fee"
# Which Horizon column becomes the target. The median fee per operation is the base fee in ~96% of ledgers, so it
# carries almost no signal; the P90 fee per operation (what it takes to be among the better-paying transactions of a
# ledger) varies strongly with congestion.
DEFAULT_TARGET_SOURCE = "p90_fee_per_op"

RANDOM_STATE = 42
