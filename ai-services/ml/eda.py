"""Exploratory data analysis of the collected Horizon ledger table.  Usage: python -m ml.eda"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from .config import DEFAULT_TARGET_SOURCE, EDA_REPORT_PATH, FEATURE_COLUMNS, HORIZON_DATASET_PATH
from .features import prepare_horizon_dataset

QUANTILES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
SUMMARY_COLUMNS = [
    "min_fee_per_op",
    "median_fee_per_op",
    "p90_fee_per_op",
    "mean_fee_per_op",
    "total_operation_count",
    "tx_operation_count",
]


def run_eda(df: pd.DataFrame | None = None, target_col: str = DEFAULT_TARGET_SOURCE, write: bool = True) -> dict[str, Any]:
    if df is None:
        df = pd.read_csv(HORIZON_DATASET_PATH)
    df = df.sort_values("ledger_sequence").reset_index(drop=True)
    seq = df["ledger_sequence"]
    report: dict[str, Any] = {
        "rows": int(len(df)),
        "ledger_sequence_min": int(seq.min()),
        "ledger_sequence_max": int(seq.max()),
        "sequence_gaps": int((seq.diff().dropna() != 1).sum()),
        "missing_values": {c: int(n) for c, n in df.isna().sum().items() if n},
        "quantiles": {},
        "pct_ledgers_median_fee_above_base": float((df["median_fee_per_op"] > df["base_fee_in_stroops"]).mean() * 100),
        "pct_ledgers_p90_fee_above_base": float((df["p90_fee_per_op"] > df["base_fee_in_stroops"]).mean() * 100),
        "target_col": target_col,
        "target_unique_values": int(df[target_col].nunique()),
    }
    for column in SUMMARY_COLUMNS:
        if column in df:
            report["quantiles"][column] = {f"q{int(q * 100)}": float(v) for q, v in df[column].quantile(QUANTILES).items()}

    X, y, _, _ = prepare_horizon_dataset(df, target_col)
    correlations = X.apply(lambda col: col.corr(y, method="spearman")).fillna(0.0)
    report["spearman_with_target"] = {c: float(correlations[c]) for c in FEATURE_COLUMNS}

    if write:
        EDA_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        EDA_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_report(report: dict[str, Any]) -> None:
    print(f"rows={report['rows']}  ledgers {report['ledger_sequence_min']}..{report['ledger_sequence_max']}  gaps={report['sequence_gaps']}")
    print(f"missing values: {report['missing_values'] or 'none'}")
    print(f"ledgers with median fee > base fee: {report['pct_ledgers_median_fee_above_base']:.1f}%")
    print(f"ledgers with p90 fee > base fee:    {report['pct_ledgers_p90_fee_above_base']:.1f}%")
    print(f"unique target values ({report['target_col']}): {report['target_unique_values']}")
    print(pd.DataFrame(report["quantiles"]).T.round(2).to_string())
    print("spearman(feature, target):")
    print(pd.Series(report["spearman_with_target"]).round(3).to_string())


if __name__ == "__main__":
    print_report(run_eda())
