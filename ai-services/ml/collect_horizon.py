"""Collect real ledger-level fee telemetry from the public Stellar Horizon API.

Only numeric aggregates are stored (no transaction or ledger hashes), so the CSV is safe to keep anywhere.
Usage:  python -m ml.collect_horizon --ledgers 250
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from typing import Any

import httpx
import pandas as pd

from .config import BID_COLUMNS, HORIZON_DATASET_PATH, HORIZON_MAINNET_URL

MAX_TX_PAGES_PER_LEDGER = 5
CONCURRENCY = 4
RETRY_STATUS = {429, 500, 502, 503, 504}


async def _get_json(client: httpx.AsyncClient, url: str, params: dict[str, Any] | None = None, retries: int = 6) -> dict:
    delay = 1.0
    for attempt in range(retries):
        try:
            response = await client.get(url, params=params)
            if response.status_code in RETRY_STATUS:
                retry_after = response.headers.get("retry-after")
                await asyncio.sleep(float(retry_after) if retry_after and retry_after.isdigit() else delay)
                delay = min(delay * 2, 30.0)
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt == retries - 1:
                raise
            await asyncio.sleep(delay)
            delay = min(delay * 2, 30.0)
    raise RuntimeError(f"Horizon kept answering with a retryable status for {url}")


def _bid_bucket(bid_per_op: float) -> str:
    if bid_per_op < 1_000:
        return "bid_100"
    if bid_per_op < 10_000:
        return "bid_1k_10k"
    if bid_per_op < 20_000:
        return "bid_10k_20k"
    if bid_per_op < 100_000:
        return "bid_20k_100k"
    if bid_per_op < 1_000_000:
        return "bid_100k_1m"
    return "bid_ge_1m"


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q * (len(ordered) - 1))))
    return float(ordered[index])


def summarize_ledger(ledger: dict, transactions: list[dict]) -> dict[str, Any]:
    """Turn one Horizon ledger plus its transactions into one numeric row."""
    base_fee = float(ledger.get("base_fee_in_stroops", 100))
    row: dict[str, Any] = {
        "ledger_sequence": int(ledger["sequence"]),
        "closed_at": ledger.get("closed_at"),
        "base_fee_in_stroops": base_fee,
        "max_tx_set_size": int(ledger.get("max_tx_set_size", 0) or 0),
        "successful_transaction_count": int(ledger.get("successful_transaction_count", 0) or 0),
        "failed_transaction_count": int(ledger.get("failed_transaction_count", 0) or 0),
        "successful_operation_count": int(ledger.get("operation_count", 0) or 0),
        # Horizon: operation_count counts successful operations; tx_set_operation_count counts all of them.
        "total_operation_count": int(ledger.get("tx_set_operation_count") or ledger.get("operation_count", 0) or 0),
        "tx_count_sampled": len(transactions),
        **{column: 0 for column in BID_COLUMNS},
    }
    fees_per_op: list[float] = []
    tx_ops = 0
    for tx in transactions:
        ops = int(tx.get("operation_count", 1) or 1)
        fee_bump = tx.get("fee_bump_transaction")
        effective_ops = ops + (1 if fee_bump else 0)
        max_fee = float(tx.get("max_fee", 0) or 0)
        if fee_bump:
            max_fee = max(max_fee, float(fee_bump.get("max_fee", 0) or 0))
        tx_ops += ops
        row[_bid_bucket(max_fee / effective_ops)] += ops
        fees_per_op.append(float(tx.get("fee_charged", 0) or 0) / effective_ops)
    row["tx_operation_count"] = tx_ops
    row["failed_operation_count"] = max(0, row["total_operation_count"] - row["successful_operation_count"])
    if fees_per_op:
        row["min_fee_per_op"] = min(fees_per_op)
        row["median_fee_per_op"] = float(statistics.median(fees_per_op))
        row["p90_fee_per_op"] = _percentile(fees_per_op, 0.9)
        row["mean_fee_per_op"] = float(statistics.fmean(fees_per_op))
    else:
        for name in ("min_fee_per_op", "median_fee_per_op", "p90_fee_per_op", "mean_fee_per_op"):
            row[name] = base_fee
    return row


async def _fetch_transactions(client: httpx.AsyncClient, sem: asyncio.Semaphore, sequence: int) -> list[dict]:
    transactions: list[dict] = []
    url: str | None = f"{HORIZON_MAINNET_URL}/ledgers/{sequence}/transactions"
    params: dict[str, Any] | None = {"limit": 200, "include_failed": "true"}
    for _ in range(MAX_TX_PAGES_PER_LEDGER):
        async with sem:
            page = await _get_json(client, url, params)
        records = page.get("_embedded", {}).get("records", [])
        transactions.extend(records)
        if len(records) < 200:
            break
        url, params = page["_links"]["next"]["href"], None
    return transactions


async def collect(n_ledgers: int) -> pd.DataFrame:
    started = time.time()
    async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": "wasit-stellar-fee-oracle/0.1"}) as client:
        ledgers: list[dict] = []
        url: str | None = f"{HORIZON_MAINNET_URL}/ledgers"
        params: dict[str, Any] | None = {"order": "desc", "limit": min(200, n_ledgers)}
        while url and len(ledgers) < n_ledgers:
            page = await _get_json(client, url, params)
            records = page.get("_embedded", {}).get("records", [])
            if not records:
                break
            ledgers.extend(records)
            url, params = page["_links"]["next"]["href"], None
        ledgers = ledgers[:n_ledgers]

        sem = asyncio.Semaphore(CONCURRENCY)
        all_tx = await asyncio.gather(*(_fetch_transactions(client, sem, int(ld["sequence"])) for ld in ledgers))

    rows = [summarize_ledger(ld, txs) for ld, txs in zip(ledgers, all_tx)]
    df = pd.DataFrame(rows).sort_values("ledger_sequence").reset_index(drop=True)
    HORIZON_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(HORIZON_DATASET_PATH, index=False)
    print(
        f"collected {len(df)} ledgers, sequence {df['ledger_sequence'].min()}..{df['ledger_sequence'].max()}, "
        f"{time.time() - started:.1f}s -> {HORIZON_DATASET_PATH}"
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Stellar ledger fee telemetry from Horizon.")
    parser.add_argument("--ledgers", type=int, default=250)
    args = parser.parse_args()
    asyncio.run(collect(args.ledgers))


if __name__ == "__main__":
    main()
