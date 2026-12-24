"""Chronological training, benchmarking and export of the fee model.  Usage: python -m ml.train

The target (P90 fee per operation, in stroops) is right-skewed over three orders of magnitude, so every model is
trained on log1p(target) and its prediction is inverted with expm1. Validation is strictly chronological (the last
20% of ledgers), never shuffled. The ensemble is a convex blend (weights >= 0, summing to 1) fitted in log space on
an inner chronological slice of the training data, so the validation ledgers never influence it.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from xgboost import XGBRegressor

from .config import (
    BASE_FEE_FLOOR_STROOPS,
    DEFAULT_TARGET_SOURCE,
    FEATURE_COLUMNS,
    HORIZON_DATASET_PATH,
    MODEL_ARTIFACT_PATH,
    MODEL_DIR,
    MODEL_METADATA_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
)
from .features import postprocess_fee_prediction, prepare_horizon_dataset

MODEL_VERSION = "stellar-fee-v1"
TRAIN_FRACTION = 0.8
BLEND_FRACTION = 0.25  # of the training slice, kept for fitting the ensemble weights


def make_models() -> dict[str, Any]:
    return {
        "random_forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_leaf=2, min_samples_split=10, random_state=RANDOM_STATE, n_jobs=1
        ),
        "hist_gradient_boosting": HistGradientBoostingRegressor(
            max_depth=6, max_iter=60, max_leaf_nodes=20, min_samples_leaf=4, random_state=RANDOM_STATE
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=100, max_depth=8, min_samples_leaf=2, min_samples_split=10, random_state=RANDOM_STATE, n_jobs=1
        ),
        "xgboost": XGBRegressor(
            max_depth=3, n_estimators=80, learning_rate=0.1, min_child_weight=5, random_state=RANDOM_STATE, verbosity=0, n_jobs=1
        ),
        "gradient_boosting": GradientBoostingRegressor(
            max_depth=3, n_estimators=60, min_samples_leaf=4, min_samples_split=10, random_state=RANDOM_STATE
        ),
        "lightgbm": LGBMRegressor(
            max_depth=3, n_estimators=60, num_leaves=15, min_child_samples=5, random_state=RANDOM_STATE, verbose=-1, n_jobs=1
        ),
    }


def evaluate(y_true: pd.Series, pred_log: np.ndarray, weight: pd.Series) -> dict[str, float]:
    """Metrics in stroops (log_mae in log1p space). ``pred_log`` is a prediction in log1p space."""
    y_pred = postprocess_fee_prediction(np.expm1(pred_log))
    return {
        "log_mae": float(mean_absolute_error(np.log1p(y_true), np.log1p(y_pred))),
        "medae": float(median_absolute_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "wmae": float(mean_absolute_error(y_true, y_pred, sample_weight=weight)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 and y_true.nunique() > 1 else float("nan"),
    }


def fit_convex_weights(predictions: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Non-negative weights summing to 1 that minimise MAE on the blend slice (in log space)."""
    n = predictions.shape[1]
    start = np.full(n, 1.0 / n)
    result = minimize(
        lambda w: float(np.mean(np.abs(predictions @ w - y_true))),
        start,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    weights = np.clip(result.x if result.success else start, 0.0, None)
    return weights / weights.sum()


def predict_fee(artifact: dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Per-operation fee prediction (stroops) from a saved artifact."""
    X = X[artifact["feature_columns"]]
    blended = np.zeros(len(X), dtype=float)  # log1p space
    for name, weight in artifact["weights"].items():
        if name == "naive_persistence":
            blended += weight * np.log1p(X["prior_avg_fee"].to_numpy(dtype=float))
        else:
            blended += weight * artifact["models"][name].predict(X)
    return postprocess_fee_prediction(np.expm1(blended), artifact["base_fee_floor"])


def run_training(df: pd.DataFrame | None = None, target_col: str = DEFAULT_TARGET_SOURCE, save: bool = True) -> dict[str, Any]:
    if df is None:
        df = pd.read_csv(HORIZON_DATASET_PATH)
    X, y, w, seq = prepare_horizon_dataset(df, target_col)
    n = len(X)
    if n < 50:
        raise ValueError(f"only {n} usable ledgers; collect more data (>= 50)")
    y_log = np.log1p(y)
    split = int(n * TRAIN_FRACTION)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val, ylog_tr = y[:split], y[split:], y_log[:split]
    w_tr, w_val = w[:split], w[split:]

    # 1) Ensemble weights (log space), fitted on an inner chronological slice of the training data only.
    inner = int(len(X_tr) * (1 - BLEND_FRACTION))
    blend_preds = {}
    for name, model in make_models().items():
        model.fit(X_tr[:inner], ylog_tr[:inner], sample_weight=w_tr[:inner])
        blend_preds[name] = model.predict(X_tr[inner:])
    names = list(blend_preds)
    weights = fit_convex_weights(np.column_stack([blend_preds[k] for k in names]), ylog_tr[inner:].to_numpy())
    ensemble_weights = {name: float(wt) for name, wt in zip(names, weights)}

    # 2) Benchmark on the chronological validation slice, models refit on the full training slice.
    fitted = make_models()
    val_preds: dict[str, np.ndarray] = {"naive_persistence": np.log1p(X_val["prior_avg_fee"].to_numpy(dtype=float))}
    for name, model in fitted.items():
        model.fit(X_tr, ylog_tr, sample_weight=w_tr)
        val_preds[name] = model.predict(X_val)
    val_preds["convex_ensemble"] = sum(ensemble_weights[k] * val_preds[k] for k in names)
    for name, pred in val_preds.items():
        if not np.all(np.isfinite(pred)):
            raise ValueError(f"{name} produced non-finite predictions")
    metrics = {name: evaluate(y_val, pred, w_val) for name, pred in val_preds.items()}

    best = min(metrics, key=lambda k: (metrics[k]["log_mae"], metrics[k]["medae"]))

    # 3) Refit what is needed on all data and export.
    if best == "naive_persistence":
        final_weights, final_models = {"naive_persistence": 1.0}, {}
    elif best == "convex_ensemble":
        final_weights = {k: v for k, v in ensemble_weights.items() if v > 1e-6}
        total = sum(final_weights.values())
        final_weights = {k: v / total for k, v in final_weights.items()}
        final_models = {k: m for k, m in make_models().items() if k in final_weights}
    else:
        final_weights, final_models = {best: 1.0}, {best: make_models()[best]}
    for model in final_models.values():
        model.fit(X, y_log, sample_weight=w)

    artifact = {
        "version": MODEL_VERSION,
        "selected_model": best,
        "models": final_models,
        "weights": final_weights,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "target_source_column": target_col,
        "use_log_target": True,
        "base_fee_floor": BASE_FEE_FLOOR_STROOPS,
    }
    metadata = {
        "version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_source": "Stellar Horizon (mainnet), ledger-level aggregates",
        "ledger_count": int(len(df)),
        "usable_training_rows": int(n),
        "ledger_sequence_range": [int(seq.min()), int(seq.max())],
        "validation_ledger_range": [int(seq.iloc[split]), int(seq.iloc[-1])],
        "target_source_column": target_col,
        "target_column": TARGET_COLUMN,
        "use_log_target": True,
        "feature_columns": FEATURE_COLUMNS,
        "selected_model": best,
        "ensemble_weights": ensemble_weights,
        "validation_metrics": metrics,
    }
    if save:
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, MODEL_ARTIFACT_PATH)
        MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"artifact": artifact, "metadata": metadata}


def print_benchmark(metadata: dict[str, Any]) -> None:
    table = pd.DataFrame(metadata["validation_metrics"]).T.sort_values("log_mae")
    print(table.round(3).to_string())
    print(f"selected: {metadata['selected_model']}  (validation ledgers {metadata['validation_ledger_range']})")


if __name__ == "__main__":
    print_benchmark(run_training()["metadata"])
