"""Quantitative Evaluation Metrics for Hospital Demand Forecasting.

Implements vectorized WAPE, MAE, RMSE, and Pinball Loss with zero-division safety,
non-negative guards, input coercion, and consolidated multi-metric evaluation.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import pandas as pd


def _to_1d_array(arr: Any) -> np.ndarray:
    """Coerce arbitrary array-like or series input into a 1D float64 numpy array."""
    if arr is None:
        return np.array([], dtype=np.float64)
    if hasattr(arr, "to_numpy"):
        res = arr.to_numpy(dtype=np.float64)
    elif hasattr(arr, "values"):
        res = np.asarray(arr.values, dtype=np.float64)
    else:
        res = np.asarray(arr, dtype=np.float64)
    return np.squeeze(res).astype(np.float64, copy=False)


def calculate_wape(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
    eps: float = 0.0,
) -> float:
    """Calculate Weighted Absolute Percentage Error (WAPE).

    Formula: WAPE = sum(|y_true - y_pred|) / sum(y_true)

    Zero Handling:
    - If sum(y_true) == 0 and sum(y_pred) == 0: returns 0.0 (perfect zero forecast).
    - If sum(y_true) == 0 and sum(y_pred) > 0: returns 1.0 (bounded penalty).
    """
    yt = _to_1d_array(y_true)
    yp = _to_1d_array(y_pred)

    if len(yt) == 0:
        return 0.0

    denom = float(np.sum(yt))
    num = float(np.sum(np.abs(yt - yp)))

    if denom <= 0.0:
        return 0.0 if num == 0.0 else 1.0

    if eps > 0.0:
        return float(num / (denom + eps))

    return float(num / denom)


def calculate_mae(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
) -> float:
    """Calculate Mean Absolute Error (MAE) in clinical base units."""
    yt = _to_1d_array(y_true)
    yp = _to_1d_array(y_pred)

    if len(yt) == 0:
        return 0.0

    return float(np.mean(np.abs(yt - yp)))


def calculate_rmse(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
) -> float:
    """Calculate Root Mean Squared Error (RMSE)."""
    yt = _to_1d_array(y_true)
    yp = _to_1d_array(y_pred)

    if len(yt) == 0:
        return 0.0

    mse = float(np.mean((yt - yp) ** 2))
    return float(np.sqrt(max(0.0, mse)))


def calculate_pinball_loss(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred_q: Union[np.ndarray, pd.Series, Sequence[float]],
    tau: float,
) -> float:
    """Calculate Pinball Loss (Quantile Loss) for a specified quantile tau in (0, 1).

    Formula:
        loss = max(tau * (y - q), (tau - 1) * (y - q))
        PinballLoss_tau = mean(loss)
    """
    if not (0.0 < tau < 1.0):
        raise ValueError(f"Quantile tau must be strictly between 0 and 1, got {tau}")

    yt = _to_1d_array(y_true)
    yq = _to_1d_array(y_pred_q)

    if len(yt) == 0:
        return 0.0

    diff = yt - yq
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return float(np.mean(loss))


def evaluate_all_metrics(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
    y_quantiles: Optional[Dict[float, Union[np.ndarray, Sequence[float]]]] = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
) -> Dict[str, float]:
    """Compute consolidated dictionary of forecasting evaluation metrics.

    Returns:
        dict: {'wape': float, 'mae': float, 'rmse': float, 'pinball_0.1': float, ...}
    """
    yt = _to_1d_array(y_true)
    yp = _to_1d_array(y_pred)

    results: Dict[str, float] = {
        "wape": calculate_wape(yt, yp),
        "mae": calculate_mae(yt, yp),
        "rmse": calculate_rmse(yt, yp),
    }

    if y_quantiles is not None:
        for q in quantiles:
            key = f"pinball_{q:g}"
            if q in y_quantiles:
                results[key] = calculate_pinball_loss(yt, y_quantiles[q], tau=q)
            elif float(q) in y_quantiles:
                results[key] = calculate_pinball_loss(yt, y_quantiles[float(q)], tau=q)

    return results


# Alias for evaluate_all_metrics matching dispatch specifications
evaluate_forecast = evaluate_all_metrics
