"""Universal Abstract Base Interface for Hospital Demand Forecasting Models.

Defines the contract for all demand forecasting algorithms in the doctoral suite,
enforcing non-negativity guarantees (d_hat >= 0.0), quantile monotonic sorting,
robust input validation, and seamless polymorphic compatibility between univariate
time-series and feature-based supervised regressors.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd


class BaseDemandModel(ABC):
    """Universal abstract base class for hospital demand forecasting models."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize base model with configurable hyperparameters."""
        self.is_fitted: bool = False
        self.params: Dict[str, Any] = kwargs
        self._history_length: int = 0

    @abstractmethod
    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> BaseDemandModel:
        """Fit model to historical target series y and optional feature matrix X.

        Accepts flexible signatures:
        - fit(y, X=None)
        - fit(X, y)
        - fit(y=y, X=X)
        """
        pass

    @abstractmethod
    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point forecasts for future periods.

        Polymorphic interface:
        - If h_or_X is an integer: interpreted as horizon h (number of future steps).
        - If h_or_X is an array or DataFrame: interpreted as X_future, with h = len(h_or_X).

        Returns:
            1D np.ndarray of length h with non-negative forecasts (d_hat >= 0.0).
        """
        pass

    @abstractmethod
    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantile forecasts for inventory risk simulation.

        Accepts flexible polymorphic signatures:
        - predict_quantiles(quantiles, h_or_X=1, X_future=None)
        - predict_quantiles(h_or_X, quantiles=[...])
        - predict_quantiles(quantiles=[...], h=1)

        Returns:
            Dict mapping quantile tau -> 1D np.ndarray of length h with d_hat_tau >= 0.0.
        """
        pass

    def evaluate(
        self,
        y_true: Union[np.ndarray, pd.Series, Sequence[float]],
        y_pred: np.ndarray,
        y_pred_quantiles: Optional[Dict[float, np.ndarray]] = None,
    ) -> Dict[str, float]:
        """Compute standard evaluation metrics (WAPE, MAE, RMSE, Pinball Loss).

        Args:
            y_true: Ground truth observed demands.
            y_pred: Point forecasts.
            y_pred_quantiles: Optional dictionary of quantile forecasts.

        Returns:
            Dictionary of calculated performance metrics.
        """
        from src.models.metrics import evaluate_all_metrics

        return evaluate_all_metrics(
            y_true=self._to_1d_float_array(y_true),
            y_pred=self._to_1d_float_array(y_pred),
            y_quantiles=y_pred_quantiles,
        )

    # -------------------------------------------------------------------------
    # Shared Input Coercion & Validation Utilities
    # -------------------------------------------------------------------------

    @staticmethod
    def _to_1d_float_array(arr: Any) -> np.ndarray:
        """Convert arbitrary array-like input into a contiguous 1D float64 numpy array."""
        if arr is None:
            return np.array([], dtype=np.float64)
        if hasattr(arr, "to_numpy"):
            np_arr = arr.to_numpy(dtype=np.float64)
        elif hasattr(arr, "values"):
            np_arr = np.asarray(arr.values, dtype=np.float64)
        else:
            np_arr = np.asarray(arr, dtype=np.float64)
        return np.squeeze(np_arr).astype(np.float64, copy=False)

    @staticmethod
    def _to_2d_float_array(arr: Any) -> np.ndarray:
        """Convert DataFrame, Series, or array to a 2D float64 numpy array."""
        if arr is None:
            raise ValueError("Input feature matrix cannot be None.")
        if hasattr(arr, "to_numpy"):
            np_arr = arr.to_numpy(dtype=np.float64)
        elif hasattr(arr, "values"):
            np_arr = np.asarray(arr.values, dtype=np.float64)
        else:
            np_arr = np.asarray(arr, dtype=np.float64)
        if np_arr.ndim == 1:
            np_arr = np_arr.reshape(-1, 1)
        return np_arr.astype(np.float64, copy=False)

    @staticmethod
    def _clip_non_negative(arr: np.ndarray) -> np.ndarray:
        """Sanitize non-finite values (NaN, +inf, -inf) and enforce strict non-negativity."""
        sanitized = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return np.maximum(0.0, np.asarray(sanitized, dtype=np.float64))

    @classmethod
    def _resolve_horizon_and_features(
        cls,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
    ) -> Tuple[int, Optional[np.ndarray]]:
        """Extract horizon h and feature matrix X_future from polymorphic inputs."""
        if isinstance(h_or_X, (int, np.integer)):
            h = int(h_or_X)
            if h < 0:
                raise ValueError(f"Forecast horizon h must be non-negative, got {h}")
            feat = (
                X_future.to_numpy(dtype=np.float64)
                if hasattr(X_future, "to_numpy")
                else (np.asarray(X_future, dtype=np.float64) if X_future is not None else None)
            )
            return h, feat
        else:
            # h_or_X is a feature matrix or DataFrame
            feat = (
                h_or_X.to_numpy(dtype=np.float64)
                if hasattr(h_or_X, "to_numpy")
                else np.asarray(h_or_X, dtype=np.float64)
            )
            if feat.ndim == 1:
                feat = feat.reshape(-1, 1)
            h = len(feat)
            return h, feat

    @staticmethod
    def _validate_quantiles(quantiles: Sequence[float]) -> List[float]:
        """Validate that all quantiles reside strictly inside (0, 1) and return sorted."""
        q_list = [float(q) for q in quantiles]
        for q in q_list:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Quantile tau must be strictly between 0 and 1, got {q}")
        return sorted(q_list)

    @classmethod
    def _parse_quantile_args(
        cls,
        *args: Any,
        default_quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        **kwargs: Any,
    ) -> Tuple[List[float], Union[int, np.ndarray, pd.DataFrame], Optional[Any]]:
        """Polymorphically resolve (quantiles, h_or_X, X_future) from args and kwargs.

        Supports both:
        - predict_quantiles(quantiles, h_or_X=1, X_future=None)
        - predict_quantiles(X, quantiles=[...])
        - predict_quantiles(quantiles=[...], h=1)
        """
        quantiles: Optional[Sequence[float]] = kwargs.get("quantiles", None)
        h_or_X: Any = kwargs.get("h_or_X", kwargs.get("h", kwargs.get("X", None)))
        X_future: Any = kwargs.get("X_future", None)

        pos_args = list(args)
        if len(pos_args) == 1:
            first = pos_args[0]
            if isinstance(first, (int, np.integer)) or isinstance(first, (pd.DataFrame, np.ndarray)):
                h_or_X = first
            elif isinstance(first, (list, tuple, np.ndarray)) and all(
                isinstance(v, (float, int, np.floating)) and 0.0 < float(v) < 1.0 for v in first
            ):
                quantiles = first
            else:
                h_or_X = first
        elif len(pos_args) >= 2:
            first, second = pos_args[0], pos_args[1]
            if isinstance(first, (list, tuple, np.ndarray)) and all(
                isinstance(v, (float, int, np.floating)) and 0.0 < float(v) < 1.0 for v in first
            ):
                quantiles = first
                h_or_X = second
            else:
                h_or_X = first
                quantiles = second
            if len(pos_args) >= 3:
                X_future = pos_args[2]

        if quantiles is None:
            quantiles = default_quantiles
        if h_or_X is None:
            h_or_X = 1

        sorted_q = cls._validate_quantiles(quantiles)
        return sorted_q, h_or_X, X_future

    def _check_is_fitted(self) -> None:
        """Raise error if predict is called on an unfitted model."""
        if not self.is_fitted:
            raise RuntimeError(
                f"{self.__class__.__name__} is not fitted yet. Call 'fit' before predicting."
            )
