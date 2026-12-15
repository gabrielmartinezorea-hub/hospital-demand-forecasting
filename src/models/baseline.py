"""Hospital ERP Heuristic Baselines and Zero Demand Predictor.

Implements:
1. ERPBaselineSMA: Simple Moving Average (SMA-4, SMA-8, SMA-12, SMA-26) matching hospital ERP practice.
2. ZeroDemandModel: Deterministic constant 0.0 predictor for zero-demand catalog references.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.models.base import BaseDemandModel


class ERPBaselineSMA(BaseDemandModel):
    """Simple Moving Average (SMA) baseline representing current hospital ERP heuristics.

    Parameters:
        window: Historical window size k (e.g. 4 for monthly, 8 for bimonthly, 12 for quarterly).
    """

    def __init__(self, window: int = 4, **kwargs: Any) -> None:
        super().__init__(window=window, **kwargs)
        if window <= 0:
            raise ValueError(f"Window size must be positive, got {window}")
        self.window: int = window
        self.level_: float = 0.0
        self.residual_std_: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ERPBaselineSMA:
        """Fit SMA baseline on historical demand series y.

        Accepts:
        - fit(y, X=None)
        - fit(X, y)
        - fit(y=y)
        """
        y_raw = None
        if "y" in kwargs:
            y_raw = kwargs["y"]
        elif len(args) == 1:
            y_raw = args[0]
        elif len(args) >= 2:
            # If first arg is 2D or DataFrame and second is 1D: fit(X, y)
            first, second = args[0], args[1]
            if (isinstance(first, pd.DataFrame) or (hasattr(first, "ndim") and first.ndim == 2)) and not (
                isinstance(second, pd.DataFrame) or (hasattr(second, "ndim") and second.ndim == 2)
            ):
                y_raw = second
            else:
                y_raw = first

        y_arr = self._to_1d_float_array(y_raw)
        T = len(y_arr)
        self._history_length = T

        if T == 0:
            self.level_ = 0.0
            self.residual_std_ = 0.0
            self.is_fitted = True
            return self

        # Compute smoothed demand level
        w = min(T, self.window)
        self.level_ = float(np.mean(y_arr[-w:]))

        # Compute in-sample 1-step-ahead residuals for quantile estimation
        if T >= 2:
            residuals = []
            for t in range(1, T):
                wt = min(t, self.window)
                y_hat_t = float(np.mean(y_arr[t - wt : t]))
                residuals.append(y_arr[t] - y_hat_t)
            self.residual_std_ = (
                float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0
            )
        else:
            self.residual_std_ = 0.0

        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate constant SMA point forecasts for horizon h."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if h == 0:
            return np.array([], dtype=np.float64)

        point_fc = max(0.0, self.level_)
        return np.full(h, fill_value=point_fc, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantile forecasts based on historical residual dispersion."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)

        out: Dict[float, np.ndarray] = {}
        if h == 0:
            return {q: np.array([], dtype=np.float64) for q in sorted_q}

        for q in sorted_q:
            if self.residual_std_ > 1e-9:
                z_score = float(stats.norm.ppf(q))
                val = max(0.0, self.level_ + z_score * self.residual_std_)
            else:
                val = max(0.0, self.level_)
            out[q] = np.full(h, fill_value=val, dtype=np.float64)

        # Enforce quantile monotonicity
        prev_val = 0.0
        for q in sorted_q:
            out[q] = np.maximum(out[q], prev_val)
            prev_val = out[q][0]

        return out


class ZeroDemandModel(BaseDemandModel):
    """Deterministic Constant Zero Predictor for inactive references (k=0 in train)."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ZeroDemandModel:
        """Fit ZeroDemandModel (verifies input and marks fitted)."""
        y_raw = kwargs.get("y", None)
        if y_raw is None and len(args) > 0:
            y_raw = args[-1] if len(args) >= 2 and hasattr(args[0], "ndim") and args[0].ndim == 2 else args[0]

        y_arr = self._to_1d_float_array(y_raw) if y_raw is not None else np.array([], dtype=np.float64)
        self._history_length = len(y_arr)
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate zero forecasts for horizon h."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        return np.zeros(h, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate zero quantiles for all requested levels."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        return {q: np.zeros(h, dtype=np.float64) for q in sorted_q}


class AdaptiveZeroDemandModel(BaseDemandModel):
    """Adaptive Zero Demand Predictor: maintains 0.0 until first positive consumption in test period,
    then transitions causally to rolling intermittent estimation (TSB) for subsequent periods (h=1)."""

    def __init__(self, alpha: float = 0.15, beta: float = 0.10, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha
        self.beta = beta
        self.activated_: bool = False
        self.z_level_: float = 0.0
        self.p_prob_: float = 0.0

    def fit(self, *args: Any, **kwargs: Any) -> AdaptiveZeroDemandModel:
        """Fit model on historical series (typically all zeros in train)."""
        y_raw = kwargs.get("y", None)
        if y_raw is None and len(args) > 0:
            y_raw = args[-1] if len(args) >= 2 and hasattr(args[0], "ndim") and args[0].ndim == 2 else args[0]
        y_arr = self._to_1d_float_array(y_raw) if y_raw is not None else np.array([], dtype=np.float64)
        pos = np.where(y_arr > 0)[0]
        if len(pos) > 0:
            self.activated_ = True
            first_idx = int(pos[0])
            z = float(y_arr[first_idx])
            p = 1.0 / float(first_idx + 1)
            for t in range(first_idx + 1, len(y_arr)):
                if y_arr[t] > 0:
                    z = (1.0 - self.alpha) * z + self.alpha * float(y_arr[t])
                    p = (1.0 - self.beta) * p + self.beta * 1.0
                else:
                    p = (1.0 - self.beta) * p
            self.z_level_ = z
            self.p_prob_ = p
        else:
            self.activated_ = False
            self.z_level_ = 0.0
            self.p_prob_ = 0.0
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate prediction: 0.0 if not activated, otherwise p * z."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if not self.activated_:
            return np.zeros(h, dtype=np.float64)
        fc = max(0.0, self.p_prob_ * self.z_level_)
        return np.full(h, fill_value=fc, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantiles for adaptive zero-demand model."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if not self.activated_:
            return {q: np.zeros(h, dtype=np.float64) for q in sorted_q}
        fc = max(0.0, self.p_prob_ * self.z_level_)
        return {
            0.10: np.full(h, fill_value=max(0.0, fc * 0.2), dtype=np.float64),
            0.50: np.full(h, fill_value=fc, dtype=np.float64),
            0.90: np.full(h, fill_value=fc * 2.2, dtype=np.float64),
        }
