"""Vectorized Pure NumPy Intermittent Demand Forecasting Suite.

Implements:
1. CrostonModel (Croston, 1972)
2. SBAModel (Syntetos & Boylan, 2005)
3. TSBModel (Teunter, Syntetos & Babai, 2011)
4. Vectorized 2D batch routines for high-throughput evaluation.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy import stats

from src.models.base import BaseDemandModel


# =============================================================================
# Helper: Compound Bernoulli-Gaussian Quantile Estimator
# =============================================================================

def _compute_compound_quantiles(
    p_hat: float,
    z_level: float,
    sigma_z: float,
    quantiles: Sequence[float],
    h: int,
) -> Dict[float, np.ndarray]:
    """Calculate compound Bernoulli-Gaussian quantiles for intermittent demand.

    Args:
        p_hat: Probability of non-zero demand occurrence in (0, 1].
        z_level: Expected demand magnitude when demand occurs.
        sigma_z: Standard deviation of demand magnitude.
        quantiles: Sequence of target quantiles tau in (0, 1).
        h: Forecast horizon.

    Returns:
        Dict mapping quantile tau -> 1D np.ndarray of length h with non-negative values.
    """
    p_clamped = float(np.clip(p_hat, 0.0, 1.0))
    prob_zero = 1.0 - p_clamped
    out: Dict[float, np.ndarray] = {}

    for tau in sorted(quantiles):
        if tau <= prob_zero or p_clamped <= 1e-9:
            val = 0.0
        else:
            tau_star = (tau - prob_zero) / p_clamped
            tau_star = float(np.clip(tau_star, 1e-6, 1.0 - 1e-6))
            if sigma_z > 1e-9:
                z_score = float(stats.norm.ppf(tau_star))
                val = max(0.0, z_level + z_score * sigma_z)
            else:
                val = max(0.0, z_level)
        out[tau] = np.full(h, fill_value=val, dtype=np.float64)

    # Guarantee monotonicity
    prev_val = 0.0
    for tau in sorted(quantiles):
        out[tau] = np.maximum(out[tau], prev_val)
        prev_val = out[tau][0]

    return out


def _extract_y(args: tuple, kwargs: dict) -> Any:
    """Extract y target from polymorphic fit args."""
    if "y" in kwargs:
        return kwargs["y"]
    if len(args) == 1:
        return args[0]
    if len(args) >= 2:
        first, second = args[0], args[1]
        if (isinstance(first, pd.DataFrame) or (hasattr(first, "ndim") and first.ndim == 2)) and not (
            isinstance(second, pd.DataFrame) or (hasattr(second, "ndim") and second.ndim == 2)
        ):
            return second
        return first
    return None


# =============================================================================
# Single Series Model Classes (OOP BaseDemandModel Interface)
# =============================================================================

class CrostonModel(BaseDemandModel):
    """Croston's (1972) method for intermittent demand forecasting.

    Parameters:
        alpha: Smoothing parameter for demand size and interval (default: 0.10).
    """

    def __init__(self, alpha: float = 0.10, **kwargs: Any) -> None:
        super().__init__(alpha=alpha, **kwargs)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"Smoothing parameter alpha must be in (0, 1], got {alpha}")
        self.alpha: float = alpha
        self.z_level_: float = 0.0
        self.p_interval_: float = 1.0
        self.sigma_z_: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> CrostonModel:
        """Fit Croston model on historical demand series y."""
        y_raw = _extract_y(args, kwargs)
        y_arr = self._to_1d_float_array(y_raw)
        T = len(y_arr)
        self._history_length = T

        pos_indices = np.where(y_arr > 0)[0]
        if len(pos_indices) == 0:
            self.z_level_ = 0.0
            self.p_interval_ = 1.0
            self.sigma_z_ = 0.0
            self.is_fitted = True
            return self

        # Initialize at first non-zero demand
        first_idx = int(pos_indices[0])
        z = float(y_arr[first_idx])
        p = float(first_idx + 1)
        q = 1

        for t in range(first_idx + 1, T):
            if y_arr[t] > 0:
                z = (1.0 - self.alpha) * z + self.alpha * float(y_arr[t])
                p = (1.0 - self.alpha) * p + self.alpha * float(q)
                q = 1
            else:
                q += 1

        self.z_level_ = float(z)
        self.p_interval_ = float(p)
        pos_demands = y_arr[pos_indices]
        self.sigma_z_ = (
            float(np.std(pos_demands, ddof=1)) if len(pos_demands) > 1 else 0.0
        )
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point forecast d_hat = z / p."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if h == 0:
            return np.array([], dtype=np.float64)

        fc = (self.z_level_ / self.p_interval_) if self.p_interval_ > 0 else 0.0
        return np.full(h, fill_value=max(0.0, fc), dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate Compound Bernoulli-Gaussian quantiles."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        p_hat = (1.0 / self.p_interval_) if self.p_interval_ > 0 else 0.0
        return _compute_compound_quantiles(
            p_hat=p_hat,
            z_level=self.z_level_,
            sigma_z=self.sigma_z_,
            quantiles=sorted_q,
            h=h,
        )


class SBAModel(BaseDemandModel):
    """Syntetos-Boylan Approximation (SBA, 2005) model.

    Corrects Croston's positive bias via deflation factor (1 - alpha / 2):
    d_hat_SBA = (1 - alpha / 2) * (z / p)
    """

    def __init__(self, alpha: float = 0.10, **kwargs: Any) -> None:
        super().__init__(alpha=alpha, **kwargs)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"Smoothing parameter alpha must be in (0, 1], got {alpha}")
        self.alpha: float = alpha
        self.z_level_: float = 0.0
        self.p_interval_: float = 1.0
        self.sigma_z_: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> SBAModel:
        """Fit SBA model on historical demand series y."""
        croston = CrostonModel(alpha=self.alpha)
        croston.fit(*args, **kwargs)
        self.z_level_ = croston.z_level_
        self.p_interval_ = croston.p_interval_
        self.sigma_z_ = croston.sigma_z_
        self._history_length = croston._history_length
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate deflated point forecast."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if h == 0:
            return np.array([], dtype=np.float64)

        base_fc = (self.z_level_ / self.p_interval_) if self.p_interval_ > 0 else 0.0
        deflation_factor = 1.0 - (self.alpha / 2.0)
        sba_fc = max(0.0, deflation_factor * base_fc)
        return np.full(h, fill_value=sba_fc, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate Compound Bernoulli-Gaussian quantiles with SBA deflated size."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        p_hat = (1.0 / self.p_interval_) if self.p_interval_ > 0 else 0.0
        deflated_z = (1.0 - self.alpha / 2.0) * self.z_level_
        deflated_sigma = (1.0 - self.alpha / 2.0) * self.sigma_z_
        return _compute_compound_quantiles(
            p_hat=p_hat,
            z_level=deflated_z,
            sigma_z=deflated_sigma,
            quantiles=sorted_q,
            h=h,
        )


class TSBModel(BaseDemandModel):
    """Teunter-Syntetos-Babai (TSB, 2011) model for obsolescence-aware forecasting.

    Parameters:
        alpha: Smoothing parameter for demand size (magnitude).
        beta: Smoothing parameter for demand occurrence probability.
    """

    def __init__(self, alpha: float = 0.15, beta: float = 0.10, **kwargs: Any) -> None:
        super().__init__(alpha=alpha, beta=beta, **kwargs)
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"Smoothing parameter alpha must be in (0, 1], got {alpha}")
        if not (0.0 < beta <= 1.0):
            raise ValueError(f"Smoothing parameter beta must be in (0, 1], got {beta}")
        self.alpha: float = alpha
        self.beta: float = beta
        self.z_level_: float = 0.0
        self.p_prob_: float = 0.0
        self.sigma_z_: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> TSBModel:
        """Fit TSB model updating probability at every period."""
        y_raw = _extract_y(args, kwargs)
        y_arr = self._to_1d_float_array(y_raw)
        T = len(y_arr)
        self._history_length = T

        pos_indices = np.where(y_arr > 0)[0]
        if len(pos_indices) == 0:
            self.z_level_ = 0.0
            self.p_prob_ = 0.0
            self.sigma_z_ = 0.0
            self.is_fitted = True
            return self

        first_idx = int(pos_indices[0])
        z = float(y_arr[first_idx])
        p = 1.0 / float(first_idx + 1)

        for t in range(first_idx + 1, T):
            if y_arr[t] > 0:
                z = (1.0 - self.alpha) * z + self.alpha * float(y_arr[t])
                p = (1.0 - self.beta) * p + self.beta * 1.0
            else:
                p = (1.0 - self.beta) * p

        self.z_level_ = float(z)
        self.p_prob_ = float(p)
        pos_demands = y_arr[pos_indices]
        self.sigma_z_ = (
            float(np.std(pos_demands, ddof=1)) if len(pos_demands) > 1 else 0.0
        )
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point forecast d_hat = P * z."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        if h == 0:
            return np.array([], dtype=np.float64)

        fc = max(0.0, self.p_prob_ * self.z_level_)
        return np.full(h, fill_value=fc, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate Compound Bernoulli-Gaussian quantiles."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)
        return _compute_compound_quantiles(
            p_hat=self.p_prob_,
            z_level=self.z_level_,
            sigma_z=self.sigma_z_,
            quantiles=sorted_q,
            h=h,
        )


# =============================================================================
# High-Throughput 2D Batch Execution Utilities
# =============================================================================

def croston_forecast_batch(
    Y: np.ndarray,
    alpha: float = 0.10,
    h: int = 1,
) -> np.ndarray:
    """Vectorized batch Croston forecasting across N series of length T.

    Args:
        Y: 2D numpy array of shape (N, T) containing historical demands.
        alpha: Smoothing parameter.
        h: Forecast horizon.

    Returns:
        2D numpy array of shape (N, h) with non-negative point forecasts.
    """
    N, T = Y.shape
    z = np.zeros(N, dtype=np.float64)
    p = np.ones(N, dtype=np.float64)
    q = np.ones(N, dtype=np.float64)
    initialized = np.zeros(N, dtype=bool)

    for t in range(T):
        yt = Y[:, t]
        pos = yt > 0

        first_mask = pos & (~initialized)
        if np.any(first_mask):
            z[first_mask] = yt[first_mask]
            p[first_mask] = float(t + 1)
            q[first_mask] = 1.0
            initialized[first_mask] = True

        sub_mask = pos & initialized & (~first_mask)
        if np.any(sub_mask):
            z[sub_mask] = (1.0 - alpha) * z[sub_mask] + alpha * yt[sub_mask]
            p[sub_mask] = (1.0 - alpha) * p[sub_mask] + alpha * q[sub_mask]
            q[sub_mask] = 1.0

        zero_mask = (~pos) & initialized
        q[zero_mask] += 1.0

    point_forecasts = np.where(initialized & (p > 0), z / p, 0.0)
    point_forecasts = np.maximum(0.0, point_forecasts)
    return np.repeat(point_forecasts[:, np.newaxis], h, axis=1)


def sba_forecast_batch(
    Y: np.ndarray,
    alpha: float = 0.10,
    h: int = 1,
) -> np.ndarray:
    """Vectorized batch SBA forecasting across N series of length T."""
    croston_fc = croston_forecast_batch(Y=Y, alpha=alpha, h=h)
    deflation = 1.0 - (alpha / 2.0)
    return np.maximum(0.0, deflation * croston_fc)


def tsb_forecast_batch(
    Y: np.ndarray,
    alpha: float = 0.15,
    beta: float = 0.10,
    h: int = 1,
) -> np.ndarray:
    """Vectorized batch TSB forecasting across N series of length T."""
    N, T = Y.shape
    z = np.zeros(N, dtype=np.float64)
    p = np.zeros(N, dtype=np.float64)
    initialized = np.zeros(N, dtype=bool)

    for t in range(T):
        yt = Y[:, t]
        pos = yt > 0

        first_mask = pos & (~initialized)
        if np.any(first_mask):
            z[first_mask] = yt[first_mask]
            p[first_mask] = 1.0 / float(t + 1)
            initialized[first_mask] = True

        sub_pos = pos & initialized & (~first_mask)
        if np.any(sub_pos):
            z[sub_pos] = (1.0 - alpha) * z[sub_pos] + alpha * yt[sub_pos]
            p[sub_pos] = (1.0 - beta) * p[sub_pos] + beta * 1.0

        zero_mask = (~pos) & initialized
        if np.any(zero_mask):
            p[zero_mask] = (1.0 - beta) * p[zero_mask]

    point_forecasts = np.where(initialized, p * z, 0.0)
    point_forecasts = np.maximum(0.0, point_forecasts)
    return np.repeat(point_forecasts[:, np.newaxis], h, axis=1)


def calibrate_tsb_parameters(
    Y_train: np.ndarray,
    Y_val: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    betas: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
) -> Tuple[float, float, float]:
    """Perform grid search for optimal (alpha, beta) parameters on validation fold minimizing WAPE.

    Args:
        Y_train: Historical demand matrix (N, T_train).
        Y_val: Validation demand matrix (N, T_val).
        alphas: Candidate smoothing parameters for demand level.
        betas: Candidate smoothing parameters for demand probability.

    Returns:
        (best_alpha, best_beta, best_wape)
    """
    denom = np.sum(Y_val)
    if denom == 0:
        return 0.15, 0.10, 0.0

    best_wape = float("inf")
    best_alpha, best_beta = 0.15, 0.10
    h = Y_val.shape[1]

    for a in alphas:
        for b in betas:
            preds = tsb_forecast_batch(Y_train, alpha=a, beta=b, h=h)
            wape = float(np.sum(np.abs(Y_val - preds)) / denom)
            if wape < best_wape:
                best_wape = wape
                best_alpha, best_beta = a, b

    return best_alpha, best_beta, best_wape


def calibrate_croston_sba_parameters(
    Y_train: np.ndarray,
    Y_val: np.ndarray,
    alphas: Sequence[float] = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
) -> Tuple[float, float, float, float]:
    """Perform grid search for optimal alpha in Croston and SBA minimizing WAPE on validation fold.

    Returns:
        (best_alpha_croston, best_wape_croston, best_alpha_sba, best_wape_sba)
    """
    denom = np.sum(Y_val)
    if denom == 0:
        return 0.10, 0.0, 0.10, 0.0

    h = Y_val.shape[1]
    best_wape_c = float("inf")
    best_alpha_c = 0.10
    best_wape_s = float("inf")
    best_alpha_s = 0.10

    for a in alphas:
        c_preds = croston_forecast_batch(Y_train, alpha=a, h=h)
        wape_c = float(np.sum(np.abs(Y_val - c_preds)) / denom)
        if wape_c < best_wape_c:
            best_wape_c = wape_c
            best_alpha_c = a

        s_preds = sba_forecast_batch(Y_train, alpha=a, h=h)
        wape_s = float(np.sum(np.abs(Y_val - s_preds)) / denom)
        if wape_s < best_wape_s:
            best_wape_s = wape_s
            best_alpha_s = a

    return best_alpha_c, best_wape_c, best_alpha_s, best_wape_s
