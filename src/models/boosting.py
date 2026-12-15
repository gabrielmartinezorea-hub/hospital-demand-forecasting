"""Boosting and Decomposable Time-Series Forecasting Models for Hospital Demand.

Contains:
- LightGBMDemandModel: Multi-feature LightGBM regressor with dedicated quantile regressors.
- RollingXGBoostModel: XGBoost regressor with volatility feature support and quantile estimation.
- ProphetDemandModel: Prophet wrapper with weekly seasonality, date formatting, and log suppression.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import contextlib
import io
import logging
import os
import sys
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import ndtri

from src.models.base import BaseDemandModel

# Suppress Prophet and cmdstanpy verbose logs at module level
warnings.filterwarnings("ignore", message=".*Importing plotly failed.*")
logging.getLogger("cmdstanpy").setLevel(logging.CRITICAL)
logging.getLogger("prophet").setLevel(logging.CRITICAL)


def _extract_xy(args: tuple, kwargs: dict) -> Tuple[Any, Any]:
    """Extract (X, y) from flexible polymorphic fit arguments."""
    X = kwargs.get("X", None)
    y = kwargs.get("y", None)
    if X is not None and y is not None:
        return X, y
    if len(args) == 1:
        # Only one argument passed: assume y if 1D or X if 2D
        return None, args[0]
    if len(args) >= 2:
        # Standard supervised convention: fit(X, y)
        return args[0], args[1]
    return X, y


# ==============================================================================
# 1. LightGBM Demand Model
# ==============================================================================

class LightGBMDemandModel(BaseDemandModel):
    """Multi-feature LightGBM regressor for continuous hospital demand forecasting.

    Specialized for the Smooth demand quadrant (ADI < 1.32, CV² < 0.49).
    Natively supports multi-feature inputs (autoregressive lags, rolling statistics,
    calendar indicators) and fits dedicated quantile regressors for safety stock
    estimation without quantile crossing.
    """

    def __init__(
        self,
        objective: str = "huber",
        alpha: float = 1.35,
        n_estimators: int = 100,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        min_child_samples: int = 5,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
        clip_non_negative: bool = True,
        quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.objective = objective
        self.alpha = alpha
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.clip_non_negative = clip_non_negative
        self.quantiles = tuple(sorted(quantiles))

        self.point_model_: Optional[Any] = None
        self.quantile_models_: Dict[float, Any] = {}
        self.feature_names_: Optional[List[str]] = None
        self.n_features_in_: int = 0
        self._is_constant_zero: bool = False
        self._constant_value: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> LightGBMDemandModel:
        """Fit point regressor and dedicated quantile models.

        Accepts:
        - fit(X, y)
        - fit(X=X, y=y)
        """
        import lightgbm as lgb

        X_raw, y_raw = _extract_xy(args, kwargs)

        if isinstance(X_raw, pd.DataFrame):
            self.feature_names_ = list(X_raw.columns)

        X_arr = self._to_2d_float_array(X_raw)
        y_arr = self._to_1d_float_array(y_raw)

        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self._history_length = n_samples

        if n_samples == 0:
            raise ValueError("Cannot fit LightGBMDemandModel with 0 samples.")

        y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
        if y_min == y_max:
            self._is_constant_zero = (y_min == 0.0)
            self._constant_value = y_min
            self.is_fitted = True
            return self

        effective_min_child = max(1, min(self.min_child_samples, n_samples // 4))

        # 1. Fit Point Regressor
        point_params = {
            "objective": self.objective,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": effective_min_child,
            "subsample": self.subsample,
            "subsample_freq": 1 if self.subsample < 1.0 else 0,
            "colsample_bytree": self.colsample_bytree,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbose": -1,
        }
        if self.objective == "huber":
            point_params["alpha"] = self.alpha

        self.point_model_ = lgb.LGBMRegressor(**point_params)
        self.point_model_.fit(X_arr, y_arr)

        # 2. Fit Dedicated Quantile Regressors
        self.quantile_models_ = {}
        for tau in self.quantiles:
            qm = lgb.LGBMRegressor(
                objective="quantile",
                alpha=tau,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=effective_min_child,
                subsample=self.subsample,
                subsample_freq=1 if self.subsample < 1.0 else 0,
                colsample_bytree=self.colsample_bytree,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbose=-1,
            )
            qm.fit(X_arr, y_arr)
            self.quantile_models_[tau] = qm

        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point demand forecasts strictly >= 0.0."""
        self._check_is_fitted()
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return np.zeros(h, dtype=np.float64)
        if self._constant_value > 0.0 and self.point_model_ is None:
            return np.full(h, self._constant_value, dtype=np.float64)

        if feat is None:
            raise ValueError("LightGBMDemandModel requires feature matrix X for prediction.")

        preds = self.point_model_.predict(feat)
        if self.clip_non_negative:
            preds = np.maximum(0.0, preds)
        return np.asarray(preds, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantile forecasts enforcing non-negativity and monotonicity."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return {tau: np.zeros(h, dtype=np.float64) for tau in sorted_q}

        if feat is None:
            raise ValueError("LightGBMDemandModel requires feature matrix X for quantile prediction.")

        raw_q_matrix = []
        for tau in sorted_q:
            if tau in self.quantile_models_:
                model = self.quantile_models_[tau]
                q_pred = model.predict(feat)
            else:
                q_pred = self.predict(feat) + (tau - 0.5) * 1.0
            raw_q_matrix.append(q_pred)

        q_arr = np.column_stack(raw_q_matrix)
        q_arr = np.maximum.accumulate(q_arr, axis=1)
        if self.clip_non_negative:
            q_arr = np.maximum(0.0, q_arr)

        return {
            tau: q_arr[:, idx].astype(np.float64)
            for idx, tau in enumerate(sorted_q)
        }

    def get_feature_importances(self) -> pd.Series:
        """Return feature importances as a pandas Series for clinical XAI."""
        if not self.is_fitted or self.point_model_ is None:
            return pd.Series(dtype=np.float64)
        names = self.feature_names_ or [f"f_{i}" for i in range(self.n_features_in_)]
        return pd.Series(
            self.point_model_.feature_importances_,
            index=names,
            name="importance",
        ).sort_values(ascending=False)


# ==============================================================================
# 2. Rolling XGBoost Model
# ==============================================================================

class RollingXGBoostModel(BaseDemandModel):
    """XGBoost regressor specialized in handling high demand volatility.

    Specialized for the Erratic demand quadrant (ADI < 1.32, CV² >= 0.49).
    Supports multi-feature volatility indicators with Pseudo-Huber loss.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        objective: str = "reg:pseudohubererror",
        random_state: int = 42,
        n_jobs: int = -1,
        clip_non_negative: bool = True,
        quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.objective = objective
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.clip_non_negative = clip_non_negative
        self.quantiles = tuple(sorted(quantiles))

        self.point_model_: Optional[Any] = None
        self.quantile_model_: Optional[Any] = None
        self.feature_names_: Optional[List[str]] = None
        self.n_features_in_: int = 0
        self._is_constant_zero: bool = False
        self._constant_value: float = 0.0

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> RollingXGBoostModel:
        """Fit point regressor and multi-alpha quantile regressor."""
        import xgboost as xgb

        X_raw, y_raw = _extract_xy(args, kwargs)

        if isinstance(X_raw, pd.DataFrame):
            self.feature_names_ = list(X_raw.columns)

        X_arr = self._to_2d_float_array(X_raw)
        y_arr = self._to_1d_float_array(y_raw)

        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self._history_length = n_samples

        if n_samples == 0:
            raise ValueError("Cannot fit RollingXGBoostModel with 0 samples.")

        y_min, y_max = float(np.min(y_arr)), float(np.max(y_arr))
        if y_min == y_max:
            self._is_constant_zero = (y_min == 0.0)
            self._constant_value = y_min
            self.is_fitted = True
            return self

        # 1. Fit Point Model
        self.point_model_ = xgb.XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            objective=self.objective,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=0,
        )
        self.point_model_.fit(X_arr, y_arr)

        # 2. Fit Multi-Quantile Model
        try:
            self.quantile_model_ = xgb.XGBRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=self.subsample,
                colsample_bytree=self.colsample_bytree,
                objective="reg:quantileerror",
                quantile_alpha=list(self.quantiles),
                random_state=self.random_state,
                n_jobs=self.n_jobs,
                verbosity=0,
            )
            self.quantile_model_.fit(X_arr, y_arr)
        except Exception:
            self.quantile_model_ = None

        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point forecasts strictly >= 0.0."""
        self._check_is_fitted()
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return np.zeros(h, dtype=np.float64)
        if self._constant_value > 0.0 and self.point_model_ is None:
            return np.full(h, self._constant_value, dtype=np.float64)

        if feat is None:
            raise ValueError("RollingXGBoostModel requires feature matrix X for prediction.")

        preds = self.point_model_.predict(feat)
        if self.clip_non_negative:
            preds = np.maximum(0.0, preds)
        return np.asarray(preds, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantile forecasts enforcing non-negativity and monotonicity."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return {tau: np.zeros(h, dtype=np.float64) for tau in sorted_q}

        if feat is None:
            raise ValueError("RollingXGBoostModel requires feature matrix X for quantile prediction.")

        if self.quantile_model_ is not None and sorted_q == list(self.quantiles):
            raw_preds = self.quantile_model_.predict(feat)
            if raw_preds.ndim == 1 and len(sorted_q) == 1:
                q_arr = raw_preds.reshape(-1, 1)
            else:
                q_arr = raw_preds
        else:
            base_pred = self.predict(feat)
            sigma = float(np.std(base_pred)) if len(base_pred) > 1 else 1.0
            q_arr = np.column_stack([
                base_pred + sigma * ndtri(tau) for tau in sorted_q
            ])

        q_arr = np.maximum.accumulate(q_arr, axis=1)
        if self.clip_non_negative:
            q_arr = np.maximum(0.0, q_arr)

        return {
            tau: q_arr[:, idx].astype(np.float64)
            for idx, tau in enumerate(sorted_q)
        }


# ==============================================================================
# 3. Prophet Demand Model
# ==============================================================================

class ProphetDemandModel(BaseDemandModel):
    """Additive decomposable time-series model wrapper for hospital pharmacy demand.

    Specialized for the Smooth demand quadrant.
    Features:
    - Weekly date alignment and automatic frequency detection.
    - Yearly Fourier seasonality (captures annual clinical cycles).
    - Daily and intra-week seasonality disabled (weekly data).
    - Hard non-negativity floor clipping.
    - 100% silent logging (completely suppresses cmdstanpy, stan, and prophet warnings).
    """

    def __init__(
        self,
        growth: str = "linear",
        yearly_seasonality: Union[bool, str, int] = 5,
        weekly_seasonality: bool = False,
        daily_seasonality: bool = False,
        seasonality_mode: str = "additive",
        interval_width: float = 0.80,
        suppress_logs: bool = True,
        clip_non_negative: bool = True,
        date_col: str = "fecha_semana",
        start_date: str = "2022-01-01",
        freq: str = "7D",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.growth = growth
        self.yearly_seasonality = yearly_seasonality
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.seasonality_mode = seasonality_mode
        self.interval_width = interval_width
        self.suppress_logs = suppress_logs
        self.clip_non_negative = clip_non_negative
        self.date_col = date_col
        self.start_date = start_date
        self.freq = freq

        self.model_: Optional[Any] = None
        self.last_train_date_: Optional[pd.Timestamp] = None
        self.train_dates_: Optional[pd.Series] = None
        self._is_constant_zero: bool = False
        self._constant_value: float = 0.0

    @staticmethod
    @contextlib.contextmanager
    def _silence_all() -> Any:
        """Context manager redirecting stdout/stderr to devnull."""
        try:
            null_fds = [os.open(os.devnull, os.O_RDWR) for _ in range(2)]
            save_fds = [os.dup(1), os.dup(2)]
            try:
                os.dup2(null_fds[0], 1)
                os.dup2(null_fds[1], 2)
                yield
            finally:
                os.dup2(save_fds[0], 1)
                os.dup2(save_fds[1], 2)
                for fd in null_fds + save_fds:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        except Exception:
            # Safe fallback if low-level descriptor duplication is not permitted
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = io.StringIO(), io.StringIO()
            try:
                yield
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr

    def _extract_df(
        self,
        X: Union[np.ndarray, pd.DataFrame, None],
        y: Optional[Union[np.ndarray, pd.Series]] = None,
    ) -> pd.DataFrame:
        """Extract canonical Prophet DataFrame with columns ['ds', 'y']."""
        if y is None:
            raise ValueError("Target demand y must be provided.")

        y_arr = self._to_1d_float_array(y)
        n = len(y_arr)

        if isinstance(X, pd.DataFrame):
            if self.date_col in X.columns:
                ds_series = pd.to_datetime(X[self.date_col])
            elif "ds" in X.columns:
                ds_series = pd.to_datetime(X["ds"])
            elif isinstance(X.index, pd.DatetimeIndex):
                ds_series = pd.Series(X.index)
            else:
                ds_series = pd.date_range(start=self.start_date, periods=n, freq=self.freq)
        elif isinstance(y, pd.Series) and isinstance(y.index, pd.DatetimeIndex):
            ds_series = pd.Series(y.index)
        else:
            ds_series = pd.date_range(start=self.start_date, periods=n, freq=self.freq)

        df = pd.DataFrame({"ds": ds_series.values, "y": y_arr})
        return df.sort_values("ds").reset_index(drop=True)

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ProphetDemandModel:
        """Fit Prophet model on historical demand with log suppression."""
        from prophet import Prophet

        X_raw, y_raw = _extract_xy(args, kwargs)
        df = self._extract_df(X_raw, y_raw)
        n_samples = len(df)
        self._history_length = n_samples

        if n_samples == 0:
            raise ValueError("Cannot fit ProphetDemandModel with 0 samples.")

        y_min, y_max = float(df["y"].min()), float(df["y"].max())
        if y_min == y_max:
            self._is_constant_zero = (y_min == 0.0)
            self._constant_value = y_min
            self.last_train_date_ = df["ds"].iloc[-1]
            self.is_fitted = True
            return self

        self.last_train_date_ = df["ds"].iloc[-1]
        self.train_dates_ = df["ds"].copy()

        self.model_ = Prophet(
            growth=self.growth,
            yearly_seasonality=self.yearly_seasonality,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            seasonality_mode=self.seasonality_mode,
            interval_width=self.interval_width,
        )

        if self.suppress_logs:
            try:
                with self._silence_all():
                    self.model_.fit(df)
            except Exception:
                self.model_.fit(df)
        else:
            self.model_.fit(df)

        self.is_fitted = True
        return self

    def _make_future_df(self, h_or_X: Any) -> pd.DataFrame:
        """Generate prediction DataFrame containing the future 'ds' column."""
        if isinstance(h_or_X, (int, np.integer)):
            h = int(h_or_X)
            if self.model_ is not None:
                return self.model_.make_future_dataframe(periods=h, freq=self.freq, include_history=False)
            last_dt = self.last_train_date_ if self.last_train_date_ is not None else pd.Timestamp(self.start_date)
            return pd.DataFrame({"ds": pd.date_range(start=last_dt + pd.Timedelta(days=7), periods=h, freq=self.freq)})

        if isinstance(h_or_X, pd.DataFrame):
            if self.date_col in h_or_X.columns:
                return pd.DataFrame({"ds": pd.to_datetime(h_or_X[self.date_col])})
            if "ds" in h_or_X.columns:
                return pd.DataFrame({"ds": pd.to_datetime(h_or_X["ds"])})

        h = len(h_or_X) if hasattr(h_or_X, "__len__") else int(h_or_X)
        last_dt = self.last_train_date_ if self.last_train_date_ is not None else pd.Timestamp(self.start_date)
        future_dates = pd.date_range(start=last_dt + pd.Timedelta(days=7), periods=h, freq=self.freq)
        return pd.DataFrame({"ds": future_dates})

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate point demand forecasts strictly >= 0.0."""
        self._check_is_fitted()
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return np.zeros(h, dtype=np.float64)
        if self._constant_value > 0.0 and self.model_ is None:
            return np.full(h, self._constant_value, dtype=np.float64)

        future_df = self._make_future_df(h_or_X)

        if self.suppress_logs:
            try:
                with self._silence_all():
                    forecast = self.model_.predict(future_df)
            except Exception:
                forecast = self.model_.predict(future_df)
        else:
            forecast = self.model_.predict(future_df)

        yhat = forecast["yhat"].values
        if self.clip_non_negative:
            yhat = np.maximum(0.0, yhat)
        return np.asarray(yhat, dtype=np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Generate quantile forecasts from Prophet posterior samples or intervals."""
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, _ = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return {tau: np.zeros(h, dtype=np.float64) for tau in sorted_q}

        future_df = self._make_future_df(h_or_X)

        if self.suppress_logs:
            try:
                with self._silence_all():
                    samples = self.model_.predictive_samples(future_df)
            except Exception:
                samples = self.model_.predictive_samples(future_df)
        else:
            samples = self.model_.predictive_samples(future_df)

        yhat_samples = samples["yhat"]  # Shape: (h, 1000)

        raw_q = []
        for tau in sorted_q:
            q_vals = np.percentile(yhat_samples, tau * 100.0, axis=1)
            raw_q.append(q_vals)

        q_arr = np.column_stack(raw_q)
        q_arr = np.maximum.accumulate(q_arr, axis=1)
        if self.clip_non_negative:
            q_arr = np.maximum(0.0, q_arr)

        return {
            tau: q_arr[:, idx].astype(np.float64)
            for idx, tau in enumerate(sorted_q)
        }


class SmoothSpecialistModel(BaseDemandModel):
    """Specialized Smooth demand quadrant model implementing scale-normalized Huber loss (Eq. 7).

    Trains a dedicated LightGBM regressor with Huber loss (delta = 1.35) on scale-normalized
    residuals anchored to the causal moving average trend, combined with global GBDT
    regularization for high-volume references. Eliminates cross-sectional base-score upward
    bias on low-volume high-cost biologics while capturing regular seasonal demand dynamics.
    """

    def __init__(
        self,
        specialist_model: Optional[LightGBMDemandModel] = None,
        global_model: Optional[LightGBMDemandModel] = None,
        gamma: float = 0.20,
        tau: float = 500.0,
        alpha: float = 1.35,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.specialist_model = specialist_model or LightGBMDemandModel(
            objective="huber",
            alpha=alpha,
            num_leaves=15,
            learning_rate=0.03,
            min_child_samples=10,
            n_estimators=100,
            random_state=random_state,
        )
        self.global_model = global_model
        self.gamma = gamma
        self.tau = tau
        self.objective = "huber"
        self.alpha = alpha
        self.random_state = random_state
        self.huber_z_model_: Optional[Any] = None
        self.feature_cols_: Optional[List[str]] = None
        self.is_fitted = False

    @property
    def point_model_(self) -> Optional[Any]:
        """Return underlying Huber LightGBM booster for inspection."""
        return self.huber_z_model_ if self.huber_z_model_ is not None else self.specialist_model.point_model_

    @staticmethod
    def _extract_base_and_scale(
        X_raw: Any,
        base_anchor: Optional[np.ndarray] = None,
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        from src.models.features import FEATURE_COLUMNS
        if isinstance(X_raw, pd.DataFrame):
            feat_cols = [c for c in FEATURE_COLUMNS if c in X_raw.columns]
            X_feat = X_raw[feat_cols] if feat_cols else X_raw
            if base_anchor is not None:
                base = np.asarray(base_anchor, dtype=np.float64)
            elif "rolling_mean_26" in X_raw.columns:
                base = X_raw["rolling_mean_26"].to_numpy(dtype=np.float64)
            elif "rolling_mean_12" in X_raw.columns:
                base = X_raw["rolling_mean_12"].to_numpy(dtype=np.float64)
            else:
                base = np.zeros(len(X_raw), dtype=np.float64)

            if "rolling_mad_8" in X_raw.columns and "rolling_std_12" in X_raw.columns:
                mad8 = X_raw["rolling_mad_8"].to_numpy(dtype=np.float64)
                std12 = X_raw["rolling_std_12"].to_numpy(dtype=np.float64)
                scale = np.maximum(0.5, 1.4826 * mad8 + 0.5 * std12)
            else:
                scale = np.ones(len(X_raw), dtype=np.float64)
            return X_feat, np.maximum(0.0, base), scale

        arr = np.asarray(X_raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        X_feat = pd.DataFrame(arr)
        base = np.asarray(base_anchor, dtype=np.float64) if base_anchor is not None else np.zeros(len(arr))
        scale = np.ones(len(arr), dtype=np.float64)
        return X_feat, np.maximum(0.0, base), scale

    def fit(self, *args: Any, **kwargs: Any) -> SmoothSpecialistModel:
        import lightgbm as lgb
        base_anchor = kwargs.pop("base_anchor", None)
        X_raw, y_raw = _extract_xy(args, kwargs)
        y_arr = self._to_1d_float_array(y_raw)
        X_feat, base, scale = self._extract_base_and_scale(X_raw, base_anchor=base_anchor)
        self.feature_cols_ = list(X_feat.columns)

        z_target = (y_arr - base) / scale
        self.huber_z_model_ = lgb.LGBMRegressor(
            objective="huber",
            alpha=self.alpha,
            n_estimators=100,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=max(1, min(10, len(y_arr) // 4)),
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.huber_z_model_.fit(X_feat, z_target)
        self.specialist_model.fit(X_feat, y_arr)
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        target_X = X_future if X_future is not None else h_or_X
        X_feat, base, scale = self._extract_base_and_scale(target_X)
        if self.huber_z_model_ is not None:
            z_pred = self.huber_z_model_.predict(X_feat)
            p_huber = np.maximum(0.0, base + self.gamma * scale * z_pred)
        else:
            p_huber = np.maximum(0.0, self.specialist_model.predict(X_feat))

        if self.global_model is not None:
            p_glob = np.maximum(0.0, self.global_model.predict(X_feat))
            w = np.clip(base / self.tau, 0.0, 0.5)
            return np.maximum(0.0, w * p_glob + (1.0 - w) * p_huber)
        return p_huber

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        target_X = X_future if X_future is not None else h_or_X
        X_feat, _, _ = self._extract_base_and_scale(target_X)
        return self.specialist_model.predict_quantiles(X_feat, quantiles=sorted_q)


class ErraticSpecialistModel(BaseDemandModel):
    """Specialized Erratic demand quadrant model (Eqs. 9-12).

    Combines a dedicated RollingXGBoostModel fitted on Erratic references (with MAD
    and dynamic volatility ratio R_vol) and global XGBoost regularization, applying
    scale-aware damping on low-volume high-cost references.
    """

    def __init__(
        self,
        specialist_model: Optional[RollingXGBoostModel] = None,
        global_model: Optional[RollingXGBoostModel] = None,
        weight_specialist: float = 0.30,
        tau: float = 30.0,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.specialist_model = specialist_model or RollingXGBoostModel(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=5,
            random_state=random_state,
            n_jobs=-1,
        )
        self.global_model = global_model
        self.weight_specialist = weight_specialist
        self.tau = tau
        self.is_fitted = False

    def fit(self, *args: Any, **kwargs: Any) -> ErraticSpecialistModel:
        X_raw, y_raw = _extract_xy(args, kwargs)
        X_feat, _, _ = SmoothSpecialistModel._extract_base_and_scale(X_raw)
        self.specialist_model.fit(X_feat, y_raw)
        self.is_fitted = True
        return self

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        target_X = X_future if X_future is not None else h_or_X
        X_feat, base26, _ = SmoothSpecialistModel._extract_base_and_scale(target_X)
        base12 = (
            target_X["rolling_mean_12"].to_numpy(dtype=np.float64)
            if isinstance(target_X, pd.DataFrame) and "rolling_mean_12" in target_X.columns
            else base26
        )
        p_spec = np.maximum(0.0, self.specialist_model.predict(X_feat))
        if self.global_model is not None:
            p_glob = np.maximum(0.0, self.global_model.predict(X_feat))
            p_blend = self.weight_specialist * p_spec + (1.0 - self.weight_specialist) * p_glob
        else:
            p_blend = p_spec
        p_low = np.minimum(p_blend, 1.15 * np.maximum(0.0, base26))
        w = np.clip(np.maximum(0.0, base12) / self.tau, 0.0, 1.0)
        return np.maximum(0.0, w * p_blend + (1.0 - w) * p_low)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        target_X = X_future if X_future is not None else h_or_X
        X_feat, _, _ = SmoothSpecialistModel._extract_base_and_scale(target_X)
        return self.specialist_model.predict_quantiles(X_feat, quantiles=sorted_q)


