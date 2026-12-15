"""Two-Stage Hurdle Demand Model for Lumpy and Intermittent Hospital Consumption.

Decouples the probability of demand occurrence P(d_t > 0) from conditional demand
magnitude E(d_t | d_t > 0) with exact closed-form quantile calculation.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.special import ndtri

from src.models.base import BaseDemandModel


def _extract_xy(args: tuple, kwargs: dict) -> Tuple[Any, Any]:
    """Extract (X, y) from flexible polymorphic fit arguments."""
    X = kwargs.get("X", None)
    y = kwargs.get("y", None)
    if X is not None and y is not None:
        return X, y
    if len(args) == 1:
        return None, args[0]
    if len(args) >= 2:
        return args[0], args[1]
    return X, y


class TwoStageHurdleModel(BaseDemandModel):
    """Two-Stage Hurdle Model for Lumpy and Intermittent hospital pharmaceuticals.

    Specialized for the Lumpy demand quadrant (ADI >= 1.32, CV² >= 0.49).

    Architecture:
    - Stage 1: Binary classifier estimating P(d_t > 0 | x_t) via LightGBM or Logistic Regression.
    - Stage 2: Regressor estimating E(d_t | d_t > 0, x_t) via XGBoost or LightGBM on positive subset.
    - Point Forecast: d_hat = max(0.0, p_hat * mu_hat).
    - Quantile Forecast: Exact closed-form quantile mapping based on Bernoulli-Continuous mixture.
    """

    def __init__(
        self,
        classifier_type: str = "lightgbm",
        regressor_type: str = "xgboost",
        conditional_dist: str = "normal",
        classifier_params: Optional[Dict[str, Any]] = None,
        regressor_params: Optional[Dict[str, Any]] = None,
        min_positive_samples: int = 4,
        random_state: int = 42,
        clip_non_negative: bool = True,
        quantiles: Tuple[float, ...] = (0.10, 0.50, 0.90),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.classifier_type = classifier_type.lower()
        self.regressor_type = regressor_type.lower()
        self.conditional_dist = conditional_dist.lower()
        self.classifier_params = classifier_params or {}
        self.regressor_params = regressor_params or {}
        self.min_positive_samples = min_positive_samples
        self.random_state = random_state
        self.clip_non_negative = clip_non_negative
        self.quantiles = tuple(sorted(quantiles))

        self.stage1_clf_: Optional[Any] = None
        self.stage2_reg_: Optional[Any] = None
        self.sigma_pos_: float = 0.0
        self.sigma_ln_: float = 0.0
        self.mean_pos_fallback_: float = 0.0
        self.feature_names_: Optional[List[str]] = None
        self.n_features_in_: int = 0

        self._is_constant_zero: bool = False
        self._is_always_positive: bool = False

    def _init_classifier(self) -> Any:
        """Instantiate Stage 1 occurrence classifier."""
        if self.classifier_type == "lightgbm":
            import lightgbm as lgb
            defaults = {
                "objective": "binary",
                "n_estimators": 50,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 3,
                "random_state": self.random_state,
                "verbose": -1,
                "n_jobs": -1,
            }
            defaults.update(self.classifier_params)
            return lgb.LGBMClassifier(**defaults)

        elif self.classifier_type == "xgboost":
            import xgboost as xgb
            defaults = {
                "objective": "binary:logistic",
                "n_estimators": 50,
                "learning_rate": 0.05,
                "max_depth": 3,
                "random_state": self.random_state,
                "verbosity": 0,
                "n_jobs": -1,
            }
            defaults.update(self.classifier_params)
            return xgb.XGBClassifier(**defaults)

        elif self.classifier_type == "logistic":
            from sklearn.linear_model import LogisticRegression
            defaults = {
                "random_state": self.random_state,
                "max_iter": 500,
                "solver": "lbfgs",
            }
            defaults.update(self.classifier_params)
            return LogisticRegression(**defaults)

        else:
            raise ValueError(f"Unsupported classifier_type: {self.classifier_type}")

    def _init_regressor(self) -> Any:
        """Instantiate Stage 2 conditional size regressor."""
        if self.regressor_type == "xgboost":
            import xgboost as xgb
            defaults = {
                "objective": "reg:pseudohubererror",
                "n_estimators": 50,
                "learning_rate": 0.05,
                "max_depth": 3,
                "subsample": 0.8,
                "random_state": self.random_state,
                "verbosity": 0,
                "n_jobs": -1,
            }
            defaults.update(self.regressor_params)
            return xgb.XGBRegressor(**defaults)

        elif self.regressor_type == "lightgbm":
            import lightgbm as lgb
            defaults = {
                "objective": "regression",
                "n_estimators": 50,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 2,
                "random_state": self.random_state,
                "verbose": -1,
                "n_jobs": -1,
            }
            defaults.update(self.regressor_params)
            return lgb.LGBMRegressor(**defaults)

        elif self.regressor_type == "ridge":
            from sklearn.linear_model import Ridge
            defaults = {"alpha": 1.0, "random_state": self.random_state}
            defaults.update(self.regressor_params)
            return Ridge(**defaults)

        else:
            raise ValueError(f"Unsupported regressor_type: {self.regressor_type}")

    def fit(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> TwoStageHurdleModel:
        """Fit Stage 1 occurrence classifier and Stage 2 conditional regressor.

        Accepts:
        - fit(X, y)
        - fit(X=X, y=y)
        """
        X_raw, y_raw = _extract_xy(args, kwargs)

        if isinstance(X_raw, pd.DataFrame):
            self.feature_names_ = list(X_raw.columns)

        X_arr = self._to_2d_float_array(X_raw)
        y_arr = self._to_1d_float_array(y_raw)

        n_samples, n_features = X_arr.shape
        self.n_features_in_ = n_features
        self._history_length = n_samples

        if n_samples == 0:
            raise ValueError("Cannot fit TwoStageHurdleModel with 0 samples.")

        pos_mask = y_arr > 0.0
        n_pos = int(np.sum(pos_mask))

        # Edge case 1: Series is completely zero
        if n_pos == 0:
            self._is_constant_zero = True
            self.is_fitted = True
            return self

        # Edge case 2: Series is always positive
        if n_pos == n_samples:
            self._is_always_positive = True

        # 1. Train Stage 1: Occurrence Classifier P(d_t > 0)
        y_binary = pos_mask.astype(np.int32)
        if not self._is_always_positive:
            self.stage1_clf_ = self._init_classifier()
            self.stage1_clf_.fit(X_arr, y_binary)

        # 2. Train Stage 2: Conditional Size Regressor on positive subset
        X_pos = X_arr[pos_mask]
        y_pos = y_arr[pos_mask]
        self.mean_pos_fallback_ = float(np.mean(y_pos))

        if n_pos >= self.min_positive_samples:
            self.stage2_reg_ = self._init_regressor()
            if self.conditional_dist == "lognormal":
                y_pos_target = np.log(np.maximum(1e-6, y_pos))
                self.stage2_reg_.fit(X_pos, y_pos_target)
                res = np.log(np.maximum(1e-6, y_pos)) - self.stage2_reg_.predict(X_pos)
                self.sigma_ln_ = float(np.std(res, ddof=1)) if len(y_pos) > 1 else 0.5
            else:
                self.stage2_reg_.fit(X_pos, y_pos)
                preds_pos = self.stage2_reg_.predict(X_pos)
                res = y_pos - preds_pos
                self.sigma_pos_ = (
                    float(np.std(res, ddof=1))
                    if len(y_pos) > 1
                    else float(np.std(y_pos, ddof=1) if len(y_pos) > 1 else 1.0)
                )
        else:
            self.stage2_reg_ = None
            self.sigma_pos_ = float(np.std(y_pos, ddof=1)) if len(y_pos) > 1 else 1.0
            self.sigma_ln_ = float(np.std(np.log(np.maximum(1e-6, y_pos)), ddof=1)) if len(y_pos) > 1 else 0.5

        self.is_fitted = True
        return self

    def _predict_stage1_proba(self, X_arr: np.ndarray) -> np.ndarray:
        """Compute estimated occurrence probability p_hat = P(d_t > 0 | x_t)."""
        if self._is_constant_zero:
            return np.zeros(len(X_arr), dtype=np.float64)
        if self._is_always_positive:
            return np.ones(len(X_arr), dtype=np.float64)
        if self.stage1_clf_ is None:
            return np.zeros(len(X_arr), dtype=np.float64)

        if hasattr(self.stage1_clf_, "predict_proba"):
            proba = self.stage1_clf_.predict_proba(X_arr)
            p_hat = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
        else:
            p_hat = self.stage1_clf_.predict(X_arr)

        return np.clip(p_hat, 0.0, 1.0).astype(np.float64)

    def _predict_stage2_mu(self, X_arr: np.ndarray) -> np.ndarray:
        """Compute conditional expected positive demand size mu_hat = E(d_t | d_t > 0, x_t)."""
        if self._is_constant_zero:
            return np.zeros(len(X_arr), dtype=np.float64)
        if self.stage2_reg_ is None:
            return np.full(len(X_arr), self.mean_pos_fallback_, dtype=np.float64)

        raw_preds = self.stage2_reg_.predict(X_arr)
        if self.conditional_dist == "lognormal":
            mu_hat = np.exp(raw_preds)
        else:
            mu_hat = np.maximum(0.0, raw_preds)
        return mu_hat.astype(np.float64)

    def predict(
        self,
        h_or_X: Union[int, np.ndarray, pd.DataFrame] = 1,
        X_future: Optional[Union[np.ndarray, pd.DataFrame]] = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Generate combined point forecasts: d_hat = p_hat * mu_hat >= 0.0."""
        self._check_is_fitted()
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return np.zeros(h, dtype=np.float64)

        if feat is None:
            raise ValueError("TwoStageHurdleModel requires feature matrix X for prediction.")

        p_hat = self._predict_stage1_proba(feat)
        mu_hat = self._predict_stage2_mu(feat)

        d_hat = p_hat * mu_hat
        if self.clip_non_negative:
            d_hat = np.maximum(0.0, d_hat)
        return d_hat.astype(np.float64)

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        """Compute closed-form quantiles across tau in (0, 1) based on Hurdle CDF.

        Exact Formula:
        If tau <= 1 - p_hat:
            q_tau = 0.0
        If tau > 1 - p_hat:
            tau* = (tau - (1 - p_hat)) / p_hat
            q_tau = max(0.0, mu_hat + sigma_pos * Phi^-1(tau*))
        """
        self._check_is_fitted()
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        h, feat = self._resolve_horizon_and_features(h_or_X, X_future)

        if self._is_constant_zero:
            return {tau: np.zeros(h, dtype=np.float64) for tau in sorted_q}

        if feat is None:
            raise ValueError("TwoStageHurdleModel requires feature matrix X for quantile prediction.")

        p_hat = self._predict_stage1_proba(feat)
        mu_hat = self._predict_stage2_mu(feat)

        raw_q_matrix = []
        for tau in sorted_q:
            q_tau = np.zeros(h, dtype=np.float64)
            exceeds_zero = tau > (1.0 - p_hat)

            if np.any(exceeds_zero):
                p_sub = p_hat[exceeds_zero]
                mu_sub = mu_hat[exceeds_zero]

                tau_star = (tau - (1.0 - p_sub)) / np.maximum(p_sub, 1e-9)
                tau_star = np.clip(tau_star, 1e-6, 1.0 - 1e-6)

                if self.conditional_dist == "lognormal":
                    mu_ln_sub = np.log(np.maximum(1e-6, mu_sub))
                    q_val = np.exp(mu_ln_sub + self.sigma_ln_ * ndtri(tau_star))
                else:
                    q_val = mu_sub + self.sigma_pos_ * ndtri(tau_star)

                if self.clip_non_negative:
                    q_val = np.maximum(0.0, q_val)

                q_tau[exceeds_zero] = q_val

            raw_q_matrix.append(q_tau)

        q_arr = np.column_stack(raw_q_matrix)
        q_arr = np.maximum.accumulate(q_arr, axis=1)
        if self.clip_non_negative:
            q_arr = np.maximum(0.0, q_arr)

        return {
            tau: q_arr[:, idx].astype(np.float64)
            for idx, tau in enumerate(sorted_q)
        }


class LumpySpecialistModel(BaseDemandModel):
    """Specialized Lumpy demand quadrant model (Eqs. 19-22).

    Combines a dedicated TwoStageHurdleModel fitted on Lumpy references (with scale-regularized
    conditional size capping on low-volume high-cost drugs) and the global TwoStageHurdleModel
    (which captures high-volume positive magnitude excursions without pseudo-Huber Hessian truncation).
    """

    def __init__(
        self,
        specialist_model: Optional[TwoStageHurdleModel] = None,
        global_model: Optional[TwoStageHurdleModel] = None,
        tau: float = 50.0,
        random_state: int = 42,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.specialist_model = specialist_model or TwoStageHurdleModel(
            classifier_type="lightgbm",
            regressor_type="xgboost",
            random_state=random_state,
        )
        self.global_model = global_model
        self.tau = tau
        self.is_fitted = False

    def fit(self, *args: Any, **kwargs: Any) -> LumpySpecialistModel:
        from src.models.boosting import SmoothSpecialistModel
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
        from src.models.boosting import SmoothSpecialistModel
        target_X = X_future if X_future is not None else h_or_X
        X_feat, base26, _ = SmoothSpecialistModel._extract_base_and_scale(target_X)
        base12 = (
            target_X["rolling_mean_12"].to_numpy(dtype=np.float64)
            if isinstance(target_X, pd.DataFrame) and "rolling_mean_12" in target_X.columns
            else base26
        )
        p_spec = np.maximum(0.0, self.specialist_model.predict(X_feat))
        p_low = np.minimum(p_spec, 1.05 * np.maximum(0.0, base26))
        if self.global_model is not None:
            p_glob = np.maximum(0.0, self.global_model.predict(X_feat))
            w = np.clip(np.maximum(0.0, base12) / self.tau, 0.0, 1.0)
            return np.maximum(0.0, w * p_glob + (1.0 - w) * p_low)
        return p_low

    def predict_quantiles(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Dict[float, np.ndarray]:
        from src.models.boosting import SmoothSpecialistModel
        sorted_q, h_or_X, X_future = self._parse_quantile_args(*args, **kwargs)
        target_X = X_future if X_future is not None else h_or_X
        X_feat, _, _ = SmoothSpecialistModel._extract_base_and_scale(target_X)
        return self.specialist_model.predict_quantiles(X_feat, quantiles=sorted_q)

