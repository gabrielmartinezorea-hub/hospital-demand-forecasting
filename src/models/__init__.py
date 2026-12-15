"""Demand Forecasting Suite for Hospital Pharmacy Logistics (Article 1).

Exposes core predictive models, evaluation metrics, and causal feature engineering
pipeline across Syntetos-Boylan consumption quadrants with strict anti-data leakage.
Lazy loading via PEP 562 is used to avoid unnecessary imports and ensure robust execution.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    # Base Model
    "BaseDemandModel": "src.models.base",
    # Baseline Models
    "ERPBaselineSMA": "src.models.baseline",
    "ZeroDemandModel": "src.models.baseline",
    # Boosting & Prophet Models
    "LightGBMDemandModel": "src.models.boosting",
    "ProphetDemandModel": "src.models.boosting",
    "RollingXGBoostModel": "src.models.boosting",
    # Features Pipeline
    "CANONICAL_START_DATE": "src.models.features",
    "EXPECTED_GRID_ROWS": "src.models.features",
    "MAX_TRAIN_CUTOFF": "src.models.features",
    "TOTAL_CATALOG_ITEMS": "src.models.features",
    "TOTAL_TRAIN_WEEKS": "src.models.features",
    "add_autoregressive_lags": "src.models.features",
    "add_calendar_features": "src.models.features",
    "add_rolling_statistics": "src.models.features",
    "build_weekly_demand_grid": "src.models.features",
    "build_weekly_features": "src.models.features",
    "filter_trainable_features": "src.models.features",
    "generate_calendar_features": "src.models.features",
    "generate_lag_features": "src.models.features",
    "generate_rolling_features": "src.models.features",
    "merge_static_attributes": "src.models.features",
    # Hurdle Model
    "TwoStageHurdleModel": "src.models.hurdle",
    # Intermittent Models
    "CrostonModel": "src.models.intermittent",
    "SBAModel": "src.models.intermittent",
    "TSBModel": "src.models.intermittent",
    "croston_forecast_batch": "src.models.intermittent",
    "sba_forecast_batch": "src.models.intermittent",
    "tsb_forecast_batch": "src.models.intermittent",
    # Metrics
    "calculate_mae": "src.models.metrics",
    "calculate_pinball_loss": "src.models.metrics",
    "calculate_rmse": "src.models.metrics",
    "calculate_wape": "src.models.metrics",
    "evaluate_all_metrics": "src.models.metrics",
    "evaluate_forecast": "src.models.metrics",
    # Evaluation 2025 Pipeline (Milestone 2.2)
    "build_test_evaluation_grid": "src.models.evaluation",
    "compute_benchmark_metrics": "src.models.evaluation",
    "generate_all_quantiles": "src.models.evaluation",
    "generate_rolling_test_predictions": "src.models.evaluation",
    "load_pretrained_models": "src.models.evaluation",
    # Sensitivity & Clustering (Milestone 2.2)
    "RobustKMeans": "src.models.sensitivity",
    "classify_quadrants_custom": "src.models.sensitivity",
    "run_syntetos_boylan_sensitivity_sweep": "src.models.sensitivity",
    "run_unsupervised_clustering_benchmark": "src.models.sensitivity",
    # Statistical Tests (Milestone 2.2)
    "diebold_mariano_test": "src.models.statistical_tests",
    "run_statistical_significance_suite": "src.models.statistical_tests",
    "wilcoxon_signed_rank_test": "src.models.statistical_tests",
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(__all__)
