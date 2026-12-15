"""Out-of-Time Test Evaluation Pipeline (2025) for Hospital Pharmacy Demand Forecasting.

Implements the rolling one-step-ahead forecasting engine across all 4,115 active
pharmaceutical references for the 52 contiguous 7-day blocks of 2025 with strict anti-data leakage,
evaluating the Specialized Suite against Hospital ERP baselines (SMA 4, 8, 12, 26)
and global benchmarks.

Part of Milestone 2.2 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import json
import logging
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import polars as pl

from src.models.features import (
    CANONICAL_START_DATE,
    FEATURE_COLUMNS,
    add_autoregressive_lags,
    add_calendar_features,
    add_rolling_statistics,
    compute_semana_idx,
    merge_static_attributes,
)
from src.models.intermittent import croston_forecast_batch, tsb_forecast_batch
from src.models.metrics import (
    calculate_mae,
    calculate_pinball_loss,
    calculate_rmse,
    calculate_wape,
    evaluate_all_metrics,
)

logger = logging.getLogger("evaluation_2025")

# Canonical temporal boundaries for 2025 Out-of-Time Test
TEST_START_DATE: date = date(2025, 1, 1)
TEST_END_DATE: date = date(2025, 12, 31)
TOTAL_CATALOG_ITEMS: int = 4115
TRAIN_WEEKS: int = 157  # weeks 0..156 (2022-01-01 to 2024-12-31)
TEST_WEEKS: int = 52    # weeks 157..208 (2025-01-01 to 2025-12-31)
TOTAL_TEST_WEEKS: int = 52
TOTAL_WEEKS: int = 209  # 157 + 52
TEST_START_WEEK_IDX: int = 157
TEST_END_WEEK_IDX: int = 208
EXPECTED_TEST_ROWS: int = TOTAL_CATALOG_ITEMS * TEST_WEEKS  # 213,980


def _normalize_polars(
    data: Union[str, Path, pl.DataFrame, pd.DataFrame, None],
    default_path: str,
) -> pl.DataFrame:
    """Load or coerce input data into a Polars DataFrame."""
    if data is None:
        p = Path(default_path)
        if not p.exists():
            raise FileNotFoundError(f"Required data file not found at default location: {p}")
        return pl.read_parquet(p)
    if isinstance(data, (str, Path)):
        p = Path(data)
        if not p.exists():
            raise FileNotFoundError(f"Provided path does not exist: {p}")
        if p.suffix == ".parquet":
            return pl.read_parquet(p)
        return pl.read_csv(p)
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, pd.DataFrame):
        return pl.from_pandas(data)
    raise TypeError(f"Unsupported data type for tabular ingestion: {type(data).__name__}")


def build_test_evaluation_grid(
    transacciones: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    catalogo: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    start_date: Union[str, date] = "2022-01-01",
    end_date: Union[str, date] = "2025-12-31",
    return_full_grid: bool = False,
) -> Union[pl.DataFrame, Tuple[pl.DataFrame, pl.DataFrame]]:
    """Construct the continuous weekly demand feature grid for the 2025 out-of-time test set.

    Builds the 209-week Cartesian grid (weeks 0..156 train, weeks 157..208 test 2025)
    across all 4,115 catalog references, computes causal autoregressive lags and
    rolling statistics, calendar and harmonic encodings, and filters strictly to the
    2025 test horizon (213,980 rows) with guaranteed zero null values.

    Args:
        transacciones: Transactions Parquet path or DataFrame.
        catalogo: Segmented catalog Parquet path or DataFrame.
        start_date: Inclusive start date (default '2022-01-01').
        end_date: Inclusive test end date (default '2025-12-31').
        return_full_grid: If True, returns tuple (test_slice, full_grid).

    Returns:
        pl.DataFrame of test slice (213,980 rows) or tuple of (test_slice, full_grid).
    """
    start_dt = date.fromisoformat(str(start_date)) if isinstance(start_date, str) else start_date
    end_dt = date.fromisoformat(str(end_date)) if isinstance(end_date, str) else end_date

    # Enforce strict boundary: cannot exceed 2025-12-31 (prevent 2026 data leakage)
    assert end_dt <= TEST_END_DATE, (
        f"Temporal leakage violation: end_date ({end_dt}) exceeds test boundary ({TEST_END_DATE})"
    )

    # 1. Load catalog to obtain reference universe
    df_cat = _normalize_polars(catalogo, "data/processed/catalogo_segmentado.parquet")
    art_col = "articulo_raw" if "articulo_raw" in df_cat.columns else "articulo"
    articles = df_cat.select(pl.col(art_col).alias("articulo")).unique().sort("articulo")

    assert articles.height == TOTAL_CATALOG_ITEMS, (
        f"Expected {TOTAL_CATALOG_ITEMS} references, got {articles.height}"
    )

    # 2. Continuous 7-day weekly indices from 2022-01-01 to 2025-12-31
    total_days = (end_dt - start_dt).days + 1
    total_weeks = (total_days + 6) // 7
    assert total_weeks == TOTAL_WEEKS, (
        f"Expected {TOTAL_WEEKS} total weeks (157 train + 52 test), got {total_weeks}"
    )

    weeks = pl.DataFrame({
        "semana_idx": pl.int_range(0, total_weeks, eager=True).cast(pl.Int64)
    })

    # 3. Read and filter transactions strictly for healthcare output
    df_tx = _normalize_polars(transacciones, "data/processed/transacciones_normalizadas.parquet")
    filtered_tx = df_tx.filter(
        (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
        & (pl.col("fecha") >= start_dt)
        & (pl.col("fecha") <= end_dt)
    )

    if filtered_tx.height > 0:
        max_tx_date = filtered_tx["fecha"].max()
        assert max_tx_date <= TEST_END_DATE, (
            f"Anti-leakage violation: transaction date ({max_tx_date}) exceeds test cutoff ({TEST_END_DATE})"
        )

    # 4. Weekly aggregation of absolute demand per article
    tx_art_col = "articulo_raw" if "articulo_raw" in filtered_tx.columns else "articulo"
    tx_weekly = (
        filtered_tx.with_columns(
            compute_semana_idx(pl.col("fecha"), start_dt).alias("semana_idx"),
            pl.col("cantidad_principal").abs().cast(pl.Float64).alias("demanda_semanal"),
        )
        .group_by([pl.col(tx_art_col).alias("articulo"), "semana_idx"])
        .agg(pl.col("demanda_semanal").sum().alias("demanda"))
    )

    # 5. Full Cartesian grid: 4,115 articles x 209 weeks = 860,035 rows
    cartesian_grid = articles.join(weeks, how="cross")
    assert cartesian_grid.height == TOTAL_CATALOG_ITEMS * TOTAL_WEEKS, (
        f"Expected {TOTAL_CATALOG_ITEMS * TOTAL_WEEKS} grid rows, got {cartesian_grid.height}"
    )

    # 6. Join demand and build causal features
    demand_grid = (
        cartesian_grid.join(tx_weekly, on=["articulo", "semana_idx"], how="left")
        .with_columns([
            pl.col("demanda").fill_null(0.0).cast(pl.Float64),
            pl.when(pl.col("semana_idx") < 157)
            .then(pl.lit(start_dt) + pl.duration(days=pl.col("semana_idx") * 7))
            .otherwise(pl.lit(TEST_START_DATE) + pl.duration(days=(pl.col("semana_idx") - 157) * 7))
            .alias("fecha_semana"),
        ])
        .sort(["articulo", "semana_idx"])
    )

    # Apply causal feature engineering
    grid_with_lags = add_autoregressive_lags(demand_grid, max_lag=12)
    grid_with_rolling = add_rolling_statistics(grid_with_lags, windows=(4, 8, 12, 26))
    grid_with_cal = add_calendar_features(grid_with_rolling)
    grid_enriched = merge_static_attributes(grid_with_cal, catalogo)

    # 7. Extract test slice: semana_idx in [157..208] (weeks of 2025)
    test_slice = grid_enriched.filter(
        (pl.col("semana_idx") >= TEST_START_WEEK_IDX)
        & (pl.col("semana_idx") <= TEST_END_WEEK_IDX)
    ).sort(["semana_idx", "articulo"])

    assert test_slice.height == EXPECTED_TEST_ROWS, (
        f"Test slice row count mismatch: expected {EXPECTED_TEST_ROWS}, got {test_slice.height}"
    )

    # Verify zero null values in all 32 feature columns + rolling 26 baseline columns
    for col in FEATURE_COLUMNS:
        null_cnt = test_slice[col].null_count()
        assert null_cnt == 0, f"Anti-leakage / feature defect: column '{col}' has {null_cnt} nulls in test 2025"
    assert test_slice["rolling_mean_26"].null_count() == 0, "Null values detected in rolling_mean_26"
    assert test_slice["rolling_std_26"].null_count() == 0, "Null values detected in rolling_std_26"

    logger.info(
        f"[OK] Test evaluation grid constructed successfully: {test_slice.height:,} rows "
        f"across {TOTAL_CATALOG_ITEMS:,} articles and {TEST_WEEKS} weeks of 2025."
    )
    if return_full_grid:
        return test_slice, grid_enriched
    return test_slice


def load_pretrained_models(models_dir: Union[str, Path] = "outputs/models") -> Dict[str, Any]:
    """Load pre-trained model artifacts serialized during training (2022-2024).

    Args:
        models_dir: Directory containing trained model joblib files.

    Returns:
        Dictionary containing loaded model instances and metadata.
    """
    m_path = Path(models_dir)
    lgb_file = m_path / "lightgbm_final.joblib"
    xgb_file = m_path / "xgboost_final.joblib"
    hurdle_file = m_path / "hurdle_final.joblib"
    interm_file = m_path / "intermittent_params.joblib"
    manifest_file = m_path / "specialized_suite_manifest.json"

    for f in (lgb_file, xgb_file, hurdle_file, interm_file):
        if not f.exists():
            raise FileNotFoundError(f"Model artifact not found: {f}")

    models = {
        "lightgbm": joblib.load(lgb_file),
        "lightgbm_global": joblib.load(lgb_file),
        "xgboost": joblib.load(xgb_file),
        "hurdle": joblib.load(hurdle_file),
        "intermittent_params": joblib.load(interm_file),
    }

    # Load quadrant specialists if serialized
    lgb_smooth_file = m_path / "lightgbm_smooth.joblib"
    if lgb_smooth_file.exists():
        models["lightgbm_smooth"] = joblib.load(lgb_smooth_file)

    xgb_erratic_file = m_path / "xgboost_erratic.joblib"
    if xgb_erratic_file.exists():
        models["xgboost_erratic"] = joblib.load(xgb_erratic_file)

    hurdle_lumpy_file = m_path / "hurdle_lumpy.joblib"
    if hurdle_lumpy_file.exists():
        models["hurdle_lumpy"] = joblib.load(hurdle_lumpy_file)

    if manifest_file.exists():
        with open(manifest_file, "r", encoding="utf-8") as fp:
            models["manifest"] = json.load(fp)

    return models


def generate_rolling_test_predictions(
    test_df: pl.DataFrame,
    models: Dict[str, Any],
    full_grid_df: Optional[pl.DataFrame] = None,
) -> Dict[str, np.ndarray]:
    """Execute rolling one-step-ahead forecasts across all 52 weeks of 2025.

    Computes non-negative point predictions for:
    1. 'Suite_Especializada': Adaptive routing by Syntetos-Boylan quadrant.
    2. 'ERP_Baseline_SMA4': Simple moving average over past 4 weeks.
    3. 'ERP_Baseline_SMA8': Simple moving average over past 8 weeks.
    4. 'ERP_Baseline_SMA12': Simple moving average over past 12 weeks.
    5. 'LightGBM_Global': Global LightGBM across all references.
    6. 'Croston_Global': Global Croston across all references.
    7. 'Rolling_XGBoost': Gradient boosting with rolling features (Erratic specialist).
    8. 'TSB': Teunter-Syntetos-Babai method (Intermittent specialist).
    9. 'TwoStage_Hurdle': Two-stage Hurdle classifier + regressor (Lumpy specialist).

    Args:
        test_df: Test slice DataFrame (213,980 rows, sorted by ['semana_idx', 'articulo']).
        models: Dictionary of loaded model instances.
        full_grid_df: Optional full 209-week Cartesian grid for historical series extraction.

    Returns:
        Dictionary mapping model names to 1D float64 numpy arrays of length 213,980.
    """
    n_rows = test_df.height
    assert n_rows == EXPECTED_TEST_ROWS, f"Expected {EXPECTED_TEST_ROWS} test rows, got {n_rows}"

    X_test_pandas = test_df.select(FEATURE_COLUMNS).to_pandas()
    X_test_spec = test_df.select(FEATURE_COLUMNS + ["rolling_mean_26"]).to_pandas()
    quadrants = test_df["cuadrante_demanda"].to_numpy()

    # 1. Individual model point forecasts on test features (specialists and global benchmarks)
    lgb_global_model = models.get("lightgbm_global", models["lightgbm"])
    lgb_smooth_model = models.get("lightgbm_smooth", models["lightgbm"])
    xgb_model = models.get("xgboost_final", models["xgboost"])
    xgb_erratic_model = models.get("xgboost_erratic", models["xgboost"])
    hurdle_model = models.get("hurdle_final", models["hurdle"])
    hurdle_lumpy_model = models.get("hurdle_lumpy", models["hurdle"])

    preds_lgb = np.maximum(0.0, lgb_global_model.predict(X_test_pandas))
    preds_lgb_smooth = np.maximum(0.0, lgb_smooth_model.predict(X_test_spec))
    preds_xgb = np.maximum(0.0, xgb_model.predict(X_test_pandas))
    preds_xgb_erratic = np.maximum(0.0, xgb_erratic_model.predict(X_test_spec))
    preds_hurdle = np.maximum(0.0, hurdle_model.predict(X_test_pandas))
    preds_hurdle_lumpy = np.maximum(0.0, hurdle_lumpy_model.predict(X_test_spec))

    # 2. ERP Baselines directly extracted from causal rolling means
    preds_sma4 = np.maximum(0.0, test_df["rolling_mean_4"].to_numpy().astype(np.float64))
    preds_sma8 = np.maximum(0.0, test_df["rolling_mean_8"].to_numpy().astype(np.float64))
    preds_sma12 = np.maximum(0.0, test_df["rolling_mean_12"].to_numpy().astype(np.float64))
    preds_sma26 = np.maximum(0.0, test_df["rolling_mean_26"].to_numpy().astype(np.float64))

    # 3. Intermittent batch models (TSB and Croston)
    # Build complete demand matrix of shape (4,115, 209) to run rolling weekly batch updates
    if full_grid_df is not None:
        piv = full_grid_df.pivot(values="demanda", index="articulo", on="semana_idx").sort("articulo")
        col_order = [str(c) for c in range(TOTAL_WEEKS)]
        demand_matrix = piv.select(col_order).to_numpy()
    else:
        # Construct demand matrix directly from normalized transactions
        df_cat = _normalize_polars(None, "data/processed/catalogo_segmentado.parquet")
        art_col = "articulo_raw" if "articulo_raw" in df_cat.columns else "articulo"
        articles = df_cat.select(pl.col(art_col).alias("articulo")).unique().sort("articulo")

        start_dt = CANONICAL_START_DATE
        end_dt = TEST_END_DATE
        weeks = pl.DataFrame({"semana_idx": pl.int_range(0, TOTAL_WEEKS, eager=True).cast(pl.Int64)})
        grid = articles.join(weeks, how="cross")

        df_tx = _normalize_polars(None, "data/processed/transacciones_normalizadas.parquet")
        tx_weekly = (
            df_tx.filter(
                (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
                & (pl.col("fecha") >= start_dt)
                & (pl.col("fecha") <= end_dt)
            )
            .with_columns(
                compute_semana_idx(pl.col("fecha"), start_dt).alias("semana_idx"),
                pl.col("cantidad_principal").abs().cast(pl.Float64).alias("demanda"),
            )
            .group_by([pl.col(art_col).alias("articulo"), "semana_idx"])
            .agg(pl.col("demanda").sum())
        )
        full_d = grid.join(tx_weekly, on=["articulo", "semana_idx"], how="left").with_columns(
            pl.col("demanda").fill_null(0.0)
        )
        piv = full_d.pivot(values="demanda", index="articulo", on="semana_idx").sort("articulo")
        col_order = [str(c) for c in range(TOTAL_WEEKS)]
        demand_matrix = piv.select(col_order).to_numpy()

    # Compute weekly rolling TSB and Croston forecasts
    # For each test week t in [157..208], demand up to t-1 is Y[:, :t]
    tsb_test_matrix = np.zeros((TOTAL_CATALOG_ITEMS, TEST_WEEKS), dtype=np.float64)
    croston_test_matrix = np.zeros((TOTAL_CATALOG_ITEMS, TEST_WEEKS), dtype=np.float64)

    interm_params = models.get("intermittent_params", {})
    alpha_tsb = float(interm_params.get("tsb_alpha", interm_params.get("alpha", 0.10)))
    beta_tsb = float(interm_params.get("tsb_beta", interm_params.get("beta", 0.25)))
    tsb_window = int(interm_params.get("tsb_window", 26))
    alpha_croston = float(interm_params.get("alpha", 0.05))

    for w_idx, t in enumerate(range(TEST_START_WEEK_IDX, TEST_END_WEEK_IDX + 1)):
        start_w = max(0, t - tsb_window)
        tsb_w = tsb_forecast_batch(demand_matrix[:, start_w:t], alpha=alpha_tsb, beta=beta_tsb, h=1).flatten()
        croston_w = croston_forecast_batch(demand_matrix[:, :t], alpha=alpha_croston, h=1).flatten()
        tsb_test_matrix[:, w_idx] = tsb_w
        croston_test_matrix[:, w_idx] = croston_w

    # Flatten TSB and Croston to match test_df order (sorted by ['semana_idx', 'articulo'])
    # In test_df, each week t contains all 4,115 articles sorted alphabetically
    preds_tsb = np.zeros(n_rows, dtype=np.float64)
    preds_croston = np.zeros(n_rows, dtype=np.float64)

    for w_idx in range(TEST_WEEKS):
        start_r = w_idx * TOTAL_CATALOG_ITEMS
        end_r = (w_idx + 1) * TOTAL_CATALOG_ITEMS
        preds_tsb[start_r:end_r] = tsb_test_matrix[:, w_idx]
        preds_croston[start_r:end_r] = croston_test_matrix[:, w_idx]

    # 4. Specialized Suite: Adaptive routing by Syntetos-Boylan quadrant
    preds_suite = np.zeros(n_rows, dtype=np.float64)
    smooth_mask = quadrants == "Smooth"
    erratic_mask = quadrants == "Erratic"
    interm_mask = quadrants == "Intermittent"
    lumpy_mask = quadrants == "Lumpy"
    zero_mask = quadrants == "Zero_Demand"

    preds_suite[smooth_mask] = preds_lgb_smooth[smooth_mask]
    preds_suite[erratic_mask] = preds_xgb_erratic[erratic_mask]
    preds_suite[interm_mask] = preds_tsb[interm_mask]
    preds_suite[lumpy_mask] = preds_hurdle_lumpy[lumpy_mask]

    # For Zero_Demand references: causal adaptive transition rule (F07)
    # Start at 0.0, transition to intermittent estimation upon first positive consumption in week tau < t
    for w_idx, t in enumerate(range(TEST_START_WEEK_IDX, TEST_END_WEEK_IDX + 1)):
        start_r = w_idx * TOTAL_CATALOG_ITEMS
        end_r = (w_idx + 1) * TOTAL_CATALOG_ITEMS
        past_demand = demand_matrix[:, :t].sum(axis=1)
        active_items = (past_demand > 0)

        week_zero_mask = (quadrants[start_r:end_r] == "Zero_Demand")
        reactivated = week_zero_mask & active_items
        dormant = week_zero_mask & (~active_items)

        w_suite = preds_suite[start_r:end_r]
        w_suite[dormant] = 0.0
        w_suite[reactivated] = tsb_test_matrix[reactivated, w_idx]
        preds_suite[start_r:end_r] = w_suite

    # 5. Global Benchmarks
    # Global LightGBM: LightGBM for active items, 0 for zero demand
    preds_lgb_global = preds_lgb.copy()
    preds_lgb_global[zero_mask] = 0.0

    preds_croston_global = preds_croston.copy()

    # Guarantee strict non-negativity and clean numerical properties
    predictions = {
        "Suite_Especializada": np.maximum(0.0, preds_suite),
        "ERP_Baseline_SMA4": np.maximum(0.0, preds_sma4),
        "ERP_Baseline_SMA8": np.maximum(0.0, preds_sma8),
        "ERP_Baseline_SMA12": np.maximum(0.0, preds_sma12),
        "ERP_Baseline_SMA26": np.maximum(0.0, preds_sma26),
        "LightGBM_Global": np.maximum(0.0, preds_lgb_global),
        "LightGBM_Smooth": np.maximum(0.0, preds_lgb_smooth),
        "Croston_Global": np.maximum(0.0, preds_croston_global),
        "Rolling_XGBoost": np.maximum(0.0, preds_xgb_erratic),
        "TSB": np.maximum(0.0, preds_tsb),
        "TwoStage_Hurdle": np.maximum(0.0, preds_hurdle_lumpy),
    }

    # Verify no NaNs or Infs
    for m_name, arr in predictions.items():
        assert not np.isnan(arr).any(), f"NaN detected in predictions of {m_name}"
        assert not np.isinf(arr).any(), f"Inf detected in predictions of {m_name}"
        assert (arr >= 0.0).all(), f"Negative predictions detected in {m_name}"

    logger.info(f"[OK] Inferred rolling predictions generated for all {len(predictions)} candidate models.")
    return predictions


def generate_quantiles_suite(
    test_df: pl.DataFrame,
    models: Dict[str, Any],
    point_preds_suite: np.ndarray,
    quantiles: Sequence[float] = (0.10, 0.50, 0.90),
) -> Dict[float, np.ndarray]:
    """Generate non-negative monotonic predictive quantiles for the Specialized Suite.

    Args:
        test_df: Test slice DataFrame.
        models: Loaded models dictionary.
        point_preds_suite: Precomputed point predictions for Specialized Suite.
        quantiles: Tuple of target quantiles (default 0.10, 0.50, 0.90).

    Returns:
        Dictionary mapping quantile float to 1D float64 numpy array of length 213,980.
    """
    n_rows = test_df.height
    X_test_spec = test_df.select(FEATURE_COLUMNS + ["rolling_mean_26"]).to_pandas()
    quadrants = test_df["cuadrante_demanda"].to_numpy()

    # Load estimators (specialists or fallbacks)
    lgb_model = models.get("lightgbm_smooth", models["lightgbm"])
    xgb_model = models.get("xgboost_erratic", models["xgboost"])
    hurdle_model = models.get("hurdle_lumpy", models["hurdle"])

    # Compute quantile predictions per specialized model
    q_lgb = lgb_model.predict_quantiles(X_test_spec, quantiles=quantiles)
    q_xgb = xgb_model.predict_quantiles(X_test_spec, quantiles=quantiles)
    q_hurdle = hurdle_model.predict_quantiles(X_test_spec, quantiles=quantiles)

    # For intermittent and zero items:
    rolling_std = test_df["rolling_std_4"].to_numpy().astype(np.float64)

    results: Dict[float, np.ndarray] = {}
    for q in quantiles:
        q_arr = np.zeros(n_rows, dtype=np.float64)

        # Smooth
        smooth_mask = quadrants == "Smooth"
        q_arr[smooth_mask] = q_lgb[q][smooth_mask]

        # Erratic
        erratic_mask = quadrants == "Erratic"
        q_arr[erratic_mask] = q_xgb[q][erratic_mask]

        # Lumpy
        lumpy_mask = quadrants == "Lumpy"
        q_arr[lumpy_mask] = q_hurdle[q][lumpy_mask]

        # Intermittent: Gaussian proxy around point forecast
        interm_mask = quadrants == "Intermittent"
        if q == 0.50:
            q_arr[interm_mask] = point_preds_suite[interm_mask]
        elif q == 0.10:
            q_arr[interm_mask] = np.maximum(0.0, point_preds_suite[interm_mask] - 1.2816 * rolling_std[interm_mask])
        elif q == 0.90:
            q_arr[interm_mask] = point_preds_suite[interm_mask] + 1.2816 * rolling_std[interm_mask]

        # Zero_Demand: 0.0 for dormant, Gaussian proxy for reactivated
        reactivated_zero = (quadrants == "Zero_Demand") & (point_preds_suite > 0)
        dormant_zero = (quadrants == "Zero_Demand") & (point_preds_suite == 0)
        q_arr[dormant_zero] = 0.0
        if q == 0.50:
            q_arr[reactivated_zero] = point_preds_suite[reactivated_zero]
        elif q == 0.10:
            q_arr[reactivated_zero] = np.maximum(0.0, point_preds_suite[reactivated_zero] - 1.2816 * rolling_std[reactivated_zero])
        elif q == 0.90:
            q_arr[reactivated_zero] = point_preds_suite[reactivated_zero] + 1.2816 * rolling_std[reactivated_zero]

        results[q] = np.maximum(0.0, q_arr)

    # Ensure quantile monotonicity: q_0.10 <= q_0.50 <= q_0.90
    results[0.50] = np.maximum(results[0.10], results[0.50])
    results[0.90] = np.maximum(results[0.50], results[0.90])

    return results


def generate_all_quantiles(
    test_df: pl.DataFrame,
    models: Dict[str, Any],
    predictions: Dict[str, np.ndarray],
    quantiles: Sequence[float] = (0.10, 0.50, 0.90),
) -> Dict[str, Dict[float, np.ndarray]]:
    """Generate non-negative monotonic predictive quantiles across models.

    Args:
        test_df: Test slice DataFrame.
        models: Loaded models dictionary.
        predictions: Precomputed point predictions.
        quantiles: Target quantiles (default 0.10, 0.50, 0.90).

    Returns:
        Dictionary mapping model names to dictionaries of {tau: 1D array}.
    """
    all_q: Dict[str, Dict[float, np.ndarray]] = {}

    # 1. Specialized Suite quantiles
    all_q["Suite_Especializada"] = generate_quantiles_suite(
        test_df, models, predictions["Suite_Especializada"], quantiles=quantiles
    )

    # 2. ERP Baseline SMA4 quantiles (Gaussian approximation with rolling std)
    std4 = test_df["rolling_std_4"].to_numpy().astype(np.float64)
    p4 = predictions["ERP_Baseline_SMA4"]
    all_q["ERP_Baseline_SMA4"] = {
        0.10: np.maximum(0.0, p4 - 1.2816 * std4),
        0.50: p4,
        0.90: np.maximum(p4, p4 + 1.2816 * std4),
    }

    # 3. ERP Baseline SMA8 quantiles
    std8 = test_df["rolling_std_8"].to_numpy().astype(np.float64)
    p8 = predictions["ERP_Baseline_SMA8"]
    all_q["ERP_Baseline_SMA8"] = {
        0.10: np.maximum(0.0, p8 - 1.2816 * std8),
        0.50: p8,
        0.90: np.maximum(p8, p8 + 1.2816 * std8),
    }

    # 4. ERP Baseline SMA12 quantiles
    std12 = test_df["rolling_std_12"].to_numpy().astype(np.float64)
    p12 = predictions["ERP_Baseline_SMA12"]
    all_q["ERP_Baseline_SMA12"] = {
        0.10: np.maximum(0.0, p12 - 1.2816 * std12),
        0.50: p12,
        0.90: np.maximum(p12, p12 + 1.2816 * std12),
    }

    # 5. ERP Baseline SMA26 quantiles
    std26 = test_df["rolling_std_26"].to_numpy().astype(np.float64)
    p26 = predictions["ERP_Baseline_SMA26"]
    all_q["ERP_Baseline_SMA26"] = {
        0.10: np.maximum(0.0, p26 - 1.2816 * std26),
        0.50: p26,
        0.90: np.maximum(p26, p26 + 1.2816 * std26),
    }

    # 6. LightGBM Global quantiles
    X_test_pandas = test_df.select(FEATURE_COLUMNS).to_pandas()
    lgb_q = models["lightgbm"].predict_quantiles(X_test_pandas, quantiles=quantiles)
    zero_mask = test_df["cuadrante_demanda"].to_numpy() == "Zero_Demand"
    q_lgb_global: Dict[float, np.ndarray] = {}
    for q in quantiles:
        arr = lgb_q[q].copy()
        arr[zero_mask] = 0.0
        q_lgb_global[q] = np.maximum(0.0, arr)
    q_lgb_global[0.50] = np.maximum(q_lgb_global[0.10], q_lgb_global[0.50])
    q_lgb_global[0.90] = np.maximum(q_lgb_global[0.50], q_lgb_global[0.90])
    all_q["LightGBM_Global"] = q_lgb_global

    # 7. Croston Global quantiles (Gaussian approximation with std4)
    p_crost = predictions["Croston_Global"]
    all_q["Croston_Global"] = {
        0.10: np.maximum(0.0, p_crost - 1.2816 * std4),
        0.50: p_crost,
        0.90: np.maximum(p_crost, p_crost + 1.2816 * std4),
    }

    return all_q


PRIMARY_BENCHMARK_MODELS: List[str] = [
    "Suite_Especializada",
    "ERP_Baseline_SMA4",
    "ERP_Baseline_SMA8",
    "ERP_Baseline_SMA12",
    "ERP_Baseline_SMA26",
    "LightGBM_Global",
    "Croston_Global",
]


def compute_benchmark_metrics(
    test_df: pl.DataFrame,
    predictions: Dict[str, np.ndarray],
    quantiles_dict: Optional[Dict[str, Dict[float, np.ndarray]]] = None,
    candidate_models: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute global and stratified evaluation metrics across all candidate models.

    Args:
        test_df: Test slice DataFrame containing 'demanda' and stratifications.
        predictions: Dictionary mapping model names to predicted 1D arrays.
        quantiles_dict: Optional dictionary mapping model name to quantile arrays.
        candidate_models: Optional list of candidate models to evaluate. Defaults to
            PRIMARY_BENCHMARK_MODELS (the 7 official benchmark models).

    Returns:
        Tuple of (global_metrics_df, stratified_metrics_df).
    """
    y_true = test_df["demanda"].to_numpy().astype(np.float64)

    if candidate_models is None:
        selected_models = [m for m in PRIMARY_BENCHMARK_MODELS if m in predictions]
        if not selected_models:
            selected_models = list(predictions.keys())
    else:
        selected_models = [m for m in candidate_models if m in predictions]

    # 1. Global Benchmark Table
    global_rows = []
    for m_name in selected_models:
        y_pred = predictions[m_name]
        row: Dict[str, Any] = {"modelo": m_name}
        row["wape"] = calculate_wape(y_true, y_pred)
        row["mae"] = calculate_mae(y_true, y_pred)
        row["rmse"] = calculate_rmse(y_true, y_pred)

        m_q = quantiles_dict.get(m_name) if quantiles_dict else None
        if m_q is not None:
            row["pinball_0.1"] = calculate_pinball_loss(y_true, m_q[0.10], tau=0.10)
            row["pinball_0.5"] = calculate_pinball_loss(y_true, m_q[0.50], tau=0.50)
            row["pinball_0.9"] = calculate_pinball_loss(y_true, m_q[0.90], tau=0.90)
        else:
            row["pinball_0.1"] = np.nan
            row["pinball_0.5"] = np.nan
            row["pinball_0.9"] = np.nan

        global_rows.append(row)

    df_global = pd.DataFrame(global_rows).sort_values("wape")

    # 2. Stratified Benchmark Table
    stratified_rows = []
    strata_definitions = [
        ("cuadrante_demanda", ["Smooth", "Erratic", "Intermittent", "Lumpy", "Zero_Demand"]),
        ("pareto_abc", ["A", "B", "C"]),
        ("categoria_clinica", ["Onco-hematología", "Medicación de Alto Impacto / UFPE", "Almacén General"]),
    ]

    for dim_name, strata_values in strata_definitions:
        col_values = test_df[dim_name].to_numpy()
        for stratum in strata_values:
            mask = col_values == stratum
            n_refs = len(np.unique(test_df.filter(pl.col(dim_name) == stratum)["articulo"].to_numpy()))
            n_obs = int(np.sum(mask))
            sub_y_true = y_true[mask]

            for m_name in selected_models:
                y_pred = predictions[m_name]
                sub_y_pred = y_pred[mask]
                row = {
                    "dimension": dim_name,
                    "estrato": stratum,
                    "modelo": m_name,
                    "n_referencias": n_refs,
                    "n_observaciones": n_obs,
                    "demanda_real_total": float(np.sum(sub_y_true)),
                    "wape": calculate_wape(sub_y_true, sub_y_pred),
                    "mae": calculate_mae(sub_y_true, sub_y_pred),
                    "rmse": calculate_rmse(sub_y_true, sub_y_pred),
                }

                m_q = quantiles_dict.get(m_name) if quantiles_dict else None
                if m_q is not None:
                    row["pinball_0.1"] = calculate_pinball_loss(sub_y_true, m_q[0.10][mask], tau=0.10)
                    row["pinball_0.5"] = calculate_pinball_loss(sub_y_true, m_q[0.50][mask], tau=0.50)
                    row["pinball_0.9"] = calculate_pinball_loss(sub_y_true, m_q[0.90][mask], tau=0.90)
                else:
                    row["pinball_0.1"] = np.nan
                    row["pinball_0.5"] = np.nan
                    row["pinball_0.9"] = np.nan

                stratified_rows.append(row)

    df_stratified = pd.DataFrame(stratified_rows)

    return df_global, df_stratified
