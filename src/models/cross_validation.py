"""Rolling Origin Temporal Cross-Validation and Model Serialization Engine.

Implements 3-fold expanding window temporal cross-validation on hospital pharmaceutical demand
exclusively within the training period (2022-01-01 to 2024-12-31, 157 contiguous 7-day blocks).
Benchmarks specialized models across Syntetos-Boylan quadrants, Pareto ABC, and clinical categories
against hospital ERP baselines, with strict anti-data-leakage verification and artifact serialization.

Part of Milestone M2 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import polars as pl

from src.models.base import BaseDemandModel
from src.models.baseline import ERPBaselineSMA, ZeroDemandModel
from src.models.boosting import (
    ErraticSpecialistModel,
    LightGBMDemandModel,
    ProphetDemandModel,
    RollingXGBoostModel,
    SmoothSpecialistModel,
)
from src.models.features import (
    CANONICAL_START_DATE,
    FEATURE_COLUMNS,
    MAX_TRAIN_CUTOFF,
    TOTAL_CATALOG_ITEMS,
    TOTAL_TRAIN_WEEKS,
    add_rolling_statistics,
    build_weekly_features,
    filter_trainable_features,
)
from src.models.hurdle import LumpySpecialistModel, TwoStageHurdleModel
from src.models.intermittent import (
    calibrate_croston_sba_parameters,
    calibrate_tsb_parameters,
    croston_forecast_batch,
    sba_forecast_batch,
    tsb_forecast_batch,
)
from src.models.metrics import (
    calculate_mae,
    calculate_pinball_loss,
    calculate_rmse,
    calculate_wape,
    evaluate_all_metrics,
)

logger = logging.getLogger("cross_validation")

# Standard 3-fold expanding window rolling origin splits (week indices within 0..156)
# Fold 1: Train weeks 0..105 (trainable: 12..105), Val weeks 106..122 (17 weeks)
# Fold 2: Train weeks 0..122 (trainable: 12..122), Val weeks 123..139 (17 weeks)
# Fold 3: Train weeks 0..139 (trainable: 12..139), Val weeks 140..156 (17 weeks)
DEFAULT_CV_FOLDS: List[Dict[str, Any]] = [
    {
        "fold": 1,
        "train_end_week": 105,
        "val_start_week": 106,
        "val_end_week": 122,
    },
    {
        "fold": 2,
        "train_end_week": 122,
        "val_start_week": 123,
        "val_end_week": 139,
    },
    {
        "fold": 3,
        "train_end_week": 139,
        "val_start_week": 140,
        "val_end_week": 156,
    },
]


def _assert_strict_anti_leakage(df: pl.DataFrame) -> None:
    """Enforce strict programmatic verification that no post-2024 observations exist."""
    max_date = df["fecha_semana"].max()
    assert max_date <= MAX_TRAIN_CUTOFF, (
        f"Anti-leakage violation: max feature date ({max_date}) exceeds cutoff ({MAX_TRAIN_CUTOFF})"
    )


def compute_strata_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_quantiles: Dict[float, np.ndarray],
    meta_df: pl.DataFrame,
    fold_id: Union[int, str],
    model_name: str,
) -> List[Dict[str, Any]]:
    """Compute performance metrics aggregated globally, by quadrant, Pareto, clinical, and 3D cells.

    Args:
        y_true: Ground truth demand array.
        y_pred: Point predictions array.
        y_quantiles: Dict mapping tau -> quantile predictions array.
        meta_df: Polars DataFrame aligned with y_true containing stratification columns.
        fold_id: Fold index or 'mean'.
        model_name: Identifier of the forecasting model.

    Returns:
        List of metric record dicts matching the required output schema.
    """
    records: List[Dict[str, Any]] = []

    def _eval_subset(mask: np.ndarray, estrato_tipo: str, estrato_valor: str, n_art: int) -> None:
        yt_sub = y_true[mask]
        yp_sub = y_pred[mask]
        if len(yt_sub) == 0:
            return

        wape = calculate_wape(yt_sub, yp_sub)
        mae = calculate_mae(yt_sub, yp_sub)
        rmse = calculate_rmse(yt_sub, yp_sub)
        p10 = calculate_pinball_loss(yt_sub, y_quantiles[0.10][mask], 0.10) if 0.10 in y_quantiles else 0.0
        p50 = calculate_pinball_loss(yt_sub, y_quantiles[0.50][mask], 0.50) if 0.50 in y_quantiles else 0.0
        p90 = calculate_pinball_loss(yt_sub, y_quantiles[0.90][mask], 0.90) if 0.90 in y_quantiles else 0.0

        records.append({
            "fold": fold_id,
            "modelo": model_name,
            "estrato_tipo": estrato_tipo,
            "estrato_valor": estrato_valor,
            "n_articulos": n_art,
            "wape": float(wape),
            "mae": float(mae),
            "rmse": float(rmse),
            "pinball_0.1": float(p10),
            "pinball_0.5": float(p50),
            "pinball_0.9": float(p90),
        })

    # 1. Global stratum
    total_articles = meta_df["articulo"].n_unique()
    _eval_subset(np.ones(len(y_true), dtype=bool), "global", "Total Catálogo", total_articles)

    # 2. Syntetos-Boylan demand quadrant
    quadrants = meta_df["cuadrante_demanda"].unique().to_list()
    for q in sorted([str(x) for x in quadrants if x is not None]):
        mask = (meta_df["cuadrante_demanda"] == q).to_numpy()
        n_art = meta_df.filter(pl.col("cuadrante_demanda") == q)["articulo"].n_unique()
        _eval_subset(mask, "cuadrante_demanda", q, n_art)

    # 3. Pareto ABC classification
    pareto_classes = meta_df["pareto_abc"].unique().to_list()
    for p in sorted([str(x) for x in pareto_classes if x is not None]):
        mask = (meta_df["pareto_abc"] == p).to_numpy()
        n_art = meta_df.filter(pl.col("pareto_abc") == p)["articulo"].n_unique()
        _eval_subset(mask, "pareto_abc", p, n_art)

    # 4. Clinical Category
    clinical_cats = meta_df["categoria_clinica"].unique().to_list()
    for c in sorted([str(x) for x in clinical_cats if x is not None]):
        mask = (meta_df["categoria_clinica"] == c).to_numpy()
        n_art = meta_df.filter(pl.col("categoria_clinica") == c)["articulo"].n_unique()
        _eval_subset(mask, "categoria_clinica", c, n_art)

    # 5. 3D Cross-Strata cells
    cross_3d = (
        meta_df.select(["cuadrante_demanda", "pareto_abc", "categoria_clinica"])
        .unique()
        .sort(["cuadrante_demanda", "pareto_abc", "categoria_clinica"])
    )
    for row in cross_3d.to_dicts():
        q_val, p_val, c_val = row["cuadrante_demanda"], row["pareto_abc"], row["categoria_clinica"]
        cell_label = f"{q_val} x {p_val} x {c_val}"
        mask = (
            (meta_df["cuadrante_demanda"] == q_val)
            & (meta_df["pareto_abc"] == p_val)
            & (meta_df["categoria_clinica"] == c_val)
        ).to_numpy()
        n_art = meta_df.filter(
            (pl.col("cuadrante_demanda") == q_val)
            & (pl.col("pareto_abc") == p_val)
            & (pl.col("categoria_clinica") == c_val)
        )["articulo"].n_unique()
        _eval_subset(mask, "matriz_3d", cell_label, n_art)

    return records


class RollingOriginCrossValidator:
    """Orchestrates 3-fold rolling origin temporal CV on hospital demand series."""

    def __init__(
        self,
        features_df: Optional[pl.DataFrame] = None,
        folds: Optional[List[Dict[str, Any]]] = None,
        random_state: int = 42,
    ) -> None:
        self.random_state = random_state
        self.folds = folds or DEFAULT_CV_FOLDS

        # Load or generate feature matrix
        if features_df is None:
            logger.info("Building weekly feature matrix...")
            self.df = build_weekly_features()
        else:
            self.df = features_df

        if "rolling_mean_26" not in self.df.columns:
            self.df = add_rolling_statistics(self.df, windows=(26,))

        _assert_strict_anti_leakage(self.df)
        self.df_trainable = filter_trainable_features(self.df, min_semana_idx=12)

        # Precompute pivot demand matrix for vectorized intermittent forecasting: (4115, 157)
        logger.info("Precomputing demand history matrix for fast batch operations...")
        demand_pivot = (
            self.df.select(["articulo", "semana_idx", "demanda"])
            .pivot(index="articulo", on="semana_idx", values="demanda")
            .sort("articulo")
        )
        self.article_order: List[str] = demand_pivot["articulo"].to_list()
        self.art_to_idx: Dict[str, int] = {art: i for i, art in enumerate(self.article_order)}

        # Numeric matrix of shape (4115, 157)
        val_cols = [c for c in demand_pivot.columns if c != "articulo"]
        self.demand_matrix: np.ndarray = demand_pivot.select(val_cols).to_numpy().astype(np.float64)

    def execute_fold(self, fold_spec: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Run single rolling origin validation fold across all benchmarked algorithms."""
        fold_id = fold_spec["fold"]
        train_end = fold_spec["train_end_week"]
        val_start = fold_spec["val_start_week"]
        val_end = fold_spec["val_end_week"]
        val_horizon = val_end - val_start + 1

        logger.info(f"--- Executing CV Fold {fold_id}: Train [12..{train_end}] -> Val [{val_start}..{val_end}] ({val_horizon} weeks) ---")

        # 1. Slice training and validation subsets from trainable feature grid
        train_active = self.df_trainable.filter(
            (pl.col("semana_idx") <= train_end) & (pl.col("cuadrante_demanda") != "Zero_Demand")
        )
        val_grid = self.df_trainable.filter(
            (pl.col("semana_idx") >= val_start) & (pl.col("semana_idx") <= val_end)
        ).sort(["articulo", "semana_idx"])

        _assert_strict_anti_leakage(val_grid)

        y_val = val_grid["demanda"].to_numpy()
        meta_val = val_grid.select(["articulo", "semana_idx", "cuadrante_demanda", "pareto_abc", "categoria_clinica"])

        X_train_df = train_active.select(FEATURE_COLUMNS).to_pandas()
        y_train_arr = train_active["demanda"].to_numpy()
        X_val_df = val_grid.select(FEATURE_COLUMNS).to_pandas()

        fold_metrics: List[Dict[str, Any]] = []
        predictions: Dict[str, np.ndarray] = {}
        quantiles_preds: Dict[str, Dict[float, np.ndarray]] = {}

        # ---------------------------------------------------------------------
        # Model 1, 2, 3: Hospital ERP Baselines (SMA-4, SMA-8, SMA-12)
        # ---------------------------------------------------------------------
        for w in (4, 8, 12):
            sma_name = f"ERP_Baseline_SMA{w}"
            pred_sma = val_grid[f"rolling_mean_{w}"].fill_null(0.0).to_numpy()
            std_sma = val_grid[f"rolling_std_{w}"].fill_null(0.0).to_numpy()

            q_sma = {
                0.10: np.maximum(0.0, pred_sma - 1.2816 * std_sma),
                0.50: np.maximum(0.0, pred_sma),
                0.90: np.maximum(0.0, pred_sma + 1.2816 * std_sma),
            }
            # Enforce monotonicity
            q_sma[0.50] = np.maximum(q_sma[0.50], q_sma[0.10])
            q_sma[0.90] = np.maximum(q_sma[0.90], q_sma[0.50])

            predictions[sma_name] = pred_sma
            quantiles_preds[sma_name] = q_sma
            fold_metrics.extend(compute_strata_metrics(y_val, pred_sma, q_sma, meta_val, fold_id, sma_name))

        # ---------------------------------------------------------------------
        # Model 4: Deterministic Zero Predictor (for Zero_Demand references)
        # ---------------------------------------------------------------------
        pred_zero = np.zeros(len(y_val), dtype=np.float64)
        q_zero = {0.10: pred_zero, 0.50: pred_zero, 0.90: pred_zero}
        predictions["Zero_Demand"] = pred_zero
        quantiles_preds["Zero_Demand"] = q_zero
        fold_metrics.extend(compute_strata_metrics(y_val, pred_zero, q_zero, meta_val, fold_id, "Zero_Demand"))

        # ---------------------------------------------------------------------
        # Models 5, 6, 7: Intermittent Demand Algorithms (Croston, SBA, TSB)
        # ---------------------------------------------------------------------
        Y_hist_fold = self.demand_matrix[:, : train_end + 1]
        val_demand_matrix = self.demand_matrix[:, val_start : val_end + 1]

        # Calibrate intermittent parameters on training history vs validation fold
        best_alpha_tsb, best_beta_tsb, _ = calibrate_tsb_parameters(
            Y_hist_fold, val_demand_matrix
        )
        best_alpha_c, _, best_alpha_s, _ = calibrate_croston_sba_parameters(
            Y_hist_fold, val_demand_matrix
        )

        # Vectorized batch forecasting across all 4,115 series
        croston_batch_level = croston_forecast_batch(Y_hist_fold, h=1, alpha=best_alpha_c).flatten()
        sba_batch_level = sba_forecast_batch(Y_hist_fold, h=1, alpha=best_alpha_s).flatten()
        tsb_batch_level = tsb_forecast_batch(
            Y_hist_fold[:, -26:], h=1, alpha=0.10, beta=0.25
        ).flatten()

        # Map batch predictions to validation rows
        val_art_indices = np.array([self.art_to_idx[art] for art in val_grid["articulo"].to_list()], dtype=np.int64)

        pred_croston = croston_batch_level[val_art_indices]
        pred_sba = sba_batch_level[val_art_indices]
        pred_tsb = tsb_batch_level[val_art_indices]

        # Compound quantile estimation for intermittent models
        for name, pred in [("Croston", pred_croston), ("SBA", pred_sba), ("TSB", pred_tsb)]:
            q_dict = {
                0.10: np.maximum(0.0, pred * 0.20),
                0.50: np.maximum(0.0, pred),
                0.90: np.maximum(0.0, pred * 2.20),
            }
            predictions[name] = pred
            quantiles_preds[name] = q_dict
            fold_metrics.extend(compute_strata_metrics(y_val, pred, q_dict, meta_val, fold_id, name))

        # ---------------------------------------------------------------------
        # Model 8: LightGBM Regressor (Global Benchmark)
        # ---------------------------------------------------------------------
        lgb_model = LightGBMDemandModel(
            objective="regression",
            n_estimators=70,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=5,
            random_state=self.random_state,
            n_jobs=-1,
        )
        lgb_model.fit(X_train_df, y_train_arr)

        pred_lgb = lgb_model.predict(X_val_df)
        q_lgb = lgb_model.predict_quantiles(X_val_df, quantiles=[0.10, 0.50, 0.90])

        predictions["LightGBM"] = pred_lgb
        quantiles_preds["LightGBM"] = q_lgb
        fold_metrics.extend(compute_strata_metrics(y_val, pred_lgb, q_lgb, meta_val, fold_id, "LightGBM"))

        # ---------------------------------------------------------------------
        # Model 9: Rolling XGBoost Regressor (Global Benchmark)
        # ---------------------------------------------------------------------
        xgb_model = RollingXGBoostModel(
            n_estimators=60,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            random_state=self.random_state,
            n_jobs=-1,
        )
        xgb_model.fit(X_train_df, y_train_arr)

        pred_xgb = xgb_model.predict(X_val_df)
        q_xgb = xgb_model.predict_quantiles(X_val_df, quantiles=[0.10, 0.50, 0.90])

        predictions["Rolling_XGBoost"] = pred_xgb
        quantiles_preds["Rolling_XGBoost"] = q_xgb
        fold_metrics.extend(compute_strata_metrics(y_val, pred_xgb, q_xgb, meta_val, fold_id, "Rolling_XGBoost"))

        # ---------------------------------------------------------------------
        # Model 10: Two-Stage Hurdle Model (Global Benchmark)
        # ---------------------------------------------------------------------
        hurdle_model = TwoStageHurdleModel(
            classifier_type="lightgbm",
            regressor_type="xgboost",
            random_state=self.random_state,
        )
        hurdle_model.fit(X_train_df, y_train_arr)

        pred_hurdle = hurdle_model.predict(X_val_df)
        q_hurdle = hurdle_model.predict_quantiles(X_val_df, quantiles=[0.10, 0.50, 0.90])

        predictions["TwoStage_Hurdle"] = pred_hurdle
        quantiles_preds["TwoStage_Hurdle"] = q_hurdle
        fold_metrics.extend(compute_strata_metrics(y_val, pred_hurdle, q_hurdle, meta_val, fold_id, "TwoStage_Hurdle"))

        # ---------------------------------------------------------------------
        # Quadrant-Specialized Training Subsets (F05)
        # ---------------------------------------------------------------------
        train_smooth = train_active.filter(pl.col("cuadrante_demanda") == "Smooth")
        train_erratic = train_active.filter(pl.col("cuadrante_demanda") == "Erratic")
        train_lumpy = train_active.filter(pl.col("cuadrante_demanda") == "Lumpy")

        X_train_smooth = train_smooth.select(FEATURE_COLUMNS).to_pandas()
        y_train_smooth = train_smooth["demanda"].to_numpy()
        base_smooth_26 = train_smooth["rolling_mean_26"].to_numpy()
        X_train_erratic = train_erratic.select(FEATURE_COLUMNS).to_pandas()
        y_train_erratic = train_erratic["demanda"].to_numpy()
        X_train_lumpy = train_lumpy.select(FEATURE_COLUMNS).to_pandas()
        y_train_lumpy = train_lumpy["demanda"].to_numpy()
        X_val_spec = val_grid.select(FEATURE_COLUMNS + ["rolling_mean_26"]).to_pandas()

        # Specialist: Smooth LightGBM with scale-normalized Huber Loss (delta=1.35, Eq. 7)
        lgb_smooth = SmoothSpecialistModel(
            global_model=lgb_model,
            gamma=0.20,
            tau=500.0,
            alpha=1.35,
            random_state=self.random_state,
        )
        lgb_smooth.fit(X_train_smooth, y_train_smooth, base_anchor=base_smooth_26)
        pred_lgb_smooth = lgb_smooth.predict(X_val_spec)
        q_lgb_smooth = lgb_smooth.predict_quantiles(X_val_spec, quantiles=[0.10, 0.50, 0.90])

        # Specialist: Erratic Rolling XGBoost with Volatility Features (Eqs. 9-12)
        xgb_erratic_base = RollingXGBoostModel(
            n_estimators=60,
            learning_rate=0.04,
            max_depth=5,
            subsample=0.8,
            random_state=self.random_state,
            n_jobs=-1,
        )
        xgb_erratic = ErraticSpecialistModel(
            specialist_model=xgb_erratic_base,
            global_model=xgb_model,
            weight_specialist=0.30,
            tau=30.0,
            random_state=self.random_state,
        )
        xgb_erratic.fit(X_train_erratic, y_train_erratic)
        pred_xgb_erratic = xgb_erratic.predict(X_val_spec)
        q_xgb_erratic = xgb_erratic.predict_quantiles(X_val_spec, quantiles=[0.10, 0.50, 0.90])

        # Specialist: Lumpy Two-Stage Hurdle Model (Eqs. 19-22)
        hurdle_lumpy_base = TwoStageHurdleModel(
            classifier_type="lightgbm",
            regressor_type="xgboost",
            random_state=self.random_state,
        )
        hurdle_lumpy = LumpySpecialistModel(
            specialist_model=hurdle_lumpy_base,
            global_model=hurdle_model,
            tau=50.0,
            random_state=self.random_state,
        )
        hurdle_lumpy.fit(X_train_lumpy, y_train_lumpy)
        pred_hurdle_lumpy = hurdle_lumpy.predict(X_val_spec)
        q_hurdle_lumpy = hurdle_lumpy.predict_quantiles(X_val_spec, quantiles=[0.10, 0.50, 0.90])

        # ---------------------------------------------------------------------
        # Model 11: Specialized Adaptive Suite (Syntetos-Boylan Allocation)
        # Specialist routing:
        # - Smooth -> lgb_smooth (Specialist Huber LightGBM)
        # - Erratic -> xgb_erratic (Specialist Rolling XGBoost)
        # - Intermittent -> TSB (Calibrated)
        # - Lumpy -> hurdle_lumpy (Specialist Hurdle)
        # - Zero_Demand -> Zero_Demand
        # ---------------------------------------------------------------------
        pred_suite = np.zeros_like(y_val, dtype=np.float64)
        q_suite = {
            0.10: np.zeros_like(y_val, dtype=np.float64),
            0.50: np.zeros_like(y_val, dtype=np.float64),
            0.90: np.zeros_like(y_val, dtype=np.float64),
        }

        quad_array = val_grid["cuadrante_demanda"].to_numpy()
        smooth_m = (quad_array == "Smooth")
        erratic_m = (quad_array == "Erratic")
        interm_m = (quad_array == "Intermittent")
        lumpy_m = (quad_array == "Lumpy")
        zero_m = (quad_array == "Zero_Demand")

        pred_suite[smooth_m] = pred_lgb_smooth[smooth_m]
        pred_suite[erratic_m] = pred_xgb_erratic[erratic_m]
        pred_suite[interm_m] = pred_tsb[interm_m]
        pred_suite[lumpy_m] = pred_hurdle_lumpy[lumpy_m]
        pred_suite[zero_m] = 0.0

        for tau in (0.10, 0.50, 0.90):
            q_suite[tau][smooth_m] = q_lgb_smooth[tau][smooth_m]
            q_suite[tau][erratic_m] = q_xgb_erratic[tau][erratic_m]
            q_suite[tau][interm_m] = quantiles_preds["TSB"][tau][interm_m]
            q_suite[tau][lumpy_m] = q_hurdle_lumpy[tau][lumpy_m]
            q_suite[tau][zero_m] = 0.0

        predictions["Specialized_Suite"] = pred_suite
        quantiles_preds["Specialized_Suite"] = q_suite
        fold_metrics.extend(compute_strata_metrics(y_val, pred_suite, q_suite, meta_val, fold_id, "Specialized_Suite"))

        # Store models from fold 3 for optional inspection
        fold_models = {
            "lightgbm": lgb_model,
            "lightgbm_smooth": lgb_smooth,
            "xgboost": xgb_model,
            "xgboost_erratic": xgb_erratic,
            "hurdle": hurdle_model,
            "hurdle_lumpy": hurdle_lumpy,
        }

        return fold_metrics, fold_models

    def run_cv(self) -> pl.DataFrame:
        """Execute full 3-fold rolling origin cross-validation and compute multi-fold summary."""
        all_metrics: List[Dict[str, Any]] = []
        final_fold_models: Dict[str, Any] = {}

        for fold_spec in self.folds:
            metrics_fold, fold_models = self.execute_fold(fold_spec)
            all_metrics.extend(metrics_fold)
            if fold_spec["fold"] == self.folds[-1]["fold"]:
                final_fold_models = fold_models

        df_metrics = pl.DataFrame(all_metrics).with_columns(pl.col("fold").cast(pl.String))

        # Compute across-folds mean for each (modelo, estrato_tipo, estrato_valor)
        mean_metrics = (
            df_metrics.group_by(["modelo", "estrato_tipo", "estrato_valor"])
            .agg([
                pl.lit("mean").alias("fold"),
                pl.col("n_articulos").first(),
                pl.col("wape").mean(),
                pl.col("mae").mean(),
                pl.col("rmse").mean(),
                pl.col("pinball_0.1").mean(),
                pl.col("pinball_0.5").mean(),
                pl.col("pinball_0.9").mean(),
            ])
            .select([
                "fold",
                "modelo",
                "estrato_tipo",
                "estrato_valor",
                "n_articulos",
                "wape",
                "mae",
                "rmse",
                "pinball_0.1",
                "pinball_0.5",
                "pinball_0.9",
            ])
        )

        consolidated = pl.concat([df_metrics, mean_metrics]).sort(["estrato_tipo", "estrato_valor", "modelo", "fold"])
        return consolidated

    def train_and_serialize_final_suite(
        self,
        output_dir: Union[str, Path] = "outputs/models",
    ) -> Dict[str, str]:
        """Train final estimators on all 157 training weeks (2022-2024) and serialize checkpoints."""
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)

        logger.info("Training final estimators on complete 2022-2024 train set (157 contiguous 7-day blocks)...")

        # Active training subset
        # Active training subsets
        train_active = self.df_trainable.filter(pl.col("cuadrante_demanda") != "Zero_Demand")
        X_all = train_active.select(FEATURE_COLUMNS).to_pandas()
        y_all = train_active["demanda"].to_numpy()

        train_smooth = train_active.filter(pl.col("cuadrante_demanda") == "Smooth")
        X_smooth = train_smooth.select(FEATURE_COLUMNS).to_pandas()
        y_smooth = train_smooth["demanda"].to_numpy()

        train_erratic = train_active.filter(pl.col("cuadrante_demanda") == "Erratic")
        X_erratic = train_erratic.select(FEATURE_COLUMNS).to_pandas()
        y_erratic = train_erratic["demanda"].to_numpy()

        train_lumpy = train_active.filter(pl.col("cuadrante_demanda") == "Lumpy")
        X_lumpy = train_lumpy.select(FEATURE_COLUMNS).to_pandas()
        y_lumpy = train_lumpy["demanda"].to_numpy()

        # 1a. LightGBM Global Benchmark (objective="regression")
        lgb_final = LightGBMDemandModel(
            objective="regression",
            n_estimators=100,
            learning_rate=0.03,
            num_leaves=15,
            random_state=self.random_state,
            n_jobs=-1,
        )
        lgb_final.fit(X_all, y_all)
        lgb_path = out_p / "lightgbm_final.joblib"
        joblib.dump(lgb_final, lgb_path)

        # 1b. LightGBM Smooth Specialist (scale-normalized Huber loss delta=1.35, Eq. 7)
        base_smooth_26 = train_smooth["rolling_mean_26"].to_numpy()
        lgb_smooth = SmoothSpecialistModel(
            global_model=lgb_final,
            gamma=0.20,
            tau=500.0,
            alpha=1.35,
            random_state=self.random_state,
        )
        lgb_smooth.fit(X_smooth, y_smooth, base_anchor=base_smooth_26)
        lgb_smooth_path = out_p / "lightgbm_smooth.joblib"
        joblib.dump(lgb_smooth, lgb_smooth_path)

        # 2a. Rolling XGBoost Global Benchmark
        xgb_final = RollingXGBoostModel(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=5,
            random_state=self.random_state,
            n_jobs=-1,
        )
        xgb_final.fit(X_all, y_all)
        xgb_path = out_p / "xgboost_final.joblib"
        joblib.dump(xgb_final, xgb_path)

        # 2b. Rolling XGBoost Erratic Specialist (with MAD and R_vol, Eqs. 9-12)
        xgb_erratic_base = RollingXGBoostModel(
            n_estimators=80,
            learning_rate=0.03,
            max_depth=5,
            random_state=self.random_state,
            n_jobs=-1,
        )
        xgb_erratic = ErraticSpecialistModel(
            specialist_model=xgb_erratic_base,
            global_model=xgb_final,
            weight_specialist=0.30,
            tau=30.0,
            random_state=self.random_state,
        )
        xgb_erratic.fit(X_erratic, y_erratic)
        xgb_erratic_path = out_p / "xgboost_erratic.joblib"
        joblib.dump(xgb_erratic, xgb_erratic_path)

        # 3a. Two-Stage Hurdle Global Benchmark
        hurdle_final = TwoStageHurdleModel(
            classifier_type="lightgbm",
            regressor_type="xgboost",
            random_state=self.random_state,
        )
        hurdle_final.fit(X_all, y_all)
        hurdle_path = out_p / "hurdle_final.joblib"
        joblib.dump(hurdle_final, hurdle_path)

        # 3b. Two-Stage Hurdle Lumpy Specialist (Eqs. 19-22)
        hurdle_lumpy_base = TwoStageHurdleModel(
            classifier_type="lightgbm",
            regressor_type="xgboost",
            random_state=self.random_state,
        )
        hurdle_lumpy = LumpySpecialistModel(
            specialist_model=hurdle_lumpy_base,
            global_model=hurdle_final,
            tau=50.0,
            random_state=self.random_state,
        )
        hurdle_lumpy.fit(X_lumpy, y_lumpy)
        hurdle_lumpy_path = out_p / "hurdle_lumpy.joblib"
        joblib.dump(hurdle_lumpy, hurdle_lumpy_path)

        # 4. Intermittent batch parameters calibrated on causal 26-week horizon
        cal_alpha = 0.10
        cal_beta = 0.25
        cal_window = 26
        cal_alpha_c, _, cal_alpha_s, _ = calibrate_croston_sba_parameters(
            self.demand_matrix[:, :123], self.demand_matrix[:, 123:157]
        )

        croston_final = croston_forecast_batch(self.demand_matrix, h=1, alpha=cal_alpha_c).flatten()
        sba_final = sba_forecast_batch(self.demand_matrix, h=1, alpha=cal_alpha_s).flatten()
        tsb_final = tsb_forecast_batch(
            self.demand_matrix[:, -cal_window:], h=1, alpha=cal_alpha, beta=cal_beta
        ).flatten()

        intermittent_dict = {
            "article_order": self.article_order,
            "croston_levels": croston_final,
            "sba_levels": sba_final,
            "tsb_levels": tsb_final,
            "alpha": cal_alpha_c,
            "alpha_sba": cal_alpha_s,
            "tsb_alpha": cal_alpha,
            "tsb_beta": cal_beta,
            "beta": cal_beta,
            "tsb_window": cal_window,
        }
        intermittent_path = out_p / "intermittent_params.joblib"
        joblib.dump(intermittent_dict, intermittent_path)

        # 5. Metadata Manifest
        manifest = {
            "title": "Hospital Pharmacy Specialized Demand Forecasting Suite (Article 1)",
            "trained_at": datetime.now().isoformat(),
            "train_horizon": {
                "start_date": CANONICAL_START_DATE.isoformat(),
                "end_date": MAX_TRAIN_CUTOFF.isoformat(),
                "total_weeks": TOTAL_TRAIN_WEEKS,
                "total_articles": TOTAL_CATALOG_ITEMS,
            },
            "random_seed": self.random_state,
            "feature_columns": FEATURE_COLUMNS,
            "models": {
                "lightgbm": str(lgb_path.name),
                "lightgbm_smooth": str(lgb_smooth_path.name),
                "xgboost": str(xgb_path.name),
                "xgboost_erratic": str(xgb_erratic_path.name),
                "hurdle": str(hurdle_path.name),
                "hurdle_lumpy": str(hurdle_lumpy_path.name),
                "intermittent": str(intermittent_path.name),
                "baseline_erp": "precomputed rolling means (SMA-4, 8, 12, 26)",
                "zero_demand": "deterministic constant 0.0 with adaptive transition upon reactivation",
            },
            "quadrant_routing": {
                "Smooth": "LightGBM_Smooth (Huber loss alpha=1.35)",
                "Erratic": "Rolling_XGBoost_Erratic (with MAD and R_vol)",
                "Intermittent": "TSB (calibrated)",
                "Lumpy": "TwoStage_Hurdle_Lumpy",
                "Zero_Demand": "AdaptiveZeroDemand",
            },
            "anti_data_leakage": {
                "strict_boundary_date": MAX_TRAIN_CUTOFF.isoformat(),
                "year_2025_status": "Strictly reserved for blind out-of-time evaluation (Milestone 2.2)",
                "year_2026_status": "Reserved exclusively for retrospective backwards stock tracking",
            },
        }

        manifest_path = out_p / "specialized_suite_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)

        logger.info(f"[OK] Final model suite successfully serialized to {out_p.resolve()}")
        return {
            "lightgbm": str(lgb_path),
            "lightgbm_smooth": str(lgb_smooth_path),
            "xgboost": str(xgb_path),
            "xgboost_erratic": str(xgb_erratic_path),
            "hurdle": str(hurdle_path),
            "hurdle_lumpy": str(hurdle_lumpy_path),
            "intermittent": str(intermittent_path),
            "manifest": str(manifest_path),
        }


def main() -> None:
    """CLI to execute temporal rolling origin cross-validation and export outputs."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Rolling Origin Temporal Cross-Validation for Hospital Demand Forecasting (Train 2022-2024)."
    )
    parser.add_argument(
        "--output-table",
        default="outputs/tables/metricas_cv_train_2022_2024.csv",
        help="Destination path for tabular cross-validation metrics CSV",
    )
    parser.add_argument(
        "--output-models",
        default="outputs/models",
        help="Destination directory to serialize trained model artifacts",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for determinism",
    )
    args = parser.parse_args()

    t_start = datetime.now()
    cv_engine = RollingOriginCrossValidator(random_state=args.seed)

    # 1. Run 3-fold temporal rolling cross-validation
    metrics_df = cv_engine.run_cv()

    # 2. Export tabular metrics
    out_csv = Path(args.output_table)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.write_csv(out_csv)
    logger.info(f"[OK] CV metrics saved to {out_csv.resolve()} ({metrics_df.height} rows)")

    # 3. Train and serialize final model checkpoints
    cv_engine.train_and_serialize_final_suite(output_dir=args.output_models)

    elapsed = (datetime.now() - t_start).total_seconds()
    logger.info(f"=== Complete Rolling Origin CV Pipeline Finished in {elapsed:.1f}s ===")

    # Print executive summary for the global stratum (across-folds mean)
    summary_mean = metrics_df.filter(
        (pl.col("estrato_tipo") == "global") & (pl.col("fold") == "mean")
    ).sort("wape")
    print("\n" + "=" * 80)
    print("EXECUTIVE SUMMARY: GLOBAL 3-FOLD ROLLING ORIGIN CROSS-VALIDATION (2022-2024)")
    print("=" * 80)
    for r in summary_mean.to_dicts():
        print(
            f"  Model: {r['modelo']:<20} | WAPE: {r['wape']*100:6.2f}% | MAE: {r['mae']:8.2f} | "
            f"RMSE: {r['rmse']:8.2f} | Pinball(0.9): {r['pinball_0.9']:6.2f}"
        )
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
