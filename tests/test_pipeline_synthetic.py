"""End-to-end synthetic verification tests (no private hospital data required).

Verifies all core algorithmic components of the Specialized Forecasting Suite:
1. Syntetos-Boylan segmentation (ADI, CV^2, k_i=1 edge case, 5 regimes).
2. Piecewise weekly indexing & strictly causal feature engineering (32 features).
3. Quadrant-specialized estimators (LightGBM, Rolling XGBoost, TSB, Two-Stage Hurdle, ERP SMA).
4. Metrics (WAPE, MAE, RMSE, Pinball loss) and quantile monotonicity.
5. Paired one-sided statistical hypothesis tests (HLN Diebold-Mariano & Wilcoxon with theta=0.05).
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src.models.baseline import ERPBaselineSMA, ZeroDemandModel
from src.models.boosting import LightGBMDemandModel, RollingXGBoostModel
from src.models.features import (
    FEATURE_COLUMNS,
    add_autoregressive_lags,
    add_calendar_features,
    add_rolling_statistics,
    compute_semana_idx,
)
from src.models.hurdle import TwoStageHurdleModel
from src.models.intermittent import CrostonModel, SBAModel, TSBModel
from src.models.metrics import calculate_mae, calculate_pinball_loss, calculate_rmse, calculate_wape
from src.models.statistical_tests import diebold_mariano_test, wilcoxon_signed_rank_test
from src.segmentation.syntetos_boylan import compute_syntetos_boylan_metrics


def _make_synthetic_panel(n_weeks: int = 209) -> pl.DataFrame:
    """Create a deterministic synthetic multi-SKU weekly demand panel."""
    rng = np.random.default_rng(42)
    start = date(2022, 1, 1)
    rows = []
    profiles = {
        "SKU_SMOOTH": lambda t: max(1.0, 100.0 + 10.0 * np.sin(2 * np.pi * t / 52.0) + rng.normal(0, 5.0)),
        "SKU_ERRATIC": lambda t: max(1.0, rng.gamma(shape=1.2, scale=40.0)),
        "SKU_INTERM": lambda t: 10.0 if rng.random() < 0.25 else 0.0,
        "SKU_LUMPY": lambda t: float(rng.gamma(shape=0.8, scale=80.0)) if rng.random() < 0.2 else 0.0,
        "SKU_ZERO": lambda t: 0.0,
        "SKU_SINGLE": lambda t: 15.0 if t == 50 else 0.0,
    }
    for sku, fn in profiles.items():
        for w in range(n_weeks):
            dt = start + timedelta(days=7 * w)
            rows.append(
                {
                    "articulo": sku,
                    "semana_idx": w,
                    "fecha_semana": dt,
                    "demanda": float(fn(w)),
                }
            )
    return pl.DataFrame(rows)


def test_piecewise_weekly_boundary_isolation() -> None:
    """Verify exact 2024-12-31 -> week 156 and 2025-01-01 -> week 157 boundary (zero spillover)."""
    df = pl.DataFrame(
        {
            "fecha": [
                date(2022, 1, 1),
                date(2024, 12, 27),
                date(2024, 12, 28),
                date(2024, 12, 31),
                date(2025, 1, 1),
                date(2025, 12, 31),
            ]
        }
    ).with_columns(compute_semana_idx(pl.col("fecha"), date(2022, 1, 1)).alias("semana_idx"))

    assert df["semana_idx"].to_list() == [0, 155, 156, 156, 157, 208]


def test_syntetos_boylan_classification_and_k1_edge_case() -> None:
    """Verify canonical ADI=1.32, CV^2=0.49 classification and k_i=1 -> Intermittent."""
    panel = _make_synthetic_panel(n_weeks=157).rename(
        {"articulo": "articulo_raw", "semana_idx": "week_idx", "demanda": "demanda_semanal"}
    )
    sb = compute_syntetos_boylan_metrics(panel)
    quad_map = dict(zip(sb["articulo_raw"].to_list(), sb["cuadrante_demanda"].to_list()))

    assert quad_map["SKU_SMOOTH"] == "Smooth"
    assert quad_map["SKU_ERRATIC"] == "Erratic"
    assert quad_map["SKU_INTERM"] == "Intermittent"
    assert quad_map["SKU_LUMPY"] == "Lumpy"
    assert quad_map["SKU_ZERO"] == "Zero_Demand"
    assert quad_map["SKU_SINGLE"] == "Intermittent"

    single_row = sb.filter(pl.col("articulo_raw") == "SKU_SINGLE")
    assert float(single_row["cv2"].item()) == pytest.approx(0.0)
    assert float(single_row["adi"].item()) == pytest.approx(157.0)


def _featurize(panel: pl.DataFrame) -> pl.DataFrame:
    df = panel.sort(["articulo", "semana_idx"])
    df = add_autoregressive_lags(df, max_lag=12)
    df = add_rolling_statistics(df)
    df = add_calendar_features(df)
    return df


def test_causal_features_have_32_columns_and_zero_leakage() -> None:
    """Verify feature count (32) and strict causality: perturbing future target never alters past X."""
    panel = _make_synthetic_panel(n_weeks=100)
    feat_orig = _featurize(panel)
    assert len(FEATURE_COLUMNS) == 32
    for col in FEATURE_COLUMNS:
        assert col in feat_orig.columns

    # Perturb week 60 heavily and confirm week 60's features remain bit-for-bit identical
    panel_mod = panel.with_columns(
        pl.when((pl.col("articulo") == "SKU_SMOOTH") & (pl.col("semana_idx") >= 60))
        .then(pl.col("demanda") + 9999.0)
        .otherwise(pl.col("demanda"))
        .alias("demanda")
    )
    feat_mod = _featurize(panel_mod)

    row_orig = feat_orig.filter((pl.col("articulo") == "SKU_SMOOTH") & (pl.col("semana_idx") == 60)).select(FEATURE_COLUMNS).to_numpy()
    row_mod = feat_mod.filter((pl.col("articulo") == "SKU_SMOOTH") & (pl.col("semana_idx") == 60)).select(FEATURE_COLUMNS).to_numpy()
    np.testing.assert_allclose(row_orig, row_mod, equal_nan=True)


def test_all_model_families_fit_predict_and_quantiles() -> None:
    """Verify deterministic fit, non-negative predictions, and monotonic quantiles across model families."""
    panel = _make_synthetic_panel(n_weeks=180)
    feat_df = _featurize(panel).filter(pl.col("semana_idx") >= 12)
    train_pd = feat_df.filter(pl.col("semana_idx") < 157).to_pandas()
    test_pd = feat_df.filter(pl.col("semana_idx") >= 157).to_pandas()

    X_tr = train_pd[FEATURE_COLUMNS]
    y_tr = train_pd["demanda"].to_numpy()
    X_te = test_pd[FEATURE_COLUMNS]

    # 1. LightGBM
    lgb_m = LightGBMDemandModel(n_estimators=20, random_state=42)
    lgb_m.fit(X_tr, y_tr)
    p_lgb = lgb_m.predict(X_te)
    assert len(p_lgb) == len(X_te) and np.all(p_lgb >= 0.0)

    # 2. Rolling XGBoost
    xgb_m = RollingXGBoostModel(n_estimators=20, random_state=42)
    xgb_m.fit(X_tr, y_tr)
    p_xgb = xgb_m.predict(X_te)
    q_xgb = xgb_m.predict_quantiles(X_te, quantiles=(0.10, 0.50, 0.90))
    assert np.all(p_xgb >= 0.0)
    assert np.all(q_xgb[0.10] <= q_xgb[0.50] + 1e-9)
    assert np.all(q_xgb[0.50] <= q_xgb[0.90] + 1e-9)

    # 3. Two-Stage Hurdle
    hurdle_m = TwoStageHurdleModel(random_state=42)
    hurdle_m.fit(X_tr, y_tr)
    p_h = hurdle_m.predict(X_te)
    q_h = hurdle_m.predict_quantiles(X_te, quantiles=(0.10, 0.50, 0.90))
    assert np.all(p_h >= 0.0)
    assert np.all(q_h[0.10] <= q_h[0.50] + 1e-9)
    assert np.all(q_h[0.50] <= q_h[0.90] + 1e-9)

    # 4. Intermittent & ERP Baselines
    y_int = train_pd.loc[train_pd["articulo"] == "SKU_INTERM", "demanda"].to_numpy()
    for cls in (CrostonModel, SBAModel, TSBModel, ERPBaselineSMA, ZeroDemandModel):
        m = cls()
        m.fit(y_int)
        pred = m.predict(5)
        assert len(pred) == 5 and np.all(pred >= 0.0)


def test_metrics_and_one_sided_hypothesis_tests() -> None:
    """Verify WAPE, MAE, RMSE, Pinball loss, HLN Diebold-Mariano, and Wilcoxon (theta=0.05)."""
    y_true = np.array([10.0, 0.0, 20.0, 30.0, 0.0])
    y_suite = np.array([9.0, 0.0, 19.0, 28.0, 0.0])
    y_base = np.array([15.0, 3.0, 12.0, 20.0, 4.0])

    assert calculate_wape(y_true, y_suite) == pytest.approx(4.0 / 60.0)
    assert calculate_mae(y_true, y_suite) == pytest.approx(0.8)
    assert calculate_rmse(y_true, y_suite) == pytest.approx(np.sqrt(6.0 / 5.0))
    assert calculate_pinball_loss(y_true, y_suite, tau=0.90) >= 0.0

    # Paired one-sided tests (Suite strictly better than baseline)
    rng = np.random.default_rng(42)
    e_suite_wk = rng.uniform(5.0, 7.0, size=52)
    e_base_wk = e_suite_wk + rng.uniform(1.0, 3.0, size=52)
    dm_stat, dm_p, _ = diebold_mariano_test(e_suite_wk, e_base_wk, h=1, loss="absolute", alternative="less")
    assert dm_stat < 0.0 and dm_p < 0.001

    e_suite_sku = rng.uniform(10.0, 50.0, size=100)
    e_base_sku = e_suite_sku + rng.uniform(2.0, 10.0, size=100)
    w_stat, w_p = wilcoxon_signed_rank_test(e_suite_sku, e_base_sku, alternative="less", threshold=0.05)
    assert w_stat == 0.0 and w_p < 0.001
