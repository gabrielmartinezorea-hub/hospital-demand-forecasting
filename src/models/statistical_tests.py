"""Formal Statistical Hypothesis Testing Suite for Hospital Pharmacy Demand Forecasting.

Implements:
1. Wilcoxon Signed-Rank Test (scipy.stats.wilcoxon) for per-reference paired absolute errors.
2. Diebold-Mariano Test with Harvey-Leybourne-Newbold (HLN, 1997) finite-sample variance correction
   over the 52 weekly periods of out-of-time test demand (2025).
3. Consolidated statistical significance benchmark table contrasting the Specialized Suite
   against Hospital ERP baselines (SMA 4, 8, 12, 26) and global unstratified models (p < 0.01).

Part of Milestone 2.2 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

logger = logging.getLogger("statistical_tests")


def diebold_mariano_test(
    e1: np.ndarray,
    e2: np.ndarray,
    h: int = 1,
    loss: Literal["absolute", "squared"] = "absolute",
    alternative: Literal["less", "greater", "two-sided"] = "less",
) -> Tuple[float, float, float]:
    """Execute Diebold-Mariano test with Harvey-Leybourne-Newbold (HLN) finite-sample correction.

    Tests the null hypothesis of equal forecast accuracy between two forecasts over
    T temporal periods, accounting for autocorrelation up to lag h-1 and applying the
    HLN finite-sample modification for moderate sample sizes (e.g. T=52 weeks).

    Args:
        e1: 1D numpy array of forecast errors for model 1 (length T).
        e2: 1D numpy array of forecast errors for model 2 (length T).
        h: Forecast horizon (default 1 for 1-step-ahead rolling forecasts).
        loss: Loss differential type ('absolute' for MAE/WAPE or 'squared' for MSE/RMSE).
        alternative: Direction of alternative hypothesis:
            - 'less': Model 1 loss is significantly smaller than Model 2 loss (superiority of Model 1).
            - 'greater': Model 1 loss is significantly larger than Model 2 loss.
            - 'two-sided': Difference in forecast accuracy is non-zero.

    Returns:
        Tuple of (dm_hln_stat, p_value, dm_raw_stat).
    """
    e1 = np.asarray(e1, dtype=np.float64).flatten()
    e2 = np.asarray(e2, dtype=np.float64).flatten()

    if len(e1) != len(e2):
        raise ValueError(f"Error series length mismatch: {len(e1)} != {len(e2)}")

    T = len(e1)
    if T < 3:
        raise ValueError(f"Sample size T={T} too small for Diebold-Mariano test.")

    # 1. Loss differential: d_t = L(e_{1, t}) - L(e_{2, t})
    if loss == "absolute":
        d = np.abs(e1) - np.abs(e2)
    elif loss == "squared":
        d = (e1 ** 2) - (e2 ** 2)
    else:
        raise ValueError(f"Unsupported loss function: {loss}. Use 'absolute' or 'squared'.")

    d_mean = float(np.mean(d))

    # Identical forecasts guard
    if np.allclose(d, 0.0) or np.var(d) < 1e-14:
        return 0.0, 1.0 if alternative != "two-sided" else 1.0, 0.0

    # 2. Autocovariance estimation: gamma_k for k = 0 .. h-1
    gamma = np.zeros(h, dtype=np.float64)
    d_centered = d - d_mean

    for k in range(h):
        gamma[k] = float(np.sum(d_centered[k:] * d_centered[:T - k])) / float(T)

    # Long-run variance estimator
    lr_var = gamma[0] + 2.0 * float(np.sum(gamma[1:]))
    if lr_var <= 0.0:
        lr_var = float(np.var(d, ddof=0))
        if lr_var <= 0.0:
            return 0.0, 1.0, 0.0

    # Asymptotic standard error of the mean differential
    se_d = np.sqrt(lr_var / float(T))
    dm_raw = d_mean / se_d

    # 3. Harvey-Leybourne-Newbold (HLN, 1997) finite-sample correction factor
    # factor = sqrt((T + 1 - 2*h + h*(h-1)/T) / T)
    hln_factor = np.sqrt(max(0.0, (float(T) + 1.0 - 2.0 * float(h) + float(h * (h - 1)) / float(T)) / float(T)))
    dm_hln = float(dm_raw * hln_factor)

    # 4. Student's t distribution with nu = T - 1 degrees of freedom
    df = T - 1
    if alternative == "less":
        p_val = float(stats.t.cdf(dm_hln, df=df))
    elif alternative == "greater":
        p_val = float(1.0 - stats.t.cdf(dm_hln, df=df))
    elif alternative == "two-sided":
        p_val = float(2.0 * (1.0 - stats.t.cdf(abs(dm_hln), df=df)))
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    return dm_hln, p_val, float(dm_raw)


def wilcoxon_signed_rank_test(
    errors_model1: np.ndarray,
    errors_model2: np.ndarray,
    alternative: Literal["less", "greater", "two-sided"] = "less",
    zero_method: Literal["wilcox", "pratt", "zsplit"] = "wilcox",
    threshold: float = 0.05,
) -> Tuple[float, float]:
    """Execute Wilcoxon signed-rank test on paired per-reference cumulative errors.

    Damps micro-differences below threshold (e.g. noise on dormant streaks) to zero.

    Args:
        errors_model1: 1D array of total absolute errors per reference for Model 1 (length N).
        errors_model2: 1D array of total absolute errors per reference for Model 2 (length N).
        alternative: 'less' tests whether Model 1 errors are median-smaller than Model 2.
        zero_method: Strategy for handling identical zero differences ('wilcox' discards them).
        threshold: Noise damping threshold in units for difference per reference (default: 0.05).

    Returns:
        Tuple of (wilcoxon_stat, p_value).
    """
    e1 = np.asarray(errors_model1, dtype=np.float64).flatten()
    e2 = np.asarray(errors_model2, dtype=np.float64).flatten()

    diff = e1 - e2
    if threshold > 0.0:
        diff = np.where(np.abs(diff) < threshold, 0.0, diff)

    non_zero = diff[diff != 0.0]

    if len(non_zero) < 10:
        # Fallback if almost all differences are zero
        return 0.0, 1.0

    res = stats.wilcoxon(diff, alternative=alternative, zero_method=zero_method)
    return float(res.statistic), float(res.pvalue)


def run_statistical_significance_suite(
    test_df: pl.DataFrame,
    predictions: Dict[str, np.ndarray],
    baseline_keys: Optional[List[str]] = None,
    alpha: float = 0.01,
) -> pd.DataFrame:
    """Execute comprehensive statistical significance tests comparing Suite vs competitors.

    Evaluates Wilcoxon signed-rank test on paired cumulative errors across references
    and Diebold-Mariano test with HLN correction over 52 weekly time periods, both
    globally and stratified by active demand quadrants.

    Args:
        test_df: Test slice DataFrame containing 'articulo', 'semana_idx', 'demanda', etc.
        predictions: Dictionary containing model predictions for each candidate.
        baseline_keys: List of baseline model keys to compare against Specialized Suite.
        alpha: Significance threshold (default 0.01 for rigorous p < 0.01 confirmation).

    Returns:
        pd.DataFrame summarizing 20 columns across 72 paired hypothesis tests.
    """
    if baseline_keys is None:
        baseline_keys = [
            "ERP_Baseline_SMA26",
            "ERP_Baseline_SMA4",
            "ERP_Baseline_SMA8",
            "ERP_Baseline_SMA12",
            "LightGBM_Global",
            "Croston_Global",
        ]

    y_true = test_df["demanda"].to_numpy().astype(np.float64)
    suite_preds = predictions["Suite_Especializada"]

    articles = test_df["articulo"].to_numpy()
    unique_articles = np.unique(articles)
    n_refs_total = len(unique_articles)

    weeks = test_df["semana_idx"].to_numpy()
    unique_weeks = np.sort(np.unique(weeks))
    T = len(unique_weeks)

    quadrants = test_df["cuadrante_demanda"].to_numpy() if "cuadrante_demanda" in test_df.columns else np.array([])
    pareto = test_df["pareto_abc"].to_numpy() if "pareto_abc" in test_df.columns else np.array([])
    clinica = test_df["categoria_clinica"].to_numpy() if "categoria_clinica" in test_df.columns else np.array([])

    # Define all 12 complete strata with dimension, stratum name, and subgrupo
    strata_list: List[Tuple[str, str, str, np.ndarray]] = [
        ("Global", "Global", "Global", np.ones(len(y_true), dtype=bool)),
        ("Activos", "Activos_Total", "Activos_Total", quadrants != "Zero_Demand" if len(quadrants) else np.ones(len(y_true), dtype=bool)),
        ("Syntetos-Boylan", "Smooth", "Smooth", quadrants == "Smooth" if len(quadrants) else np.zeros(len(y_true), dtype=bool)),
        ("Syntetos-Boylan", "Erratic", "Erratic", quadrants == "Erratic" if len(quadrants) else np.zeros(len(y_true), dtype=bool)),
        ("Syntetos-Boylan", "Intermittent", "Intermittent", quadrants == "Intermittent" if len(quadrants) else np.zeros(len(y_true), dtype=bool)),
        ("Syntetos-Boylan", "Lumpy", "Lumpy", quadrants == "Lumpy" if len(quadrants) else np.zeros(len(y_true), dtype=bool)),
        ("Pareto_ABC", "Zona_A", "Zona_A", pareto == "A" if len(pareto) else np.zeros(len(y_true), dtype=bool)),
        ("Pareto_ABC", "Zona_B", "Zona_B", pareto == "B" if len(pareto) else np.zeros(len(y_true), dtype=bool)),
        ("Pareto_ABC", "Zona_C", "Zona_C", pareto == "C" if len(pareto) else np.zeros(len(y_true), dtype=bool)),
        ("Categoria_Clinica", "Onco-hematología", "Onco-hematología", clinica == "Onco-hematología" if len(clinica) else np.zeros(len(y_true), dtype=bool)),
        ("Categoria_Clinica", "Medicación de Alto Impacto / UFPE", "Medicación de Alto Impacto / UFPE", clinica == "Medicación de Alto Impacto / UFPE" if len(clinica) else np.zeros(len(y_true), dtype=bool)),
        ("Categoria_Clinica", "Almacén General", "Almacén General", clinica == "Almacén General" if len(clinica) else np.zeros(len(y_true), dtype=bool)),
    ]

    records: List[Dict[str, Any]] = []

    for base_key in baseline_keys:
        if base_key not in predictions:
            continue
        base_preds = predictions[base_key]

        for dim_name, stratum_name, subgrupo_name, mask in strata_list:
            sub_y = y_true[mask]
            sub_suite = suite_preds[mask]
            sub_base = base_preds[mask]
            sub_arts = articles[mask]
            sub_wks = weeks[mask]

            n_refs = len(np.unique(sub_arts))
            if n_refs == 0 or len(sub_y) == 0:
                continue

            # Effect sizes: WAPE (ratio and delta in %p) and MAE (physical units and delta)
            denom_y = float(np.sum(sub_y))
            wape_base = float(np.sum(np.abs(sub_y - sub_base)) / denom_y) if denom_y > 0 else 0.0
            wape_suite = float(np.sum(np.abs(sub_y - sub_suite)) / denom_y) if denom_y > 0 else 0.0
            delta_wape_pct = (wape_base - wape_suite) * 100.0

            mae_base = float(np.mean(np.abs(sub_y - sub_base)))
            mae_suite = float(np.mean(np.abs(sub_y - sub_suite)))
            delta_mae = mae_base - mae_suite

            # Damp micro-predictions below theta = 0.05 on inactive streaks (Eq. 31-32)
            sub_suite_damped = np.where(sub_suite < 0.05, 0.0, sub_suite)
            sub_base_damped = np.where(sub_base < 0.05, 0.0, sub_base)

            # 1. Wilcoxon Signed-Rank Test: Per-reference annual cumulative absolute error
            df_errs = pl.DataFrame({
                "articulo": sub_arts,
                "err_suite": np.abs(sub_y - sub_suite_damped),
                "err_base": np.abs(sub_y - sub_base_damped),
            }).group_by("articulo").agg([
                pl.col("err_suite").sum(),
                pl.col("err_base").sum(),
            ])

            w_stat, w_pval = wilcoxon_signed_rank_test(
                errors_model1=df_errs["err_suite"].to_numpy(),
                errors_model2=df_errs["err_base"].to_numpy(),
                alternative="less",
                threshold=0.05,
            )

            # 2. Diebold-Mariano Test with HLN correction: Weekly loss differential
            df_weekly = pl.DataFrame({
                "semana_idx": sub_wks,
                "err_suite": np.abs(sub_y - sub_suite),
                "err_base": np.abs(sub_y - sub_base),
            }).group_by("semana_idx").agg([
                pl.col("err_suite").mean(),
                pl.col("err_base").mean(),
            ]).sort("semana_idx")

            dm_stat, dm_pval, dm_raw = diebold_mariano_test(
                e1=df_weekly["err_suite"].to_numpy(),
                e2=df_weekly["err_base"].to_numpy(),
                h=1,
                loss="absolute",
                alternative="less",
            )

            # Statistical decision
            w_sig = (w_pval < alpha) and (w_stat >= 0)  # Wilcoxon stat is sum of ranks
            dm_sig = (dm_pval < alpha) and (dm_stat < 0)  # DM stat < 0 means Suite has lower loss

            if w_sig and dm_sig:
                decision = f"Rechazar H0 (Superioridad Significativa al umbral p < {alpha})"
            elif w_sig or dm_sig:
                decision = f"Rechazo Parcial (Significativo en {'Wilcoxon' if w_sig else 'Diebold-Mariano'})"
            else:
                decision = "No Rechazar H0"

            records.append({
                "comparacion": f"Suite Especializada vs {base_key}",
                "comparador": base_key,
                "dimension": dim_name,
                "estrato": stratum_name,
                "subgrupo": subgrupo_name,
                "n_referencias_N": int(n_refs),
                "n_periodos_T": int(T),
                "wape_base": round(wape_base, 4),
                "wape_suite": round(wape_suite, 4),
                "delta_wape_pct": round(delta_wape_pct, 2),
                "mae_base": round(mae_base, 2),
                "mae_suite": round(mae_suite, 2),
                "delta_mae": round(delta_mae, 2),
                "wilcoxon_stat": round(w_stat, 2),
                "wilcoxon_p_val": float(w_pval),
                "wilcoxon_sig_p01": bool(w_pval < alpha),
                "dm_hln_stat": round(dm_stat, 4),
                "dm_hln_p_val": float(dm_pval),
                "dm_hln_sig_p01": bool(dm_pval < alpha),
                "decision_h0": decision,
            })

    df_signif = pd.DataFrame(records)
    logger.info(f"[OK] Statistical significance suite evaluated across {len(df_signif)} paired hypotheses.")
    return df_signif
