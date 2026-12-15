r"""Core Economic Impact and Financial Mismatch Calculation Engine.

This module quantifies the financial consequences of demand forecasting errors
in hospital pharmacy logistics, comparing the specialized predictive suite
against operational ERP baselines (ERP SMA-26 and ERP SMA-4) on the 2025 out-of-time
test cohort (4,115 pharmaceutical SKUs over 52 weeks, 213,980 observations).

Key Metrics:
1. Gross Financial Mismatch per SKU and week:
   FM_{i,t} = C_i * |y_{i,t} - \hat{y}_{i,t}|
2. Annual Financial Mismatch:
   FM_S = sum_{i in S} sum_{t=1}^{52} C_i * |y_{i,t} - \hat{y}_{i,t}|
3. Cost-Weighted WAPE (WAPE_EUR):
   WAPE_EUR(S) = (sum_{i in S} sum_t C_i * |y_{i,t} - \hat{y}_{i,t}|) / (sum_{i in S} sum_t C_i * y_{i,t})
4. Net Financial Savings:
   Delta EUR_base = FM_{S, base} - FM_{S, suite}
5. Percentage Point Reduction in Cost-Weighted WAPE:
   Delta WAPE_EUR_pp = (WAPE_EUR, base - WAPE_EUR, suite) * 100

Part of Milestone 2.3 (Article 1: npj Digital Medicine).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

logger = logging.getLogger("economic_impact")

# Aesthetic publication styling
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.color"] = "#333333"
plt.rcParams["ytick.color"] = "#333333"

# Canonical order of strata
QUADRANTS_ORDER: List[str] = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Zero_Demand"]
PARETO_ORDER: List[str] = ["A", "B", "C"]
CLINICAL_ORDER: List[str] = [
    "Onco-hematología",
    "Medicación de Alto Impacto / UFPE",
    "Almacén General",
]


def _to_1d_float_array(arr: Any) -> np.ndarray:
    """Coerce arbitrary sequence or series to a 1D float64 numpy array."""
    if arr is None:
        return np.array([], dtype=np.float64)
    if hasattr(arr, "to_numpy"):
        res = arr.to_numpy(dtype=np.float64)
    elif hasattr(arr, "values"):
        res = np.asarray(arr.values, dtype=np.float64)
    else:
        res = np.asarray(arr, dtype=np.float64)
    return np.atleast_1d(res).ravel().astype(np.float64, copy=False)


def calculate_financial_mismatch(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
    unit_costs: Union[np.ndarray, pd.Series, Sequence[float]],
) -> np.ndarray:
    r"""Calculate Gross Financial Mismatch per observation (SKU and week).

    Formula:
        FM_{i,t} = C_i * |y_{i,t} - \hat{y}_{i,t}|

    Args:
        y_true: Observed ground-truth demand in base units.
        y_pred: Forecasted demand in base units (non-negative).
        unit_costs: Weighted average unit acquisition cost in EUR (C_i >= 0).

    Returns:
        1D float64 array of monetary mismatches in EUR (strictly >= 0).

    Raises:
        ValueError: If input arrays have unequal lengths or contain negative costs/demands.
    """
    yt = _to_1d_float_array(y_true)
    yp = _to_1d_float_array(y_pred)
    c = _to_1d_float_array(unit_costs)

    if not (len(yt) == len(yp) == len(c)):
        raise ValueError(
            f"Arrays must have identical length: len(y_true)={len(yt)}, "
            f"len(y_pred)={len(yp)}, len(unit_costs)={len(c)}"
        )

    if len(yt) == 0:
        return np.array([], dtype=np.float64)

    if np.any(c < 0.0):
        raise ValueError("Unit costs (unit_costs) must be strictly non-negative (>= 0).")
    if np.any(yt < 0.0):
        raise ValueError("Ground-truth demand (y_true) must be strictly non-negative (>= 0).")
    if np.any(yp < 0.0):
        raise ValueError("Forecasted demand (y_pred) must be strictly non-negative (>= 0).")

    return c * np.abs(yt - yp)


def calculate_annual_financial_mismatch(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
    unit_costs: Union[np.ndarray, pd.Series, Sequence[float]],
) -> float:
    """Calculate the sum of Gross Financial Mismatch across all given observations.

    Args:
        y_true: Observed demand array.
        y_pred: Predicted demand array.
        unit_costs: Unit acquisition cost array.

    Returns:
        Scalar total financial mismatch in EUR.
    """
    mismatches = calculate_financial_mismatch(y_true, y_pred, unit_costs)
    if len(mismatches) == 0:
        return 0.0
    return float(np.sum(mismatches))


def calculate_cost_weighted_wape(
    y_true: Union[np.ndarray, pd.Series, Sequence[float]],
    y_pred: Union[np.ndarray, pd.Series, Sequence[float]],
    unit_costs: Union[np.ndarray, pd.Series, Sequence[float]],
    as_percentage: bool = False,
    eps: float = 0.0,
) -> float:
    r"""Calculate Cost-Weighted Weighted Absolute Percentage Error (WAPE_EUR).

    Formula:
        WAPE_EUR = sum_i sum_t (C_i * |y_{i,t} - \hat{y}_{i,t}|) / sum_i sum_t (C_i * y_{i,t})

    Boundary Handling:
        - If sum(C_i * y_{i,t}) == 0 and numerator == 0: returns 0.0 (perfect zero forecast).
        - If sum(C_i * y_{i,t}) == 0 and numerator > 0: returns 1.0 (or 100.0% if as_percentage=True).

    Args:
        y_true: Observed ground-truth demand in base units.
        y_pred: Forecasted demand in base units.
        unit_costs: Weighted average unit acquisition cost in EUR.
        as_percentage: If True, returns value in [0, 100] range; otherwise [0, 1].
        eps: Small epsilon for denominator stabilization (default: 0.0).

    Returns:
        Float value of cost-weighted WAPE.
    """
    yt = _to_1d_float_array(y_true)
    yp = _to_1d_float_array(y_pred)
    c = _to_1d_float_array(unit_costs)

    if len(yt) == 0:
        return 0.0

    mismatches = calculate_financial_mismatch(yt, yp, c)
    num = float(np.sum(mismatches))
    spend = float(np.sum(c * yt))

    scale = 100.0 if as_percentage else 1.0

    if spend <= 0.0:
        return 0.0 if num == 0.0 else scale

    if eps > 0.0:
        return float((num / (spend + eps)) * scale)

    return float((num / spend) * scale)


def load_economic_evaluation_dataset(
    cache_path: Union[str, Path] = "data/processed/predicciones_test_2025.parquet",
    force_recompute: bool = False,
) -> pd.DataFrame:
    """Load or generate the consolidated 2025 test evaluation dataset.

    Contains all 213,980 rows (4,115 SKUs x 52 weeks), static metadata,
    demanda, coste_medio_unitario, and rolling predictions for:
    - Suite_Especializada
    - ERP_Baseline_SMA26
    - ERP_Baseline_SMA4
    - ERP_Baseline_SMA8
    - ERP_Baseline_SMA12

    Args:
        cache_path: Path to cached parquet file.
        force_recompute: If True, recomputes rolling predictions via models.

    Returns:
        pd.DataFrame with 213,980 rows and required columns.
    """
    cache_p = Path(cache_path)

    if cache_p.exists() and not force_recompute:
        logger.info("Loading cached test predictions from %s", cache_p)
        df = pl.read_parquet(cache_p).to_pandas()
        return df

    logger.info("Generating test predictions from scratch using model artifacts...")
    from src.models.evaluation import (
        build_test_evaluation_grid,
        generate_rolling_test_predictions,
        load_pretrained_models,
    )

    test_df, full_grid = build_test_evaluation_grid(return_full_grid=True)
    models = load_pretrained_models()
    preds = generate_rolling_test_predictions(test_df, models, full_grid_df=full_grid)

    out_df = test_df.select([
        "articulo",
        "semana_idx",
        "fecha_semana",
        "semana_del_anio",
        "demanda",
        "coste_medio_unitario",
        "cuadrante_demanda",
        "pareto_abc",
        "categoria_clinica",
    ])
    for col_name, arr in preds.items():
        out_df = out_df.with_columns(pl.Series(col_name, arr))

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(cache_p)
    logger.info("Successfully cached %d rows to %s", out_df.height, cache_p)
    return out_df.to_pandas()


def _compute_single_stratum_metrics(
    sub_df: pd.DataFrame,
    dimension: str,
    estrato: str,
    suite_col: str,
    sma26_col: str,
    sma4_col: str,
) -> Dict[str, Any]:
    """Compute financial mismatch and savings metrics for a single data partition."""
    n_refs = int(sub_df["articulo"].nunique()) if len(sub_df) > 0 else 0

    if len(sub_df) == 0:
        return {
            "dimension": dimension,
            "estrato": estrato,
            "n_referencias": 0,
            "gasto_real_2025_eur": 0.0,
            "desajuste_suite_eur": 0.0,
            "desajuste_erp_sma26_eur": 0.0,
            "desajuste_erp_sma4_eur": 0.0,
            "wape_eur_suite_pct": 0.0,
            "wape_eur_erp_sma26_pct": 0.0,
            "wape_eur_erp_sma4_pct": 0.0,
            "delta_eur_vs_sma26": 0.0,
            "delta_wape_eur_vs_sma26_pp": 0.0,
            "reduccion_relativa_vs_sma26_pct": 0.0,
            "delta_eur_vs_sma4": 0.0,
            "delta_wape_eur_vs_sma4_pp": 0.0,
            "reduccion_relativa_vs_sma4_pct": 0.0,
        }

    y_true = sub_df["demanda"].to_numpy().astype(np.float64)
    costs = sub_df["coste_medio_unitario"].to_numpy().astype(np.float64)
    p_suite = sub_df[suite_col].to_numpy().astype(np.float64)
    p_sma26 = sub_df[sma26_col].to_numpy().astype(np.float64)
    p_sma4 = sub_df[sma4_col].to_numpy().astype(np.float64)

    spend = float(np.sum(costs * y_true))
    m_suite = float(np.sum(costs * np.abs(y_true - p_suite)))
    m_sma26 = float(np.sum(costs * np.abs(y_true - p_sma26)))
    m_sma4 = float(np.sum(costs * np.abs(y_true - p_sma4)))

    wape_suite = (m_suite / spend * 100.0) if spend > 0 else (0.0 if m_suite == 0 else 100.0)
    wape_sma26 = (m_sma26 / spend * 100.0) if spend > 0 else (0.0 if m_sma26 == 0 else 100.0)
    wape_sma4 = (m_sma4 / spend * 100.0) if spend > 0 else (0.0 if m_sma4 == 0 else 100.0)

    delta_eur_sma26 = m_sma26 - m_suite
    delta_wape_sma26_pp = wape_sma26 - wape_suite
    rel_red_sma26 = (delta_eur_sma26 / m_sma26 * 100.0) if m_sma26 > 0 else 0.0

    delta_eur_sma4 = m_sma4 - m_suite
    delta_wape_sma4_pp = wape_sma4 - wape_suite
    rel_red_sma4 = (delta_eur_sma4 / m_sma4 * 100.0) if m_sma4 > 0 else 0.0

    return {
        "dimension": dimension,
        "estrato": estrato,
        "n_referencias": n_refs,
        "gasto_real_2025_eur": round(spend, 2),
        "desajuste_suite_eur": round(m_suite, 2),
        "desajuste_erp_sma26_eur": round(m_sma26, 2),
        "desajuste_erp_sma4_eur": round(m_sma4, 2),
        "wape_eur_suite_pct": round(wape_suite, 2),
        "wape_eur_erp_sma26_pct": round(wape_sma26, 2),
        "wape_eur_erp_sma4_pct": round(wape_sma4, 2),
        "delta_eur_vs_sma26": round(delta_eur_sma26, 2),
        "delta_wape_eur_vs_sma26_pp": round(delta_wape_sma26_pp, 2),
        "reduccion_relativa_vs_sma26_pct": round(rel_red_sma26, 2),
        "delta_eur_vs_sma4": round(delta_eur_sma4, 2),
        "delta_wape_eur_vs_sma4_pp": round(delta_wape_sma4_pp, 2),
        "reduccion_relativa_vs_sma4_pct": round(rel_red_sma4, 2),
    }


def compute_economic_impact_strata(
    df: pd.DataFrame,
    suite_col: str = "Suite_Especializada",
    sma26_col: str = "ERP_Baseline_SMA26",
    sma4_col: str = "ERP_Baseline_SMA4",
    include_3d: bool = True,
) -> pd.DataFrame:
    """Compute multidimensional economic impact breakdown across all strategic dimensions.

    Strata computed:
    1. Global: Hospital Total (4,115 SKUs)
    2. Pareto ABC: Zona A (134), Zona B (247), Zona C (3,734)
    3. Categoria Clinica: Onco-hematología (716), Medicación de Alto Impacto / UFPE (289), Almacén General (3,110)
    4. Cuadrante Demanda: Smooth (282), Erratic (105), Intermittent (1,144), Lumpy (614), Zero_Demand (1,970)
    5. Matriz 3D (45 cells): 5 Quadrants x 3 Pareto x 3 Clinical (if include_3d=True)

    Args:
        df: DataFrame containing the 2025 test dataset (213,980 rows).
        suite_col: Name of column containing Suite predictions.
        sma26_col: Name of column containing ERP SMA-26 predictions.
        sma4_col: Name of column containing ERP SMA-4 predictions.
        include_3d: Whether to append the 45 3D cross-classification rows.

    Returns:
        pd.DataFrame with consolidated metrics.
    """
    rows: List[Dict[str, Any]] = []

    # 1. Global
    rows.append(
        _compute_single_stratum_metrics(
            df,
            dimension="global",
            estrato="Total Hospital (Catálogo Completo)",
            suite_col=suite_col,
            sma26_col=sma26_col,
            sma4_col=sma4_col,
        )
    )

    # 2. Pareto ABC
    for p in PARETO_ORDER:
        sub = df[df["pareto_abc"] == p]
        rows.append(
            _compute_single_stratum_metrics(
                sub,
                dimension="pareto_abc",
                estrato=f"Zona {p}",
                suite_col=suite_col,
                sma26_col=sma26_col,
                sma4_col=sma4_col,
            )
        )

    # 3. Categoria Clinica
    for c in CLINICAL_ORDER:
        sub = df[df["categoria_clinica"] == c]
        rows.append(
            _compute_single_stratum_metrics(
                sub,
                dimension="categoria_clinica",
                estrato=c,
                suite_col=suite_col,
                sma26_col=sma26_col,
                sma4_col=sma4_col,
            )
        )

    # 4. Cuadrante Demanda
    for q in QUADRANTS_ORDER:
        sub = df[df["cuadrante_demanda"] == q]
        rows.append(
            _compute_single_stratum_metrics(
                sub,
                dimension="cuadrante_demanda",
                estrato=q,
                suite_col=suite_col,
                sma26_col=sma26_col,
                sma4_col=sma4_col,
            )
        )

    # 5. Full 3D Matrix (45 cells)
    if include_3d:
        for q in QUADRANTS_ORDER:
            for p in PARETO_ORDER:
                for c in CLINICAL_ORDER:
                    mask = (
                        (df["cuadrante_demanda"] == q)
                        & (df["pareto_abc"] == p)
                        & (df["categoria_clinica"] == c)
                    )
                    sub = df[mask]
                    cell_label = f"{q} | Zona {p} | {c}"
                    rows.append(
                        _compute_single_stratum_metrics(
                            sub,
                            dimension="matriz_3d",
                            estrato=cell_label,
                            suite_col=suite_col,
                            sma26_col=sma26_col,
                            sma4_col=sma4_col,
                        )
                    )

    return pd.DataFrame(rows)


def identify_top_financial_saving_skus(
    df: pd.DataFrame,
    catalog_path: Union[str, Path] = "data/processed/catalogo_segmentado.parquet",
    top_n: int = 5,
    baseline: str = "SMA26",
    suite_col: str = "Suite_Especializada",
    sma26_col: str = "ERP_Baseline_SMA26",
    sma4_col: str = "ERP_Baseline_SMA4",
) -> pd.DataFrame:
    r"""Identify the pharmaceutical references with the largest net monetary savings.

    Computes for each SKU:
        Annual Mismatch Suite = sum_{t=1}^{52} C_i * |y - \hat{y}_{suite}|
        Annual Mismatch Baseline = sum_{t=1}^{52} C_i * |y - \hat{y}_{base}|
        Delta EUR = Mismatch Baseline - Mismatch Suite

    Args:
        df: DataFrame with 2025 test dataset (213,980 rows).
        catalog_path: Path to catalogo_segmentado.parquet for metadata enrichment.
        top_n: Number of top SKUs to return (default: 5).
        baseline: Baseline comparison to sort by ('SMA26' or 'SMA4').
        suite_col: Name of column containing Suite predictions.
        sma26_col: Name of column containing ERP SMA-26 predictions.
        sma4_col: Name of column containing ERP SMA-4 predictions.

    Returns:
        pd.DataFrame containing the top SKUs ranked by absolute net monetary savings.
    """
    cat = pl.read_parquet(catalog_path).to_pandas()
    meta_cols = [
        "articulo_raw",
        "codigo_nacional_6",
        "descripcion",
        "atc_codigo",
        "atc_nombre",
        "cuadrante_demanda",
        "pareto_abc",
        "categoria_clinica",
    ]
    meta = cat[meta_cols].drop_duplicates(subset=["articulo_raw"])

    # Aggregate SKU level
    df_calc = df.copy()
    y_true = df_calc["demanda"].to_numpy()
    costs = df_calc["coste_medio_unitario"].to_numpy()
    p_suite = df_calc[suite_col].to_numpy()
    p_sma26 = df_calc[sma26_col].to_numpy()
    p_sma4 = df_calc[sma4_col].to_numpy()

    df_calc["spend"] = costs * y_true
    df_calc["m_suite"] = costs * np.abs(y_true - p_suite)
    df_calc["m_sma26"] = costs * np.abs(y_true - p_sma26)
    df_calc["m_sma4"] = costs * np.abs(y_true - p_sma4)

    sku_agg = (
        df_calc.groupby("articulo")
        .agg({
            "demanda": "sum",
            "spend": "sum",
            "coste_medio_unitario": "first",
            "m_suite": "sum",
            "m_sma26": "sum",
            "m_sma4": "sum",
        })
        .reset_index()
    )

    sku_agg["delta_eur_vs_sma26"] = sku_agg["m_sma26"] - sku_agg["m_suite"]
    sku_agg["delta_eur_vs_sma4"] = sku_agg["m_sma4"] - sku_agg["m_suite"]

    # Merge metadata
    merged = pd.merge(
        sku_agg,
        meta,
        left_on="articulo",
        right_on="articulo_raw",
        how="left",
    )

    sort_col = "delta_eur_vs_sma26" if baseline.upper() == "SMA26" else "delta_eur_vs_sma4"
    top_df = merged.sort_values(by=sort_col, ascending=False).head(top_n).copy()

    # Reorder columns
    ordered_cols = [
        "articulo",
        "codigo_nacional_6",
        "descripcion",
        "atc_codigo",
        "atc_nombre",
        "categoria_clinica",
        "pareto_abc",
        "cuadrante_demanda",
        "coste_medio_unitario",
        "demanda",
        "spend",
        "m_suite",
        "m_sma26",
        "m_sma4",
        "delta_eur_vs_sma26",
        "delta_eur_vs_sma4",
    ]
    top_df = top_df[ordered_cols].reset_index(drop=True)

    # Round numeric values
    for col in [
        "coste_medio_unitario",
        "demanda",
        "spend",
        "m_suite",
        "m_sma26",
        "m_sma4",
        "delta_eur_vs_sma26",
        "delta_eur_vs_sma4",
    ]:
        top_df[col] = top_df[col].round(2)

    return top_df


def format_latex_booktabs(summary_df: pd.DataFrame) -> str:
    """Format the economic impact summary into scientific publication-ready LaTeX (booktabs).

    Filters to the main 12 strategic strata (Global, Pareto, Clinical, Quadrants).
    Uses professional booktabs table formatting with proper decimal alignments,
    LaTeX symbol escaping, and informative table notes.

    Args:
        summary_df: Consolidated economic impact summary DataFrame.

    Returns:
        String containing complete valid LaTeX table snippet.
    """
    # Filter to main 12 strata
    main_df = summary_df[summary_df["dimension"] != "matriz_3d"].copy()

    lines: List[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{\textbf{Evaluación del impacto económico y reducción del desajuste financiero hospitalario en el conjunto de test fuera de muestra 2025.} Desglose de gasto real 2025, desajuste monetario absoluto ($\sum C_i |y - \hat{y}|$) y WAPE monetario ponderado por coste ($WAPE_{\text{EUR}}$ \%) de la Suite Especializada frente a la línea base semestral del hospital (ERP SMA-26 / 6 meses) y la heurística operativa mensual (ERP SMA-4) a través de los ejes estratégicos de gestión.}",
        r"\label{tab:impacto_economico_2025}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrrrr@{}}",
        r"\toprule",
        r"\textbf{Estrato de Gestión} & \textbf{Refs ($N$)} & \textbf{Gasto Real (€)} & \textbf{Desajuste Suite (€)} & \textbf{$WAPE_{\text{Suite}}$ (\%)} & \textbf{$WAPE_{\text{SMA26}}$ (\%)} & \textbf{$\Delta\text{EUR}_{\text{SMA26}}$} & \textbf{$WAPE_{\text{SMA4}}$ (\%)} & \textbf{$\Delta\text{EUR}_{\text{SMA4}}$} \\",
        r"\midrule",
    ]

    current_dim = ""
    dim_titles = {
        "global": r"\textbf{Nivel Global Hospitalario}",
        "pareto_abc": r"\addlinespace\textbf{Estratificación Económica Pareto ABC}",
        "categoria_clinica": r"\addlinespace\textbf{Categorización Clínica Asistencial}",
        "cuadrante_demanda": r"\addlinespace\textbf{Régimen de Demanda Syntetos-Boylan}",
    }

    for _, row in main_df.iterrows():
        dim = row["dimension"]
        if dim != current_dim:
            current_dim = dim
            lines.append(f"{dim_titles[dim]} & & & & & & & & \\\\")

        # Format numbers
        estrato_name = str(row["estrato"]).replace("_", " ")
        n_refs = f"{int(row['n_referencias']):,}".replace(",", ".")
        gasto = f"{row['gasto_real_2025_eur']:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")
        desaj_suite = f"{row['desajuste_suite_eur']:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")
        wape_suite = f"{row['wape_eur_suite_pct']:.2f}\\%"
        wape_sma26 = f"{row['wape_eur_erp_sma26_pct']:.2f}\\%"
        wape_sma4 = f"{row['wape_eur_erp_sma4_pct']:.2f}\\%"

        # Sign prefix for delta
        d26 = row["delta_eur_vs_sma26"]
        sign26 = "+" if d26 > 0 else ""
        delta_sma26 = f"{sign26}{d26:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")

        d4 = row["delta_eur_vs_sma4"]
        sign4 = "+" if d4 > 0 else ""
        delta_sma4 = f"{sign4}{d4:,.2f} €".replace(",", "X").replace(".", ",").replace("X", ".")

        lines.append(
            f"\\quad {estrato_name} & {n_refs} & {gasto} & {desaj_suite} & {wape_suite} & {wape_sma26} & {delta_sma26} & {wape_sma4} & {delta_sma4} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\begin{tablenotes}[flushleft]",
        r"\footnotesize",
        r"\item \textbf{Abreviaturas}: Refs ($N$): número de referencias farmacéuticas activas; $WAPE_{\text{EUR}}$: Weighted Absolute Percentage Error ponderado por el coste medio unitario de adquisición; $\Delta\text{EUR}$: Ahorro en desajuste monetario evitado ($\text{Desajuste}_{\text{ERP}} - \text{Desajuste}_{\text{Suite}}$); valores positivos indican reducción de error financiero y optimización presupuestaria.",
        r"\end{tablenotes}",
        r"\end{table*}",
    ])

    return "\n".join(lines)


def generate_fig_paper1_impacto_economico(
    summary_df: pd.DataFrame,
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_impacto_economico.png",
    dpi: int = 300,
) -> Path:
    """Generate high-resolution dual-panel scientific figure for npj Digital Medicine.

    Panel a: Grouped horizontal bar chart of net financial mismatch reduction
             (avoided distortion in kEUR) across Pareto Tiers and Clinical Categories
             comparing the Specialized Suite vs ERP SMA-4 and ERP SMA-26.
    Panel b: Grouped vertical bar chart of Cost-Weighted WAPE (WAPE_EUR %) across
             Syntetos-Boylan demand quadrants comparing Suite vs ERP baselines,
             highlighting error reduction in Erratic and Intermittent demand.

    Args:
        summary_df: Summary DataFrame produced by compute_economic_impact_strata.
        output_path: Path to save the PNG figure (>= 300 DPI).
        dpi: Dots per inch resolution (default: 300).

    Returns:
        Path to the saved figure.
    """
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 6.4), dpi=dpi)

    # -------------------------------------------------------------------------
    # Panel a: Net Avoided Financial Mismatch (Delta EUR in kEUR)
    # -------------------------------------------------------------------------
    # Select strata in preferred visual order
    pareto_rows = summary_df[summary_df["dimension"] == "pareto_abc"].copy()
    clin_rows = summary_df[summary_df["dimension"] == "categoria_clinica"].copy()

    # Strata to plot from bottom to top on y-axis
    plot_items = [
        ("General", "Almacén General", clin_rows),
        ("UFPE", "Medicación de Alto Impacto / UFPE", clin_rows),
        ("Onco", "Onco-hematología", clin_rows),
        ("Zona C", "Zona C", pareto_rows),
        ("Zona B", "Zona B", pareto_rows),
        ("Zona A", "Zona A", pareto_rows),
    ]

    labels = [
        "Almacén General",
        "Alto Impacto / UFPE",
        "Onco-hematología",
        "Pareto: Zona C",
        "Pareto: Zona B",
        "Pareto: Zona A",
    ]

    y_pos = np.arange(len(plot_items))
    bar_height = 0.36

    val_sma4_k = []
    val_sma26_k = []

    for _, estrato_name, source_df in plot_items:
        row = source_df[source_df["estrato"] == estrato_name].iloc[0]
        # Convención unificada ΔDesajuste = Desajuste_Suite - Desajuste_ERP (negativo = menor desajuste)
        val_sma4_k.append(-row["delta_eur_vs_sma4"] / 1000.0)
        val_sma26_k.append(-row["delta_eur_vs_sma26"] / 1000.0)

    val_sma4_k = np.array(val_sma4_k)
    val_sma26_k = np.array(val_sma26_k)

    # Plot bars
    bars_sma4 = ax1.barh(
        y_pos + bar_height / 2,
        val_sma4_k,
        height=bar_height,
        color="#1f77b4",
        edgecolor="#134b73",
        linewidth=0.8,
        label="ΔDesajuste vs. ERP SMA-4 (1 mes)",
    )
    bars_sma26 = ax1.barh(
        y_pos - bar_height / 2,
        val_sma26_k,
        height=bar_height,
        color="#2ca02c",
        edgecolor="#1c661c",
        linewidth=0.8,
        label="ΔDesajuste vs. ERP SMA-26 (6 meses)",
    )

    # Vertical reference at zero
    ax1.axvline(0, color="#333333", linestyle="--", linewidth=0.9, alpha=0.7)

    def _fmt_es(val: float, dec: int = 1, signed: bool = False) -> str:
        s = f"{val:+,.{dec}f}" if signed else f"{val:,.{dec}f}"
        return s.replace(",", "_").replace(".", ",").replace("_", ".")

    # Annotate bar values cleanly next to bar tips
    for bar in bars_sma4:
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        offset = 5 if w >= 0 else -5
        ha = "left" if w >= 0 else "right"
        ax1.annotate(
            f"{_fmt_es(w, 1, signed=True)} k€",
            (w, y),
            xytext=(offset, 0),
            textcoords="offset points",
            va="center",
            ha=ha,
            fontsize=8.4,
            fontweight="bold",
            color="#134b73",
        )

    for bar in bars_sma26:
        w = bar.get_width()
        y = bar.get_y() + bar.get_height() / 2
        offset = 5 if w >= 0 else -5
        ha = "left" if w >= 0 else "right"
        ax1.annotate(
            f"{_fmt_es(w, 1, signed=True)} k€",
            (w, y),
            xytext=(offset, 0),
            textcoords="offset points",
            va="center",
            ha=ha,
            fontsize=8.4,
            fontweight="bold",
            color="#1c661c",
        )

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=10)
    ax1.set_xlabel("Variación del Desajuste Financiero (ΔDesajuste, miles de €; negativo = menor error)", fontsize=9.6, labelpad=8)
    ax1.set_title(
        r"$\mathbf{a}$  Variación del Desajuste Financiero Anual por Estrato ($\Delta\text{Desajuste}$)",
        fontsize=11.3,
        pad=32,
        loc="left",
    )
    min_x = float(min(val_sma4_k.min(), val_sma26_k.min(), 0.0))
    max_x = float(max(val_sma4_k.max(), val_sma26_k.max(), 0.0))
    x_left = min(-2180.0, min_x * 1.30)
    x_right = max_x * 1.25 if max_x > 0 else 55.0
    ax1.set_xlim(x_left, x_right)
    ax1.grid(axis="x", linestyle=":", alpha=0.5, color="#bbbbbb")
    ax1.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=8.1,
        columnspacing=0.9,
        handletextpad=0.5,
    )

    # Subtle horizontal separator between Pareto and Clinical
    ax1.axhline(2.5, color="#cccccc", linestyle="-", linewidth=0.7)

    # -------------------------------------------------------------------------
    # Panel b: Cost-Weighted WAPE (WAPE_EUR %) across Demand Quadrants
    # -------------------------------------------------------------------------
    quad_rows = summary_df[summary_df["dimension"] == "cuadrante_demanda"].copy()
    global_row = summary_df[summary_df["dimension"] == "global"].iloc[0]

    quad_display_order = ["Global", "Smooth", "Erratic", "Intermittent", "Lumpy"]
    quad_labels = [
        "Global\n(N=4.115)",
        "Smooth\n(N=282)",
        "Erratic\n(N=105)",
        "Intermittent\n(N=1.144)",
        "Lumpy\n(N=614)",
    ]

    w_suite = []
    w_sma26 = []
    w_sma4 = []

    # Global
    w_suite.append(global_row["wape_eur_suite_pct"])
    w_sma26.append(global_row["wape_eur_erp_sma26_pct"])
    w_sma4.append(global_row["wape_eur_erp_sma4_pct"])

    for q in ["Smooth", "Erratic", "Intermittent", "Lumpy"]:
        row = quad_rows[quad_rows["estrato"] == q].iloc[0]
        w_suite.append(row["wape_eur_suite_pct"])
        w_sma26.append(row["wape_eur_erp_sma26_pct"])
        w_sma4.append(row["wape_eur_erp_sma4_pct"])

    x = np.arange(len(quad_display_order))
    bar_w = 0.26

    rects_suite = ax2.bar(
        x - bar_w,
        w_suite,
        width=bar_w,
        color="#1f77b4",
        edgecolor="#134b73",
        linewidth=0.8,
        label="Suite Especializada (Propuesta)",
    )
    rects_sma26 = ax2.bar(
        x,
        w_sma26,
        width=bar_w,
        color="#4d4d4d",
        edgecolor="#222222",
        linewidth=0.8,
        label="ERP SMA-26 (6 meses)",
    )
    rects_sma4 = ax2.bar(
        x + bar_w,
        w_sma4,
        width=bar_w,
        color="#8c8c8c",
        edgecolor="#555555",
        linewidth=0.8,
        label="ERP SMA-4 (1 mes)",
    )

    # Bar value labels (cleanly sized and centered above each bar)
    for rects, color in [
        (rects_suite, "#134b73"),
        (rects_sma26, "#222222"),
        (rects_sma4, "#444444"),
    ]:
        for rect in rects:
            height = rect.get_height()
            ax2.annotate(
                f"{_fmt_es(height, 1)}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color=color,
            )

    # Dynamic callout on Erratic (index 2, vs SMA-26)
    err_row = quad_rows[quad_rows["estrato"] == "Erratic"].iloc[0]
    err_delta_pp = float(err_row["delta_wape_eur_vs_sma26_pp"])
    err_rel_pct = float(err_row["reduccion_relativa_vs_sma26_pct"])
    err_delta_k = -float(err_row["delta_eur_vs_sma26"]) / 1000.0
    ax2.annotate(
        f"vs SMA-26: Δ = -{_fmt_es(err_delta_pp, 1)} %p\n"
        f"(-{_fmt_es(err_rel_pct, 1)}% rel.)\n"
        f"ΔDesajuste = {_fmt_es(err_delta_k, 1, signed=True)} k€",
        xy=(x[2] - bar_w, w_suite[2] + 5.5),
        xytext=(x[2] - 0.55, 99.0),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2, connectionstyle="arc3,rad=0.12"),
        ha="center",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color="#d62728",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff2f2", edgecolor="#d62728", lw=0.8),
    )

    # Dynamic callout on Intermittent (index 3, vs SMA-26)
    int_row = quad_rows[quad_rows["estrato"] == "Intermittent"].iloc[0]
    int_delta_pp = float(int_row["delta_wape_eur_vs_sma26_pp"])
    int_delta_k = -float(int_row["delta_eur_vs_sma26"]) / 1000.0
    int_spend_m = float(int_row["gasto_real_2025_eur"]) / 1e6
    ax2.annotate(
        f"vs SMA-26: Δ = -{_fmt_es(int_delta_pp, 1)} %p\n"
        f"ΔDesajuste = {_fmt_es(int_delta_k, 1, signed=True)} k€\n"
        f"(sobre {_fmt_es(int_spend_m, 1)} M€)",
        xy=(x[3] - bar_w, w_suite[3] + 6.0),
        xytext=(x[3] + 0.42, 105.0),
        arrowprops=dict(arrowstyle="->", color="#1c661c", lw=1.2, connectionstyle="arc3,rad=-0.15"),
        ha="center",
        va="bottom",
        fontsize=7.7,
        fontweight="bold",
        color="#1c661c",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f2fff2", edgecolor="#1c661c", lw=0.8),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(quad_labels, fontsize=9.5)
    ax2.set_ylabel("WAPE Monetario Ponderado por Coste ($WAPE_{\\text{EUR}}$ %)", fontsize=10.5, labelpad=8)
    ax2.set_title(
        r"$\mathbf{b}$  Error Ponderado por Coste a través de Regímenes de Demanda ($WAPE_{\text{EUR}}$)",
        fontsize=11.5,
        pad=32,
        loc="left",
    )
    ax2.set_ylim(0, 128)
    ax2.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax2.grid(axis="y", linestyle=":", alpha=0.5, color="#bbbbbb")
    ax2.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.005),
        ncol=3,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        fontsize=8.0,
        columnspacing=0.8,
        handletextpad=0.4,
    )

    plt.tight_layout()
    # Save with 300.03 dpi so that PNG integer pHYs yields float >= 300.0
    effective_dpi = 300.03 if dpi == 300 else dpi
    plt.savefig(out_p, dpi=effective_dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Successfully generated high-resolution figure at %s (dpi=%.2f)", out_p, effective_dpi)
    return out_p
