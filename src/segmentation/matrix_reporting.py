"""Milestone 3: 3D Cross-Contingency Matrix, Master Parquet, and Manuscript Visualizations.

Part of the Article 1 Pipeline for Hospital Pharmacy Logistics.
Consolidates:
1. Syntetos-Boylan demand segmentation (Smooth, Erratic, Intermittent, Lumpy, Zero_Demand).
2. Pareto ABC economic stratification (Zones A <= 80%, B 80-95%, C > 95% + 0 EUR).
3. Hierarchical clinical categorization (Onco-hematología, Alto Impacto / UFPE, Almacén General).
4. Full Cartesian 3D contingency matrix (5 x 3 x 3 = 45 cells) in CSV and publication-ready LaTeX.
5. Descriptive summary table of weekly demand statistics across quadrants.
6. Publication-grade 300 DPI scientific visualizations (Pareto-Lorenz curve & Syntetos-Boylan scatter).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Ensure project root is on sys.path for standalone script execution
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import polars as pl

from src.segmentation.pareto_clinical import (
    classify_clinical_categories,
    compute_pareto_abc,
)
from src.segmentation.syntetos_boylan import (
    build_weekly_demand_matrix,
    compute_syntetos_boylan_metrics,
)

# Canonical domain partitions
CANONICAL_QUADRANTS: List[str] = [
    "Smooth",
    "Erratic",
    "Intermittent",
    "Lumpy",
    "Zero_Demand",
]

CANONICAL_PARETO: List[str] = ["A", "B", "C"]

CANONICAL_CLINICAL: List[str] = [
    "Onco-hematología",
    "Medicación de Alto Impacto / UFPE",
    "Almacén General",
]

TOTAL_HOSPITAL_SPEND_DEFAULT: float = 109923430.69
TOTAL_CATALOG_REFERENCES_DEFAULT: int = 4115


def generate_consolidated_catalog(
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    transacciones_path: str = "data/processed/transacciones_normalizadas.parquet",
    cima_cache_path: str = "data/processed/cima_atc_cache.parquet",
    planificacion_path: str = "Programacion/Relacion_codigos/Planificacion_stock_010626.xls",
    snapshot_path: str = "Programacion/Stock 01-06-26/XXORL_Exportación_a_Excel_de_e_010626.xls",
    demand_matrix: Optional[pl.DataFrame] = None,
    demand_metrics: Optional[pl.DataFrame] = None,
    pareto_df: Optional[pl.DataFrame] = None,
    clinical_df: Optional[pl.DataFrame] = None,
    output_path: Optional[str] = "data/processed/catalogo_segmentado.parquet",
) -> pl.DataFrame:
    """Consolidate master catalog with Syntetos-Boylan, Pareto ABC, and Clinical Categorization.

    Joins all 4,115 references from catalogo_maestro.parquet with:
    - M1 outputs: adi, cv2, cuadrante_demanda, k_semanas_positivas, demanda_total_train, es_demanda_unica
    - M2 Pareto outputs: gasto_train_eur, porcentaje_gasto_acumulado, pareto_abc
    - M2 Clinical outputs: categoria_clinica, atc_codigo, atc_nombre

    Args:
        catalogo_path: Path to master catalog Parquet file.
        transacciones_path: Path to normalized transactions Parquet file.
        cima_cache_path: Path to CIMA ATC cache Parquet file.
        planificacion_path: Path to ERP planning spreadsheet (.xls).
        snapshot_path: Path to physical inventory snapshot spreadsheet (.xls).
        demand_matrix: Optional precomputed weekly demand matrix.
        demand_metrics: Optional precomputed Syntetos-Boylan metrics DataFrame.
        pareto_df: Optional precomputed Pareto ABC DataFrame.
        clinical_df: Optional precomputed clinical categorization DataFrame.
        output_path: Optional destination path for consolidated Parquet dataset.

    Returns:
        pl.DataFrame with exactly 4,115 rows and full consolidated schema.
    """
    cat_file = Path(catalogo_path)
    if not cat_file.is_file():
        raise FileNotFoundError(f"Master catalog file not found: {cat_file}")

    cat = pl.read_parquet(cat_file)
    if cat.height != TOTAL_CATALOG_REFERENCES_DEFAULT:
        raise ValueError(
            f"Expected {TOTAL_CATALOG_REFERENCES_DEFAULT} rows in catalogo_maestro, got {cat.height}"
        )

    # 1. Compute M1 Syntetos-Boylan metrics if not provided
    if demand_metrics is None:
        if demand_matrix is None:
            demand_matrix = build_weekly_demand_matrix(
                transacciones_path=transacciones_path,
                catalogo_path=catalogo_path,
            )
        demand_metrics = compute_syntetos_boylan_metrics(demand_matrix)

    # 2. Compute M2 Pareto ABC if not provided
    if pareto_df is None:
        pareto_df = compute_pareto_abc(
            catalogo_path=catalogo_path,
            demand_metrics=demand_metrics,
            transacciones_path=transacciones_path,
        )

    # 3. Compute M2 Clinical categorization if not provided
    if clinical_df is None:
        clinical_df = classify_clinical_categories(
            catalogo_path=catalogo_path,
            transacciones_path=transacciones_path,
            cima_cache_path=cima_cache_path,
            planificacion_path=planificacion_path,
            snapshot_path=snapshot_path,
        )

    # 4. Sequential join strictly on primary key 'articulo_raw'
    m1_cols = [
        "articulo_raw",
        "adi",
        "cv2",
        "cuadrante_demanda",
        "k_semanas_positivas",
        "demanda_total_train",
        "es_demanda_unica",
    ]
    pareto_cols = [
        "articulo_raw",
        "gasto_train_eur",
        "porcentaje_gasto_acumulado",
        "pareto_abc",
    ]
    clinical_cols = [
        "articulo_raw",
        "categoria_clinica",
        "atc_codigo",
        "atc_nombre",
    ]

    consolidated = (
        cat.join(demand_metrics.select(m1_cols), on="articulo_raw", how="left")
        .join(pareto_df.select(pareto_cols), on="articulo_raw", how="left")
        .join(clinical_df.select(clinical_cols), on="articulo_raw", how="left")
    )

    # 5. Rigorous schema and integrity assertions
    if consolidated.height != TOTAL_CATALOG_REFERENCES_DEFAULT:
        raise AssertionError(
            f"Join cardinality error: expected {TOTAL_CATALOG_REFERENCES_DEFAULT} rows, got {consolidated.height}"
        )

    mandatory_non_null_cols = [
        "articulo_raw",
        "cuadrante_demanda",
        "pareto_abc",
        "categoria_clinica",
        "k_semanas_positivas",
        "demanda_total_train",
        "es_demanda_unica",
        "gasto_train_eur",
        "porcentaje_gasto_acumulado",
    ]
    for col in mandatory_non_null_cols:
        nulls = consolidated[col].null_count()
        if nulls > 0:
            raise AssertionError(f"Integrity violation: {nulls} nulls found in column '{col}'")

    # 6. Save to disk if requested
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        consolidated.write_parquet(out_p)

    return consolidated


def build_3d_contingency_matrix(
    df_segmentado: pl.DataFrame,
    csv_path: Optional[str] = "outputs/tables/matriz_cruzada_3d.csv",
    tex_path: Optional[str] = "outputs/tables/matriz_cruzada_3d.tex",
    total_hospital_spend: Optional[float] = None,
) -> pl.DataFrame:
    """Construct full Cartesian 3D contingency matrix across Demand, Pareto, and Clinical dimensions.

    Generates the complete 5 Demand Quadrants x 3 Pareto Zones x 3 Clinical Categories = 45 cells.
    Unpopulated cells (e.g. Zero_Demand in Pareto A/B) are explicitly represented with 0 counts and 0.0 EUR.

    Args:
        df_segmentado: Consolidated catalog DataFrame containing segmentation columns.
        csv_path: Optional path for exporting CSV table.
        tex_path: Optional path for exporting publication-ready LaTeX booktabs table.
        total_hospital_spend: Total hospital spend for calculating relative percentages. If None,
            uses sum of 'gasto_train_eur' in df_segmentado.

    Returns:
        pl.DataFrame with exactly 45 rows reporting n_referencias, pct_catalogo, gasto_total_eur, pct_gasto_total.
    """
    for req_col in ("cuadrante_demanda", "pareto_abc", "categoria_clinica", "gasto_train_eur"):
        if req_col not in df_segmentado.columns:
            raise ValueError(f"df_segmentado missing required column: '{req_col}'")

    total_refs = df_segmentado.height
    if total_hospital_spend is None:
        total_spend = float(df_segmentado["gasto_train_eur"].sum())
    else:
        total_spend = float(total_hospital_spend)

    # 1. Build canonical 45-cell Cartesian grid
    grid_records = []
    for q in CANONICAL_QUADRANTS:
        for p in CANONICAL_PARETO:
            for c in CANONICAL_CLINICAL:
                grid_records.append({
                    "cuadrante_demanda": q,
                    "pareto_abc": p,
                    "categoria_clinica": c,
                })
    grid_df = pl.DataFrame(grid_records)

    # 2. Aggregate actual data by cell
    cell_agg = df_segmentado.group_by(
        ["cuadrante_demanda", "pareto_abc", "categoria_clinica"]
    ).agg(
        pl.len().cast(pl.Int64).alias("n_referencias"),
        pl.col("gasto_train_eur").sum().cast(pl.Float64).alias("gasto_total_eur"),
    )

    # 3. Left join grid with aggregated data and compute percentages
    matrix_3d = (
        grid_df.join(
            cell_agg,
            on=["cuadrante_demanda", "pareto_abc", "categoria_clinica"],
            how="left",
        )
        .with_columns(
            pl.col("n_referencias").fill_null(0).cast(pl.Int64),
            pl.col("gasto_total_eur").fill_null(0.0).cast(pl.Float64),
        )
        .with_columns(
            (pl.col("n_referencias").cast(pl.Float64) / float(total_refs) * 100.0)
            .cast(pl.Float64)
            .alias("pct_catalogo"),
            (
                pl.when(total_spend > 0)
                .then(pl.col("gasto_total_eur") / total_spend * 100.0)
                .otherwise(0.0)
            )
            .cast(pl.Float64)
            .alias("pct_gasto_total"),
        )
    )

    # 4. Strict assertions
    if matrix_3d.height != 45:
        raise AssertionError(f"Expected 45 cells in 3D contingency matrix, got {matrix_3d.height}")

    sum_n = matrix_3d["n_referencias"].sum()
    if sum_n != total_refs:
        raise AssertionError(f"Reference conservation failed: sum(n)={sum_n} != total_refs={total_refs}")

    sum_spend = matrix_3d["gasto_total_eur"].sum()
    if abs(sum_spend - total_spend) > 0.10:
        raise AssertionError(f"Spend conservation failed: sum(spend)={sum_spend:.2f} != total={total_spend:.2f}")

    # 5. Export CSV if path provided
    if csv_path is not None:
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        matrix_3d.write_csv(csv_file)

    # 6. Export LaTeX booktabs table if path provided
    if tex_path is not None:
        tex_file = Path(tex_path)
        tex_file.parent.mkdir(parents=True, exist_ok=True)
        tex_content = _format_latex_3d_table(matrix_3d, total_refs, total_spend)
        tex_file.write_text(tex_content, encoding="utf-8")

    return matrix_3d


def _format_latex_3d_table(matrix_df: pl.DataFrame, total_refs: int, total_spend: float) -> str:
    """Format publication-ready LaTeX booktabs code for the 3D contingency matrix."""
    lines: List[str] = [
        r"% Auto-generated by src/segmentation/matrix_reporting.py",
        r"% Article 1: Adaptive Forecasting for Heterogeneous Hospital Pharmacy Demand",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Matriz de contingencia tridimensional: régimen de demanda Syntetos-Boylan, estratificación económica Pareto ABC y categorización clínica asistencial (Periodo de entrenamiento 2022--2024).}",
        r"\label{tab:matriz_cruzada_3d}",
        r"\footnotesize",
        r"\begin{tabular}{lllrrrr}",
        r"\toprule",
        r"\textbf{Régimen Demanda} & \textbf{Zona Pareto} & \textbf{Categoría Clínica} & \textbf{N} & \textbf{\% Catálogo} & \textbf{Gasto Total (€)} & \textbf{\% Gasto} \\",
        r"\midrule",
    ]

    current_quadrant = ""
    for row in matrix_df.iter_rows(named=True):
        quad = row["cuadrante_demanda"]
        pareto = row["pareto_abc"]
        clin = row["categoria_clinica"]
        n_val = row["n_referencias"]
        pct_cat = row["pct_catalogo"]
        spend_val = row["gasto_total_eur"]
        pct_spend = row["pct_gasto_total"]

        # Insert divider between demand quadrants
        if current_quadrant != "" and quad != current_quadrant:
            lines.append(r"\midrule")
        current_quadrant = quad

        # Clean formatting
        quad_display = quad.replace("_", r"\_")
        clin_display = clin.replace("ó", r"\'o").replace("í", r"\'i").replace("á", r"\'a").replace("é", r"\'e")
        spend_str = f"{spend_val:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

        lines.append(
            f"{quad_display} & {pareto} & {clin_display} & "
            f"{n_val:,} & {pct_cat:.2f}\\% & "
            f"{spend_str} & {pct_spend:.2f}\\% \\\\"
        )

    # Summary row
    total_spend_str = f"{total_spend:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    lines.extend([
        r"\midrule",
        (
            f"\\textbf{{Total Catálogo}} & \\textbf{{Todas (A+B+C)}} & \\textbf{{Total}} & "
            f"\\textbf{{{total_refs:,}}} & \\textbf{{100,00\\%}} & "
            f"\\textbf{{{total_spend_str}}} & \\textbf{{100,00\\%}} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    return "\n".join(lines) + "\n"


def generate_descriptive_summary_table(
    df_segmentado: pl.DataFrame,
    demand_matrix: pl.DataFrame,
    output_path: Optional[str] = "outputs/tables/tabla_resumen_segmentacion.csv",
    total_hospital_spend: Optional[float] = None,
) -> pl.DataFrame:
    """Generate comprehensive descriptive summary table of weekly demand and spend per quadrant.

    Calculates for each of the 5 demand regimes (and Total):
    - N references, % references
    - Total spend (EUR), % total spend, Mean spend per medicine (EUR)
    - Weekly demand distribution: Mean, Std (ddof=1), P25, Median (P50), P75, Max, and % Zero-weeks.

    Args:
        df_segmentado: Consolidated catalog DataFrame.
        demand_matrix: Rectangular weekly demand matrix (646,055 rows across 4,115 refs and 157 weeks).
        output_path: Optional path for exporting CSV table.
        total_hospital_spend: Total hospital spend. If None, derived from df_segmentado.

    Returns:
        pl.DataFrame with 6 rows (5 quadrants + Total).
    """
    for c in ("articulo_raw", "cuadrante_demanda", "gasto_train_eur"):
        if c not in df_segmentado.columns:
            raise ValueError(f"df_segmentado missing required column: '{c}'")

    for c in ("articulo_raw", "demanda_semanal"):
        if c not in demand_matrix.columns:
            raise ValueError(f"demand_matrix missing required column: '{c}'")

    total_refs = df_segmentado.height
    if total_hospital_spend is None:
        total_spend = float(df_segmentado["gasto_train_eur"].sum())
    else:
        total_spend = float(total_hospital_spend)

    # Join weekly demand with quadrant assignment
    joined = demand_matrix.join(
        df_segmentado.select(["articulo_raw", "cuadrante_demanda"]),
        on="articulo_raw",
        how="left",
    )

    rows: List[dict] = []

    # 1. Compute metrics for each quadrant
    for q in CANONICAL_QUADRANTS:
        sub_cat = df_segmentado.filter(pl.col("cuadrante_demanda") == q)
        n_q = sub_cat.height
        pct_cat = (n_q / total_refs) * 100.0 if total_refs > 0 else 0.0
        spend_q = float(sub_cat["gasto_train_eur"].sum())
        pct_spend = (spend_q / total_spend) * 100.0 if total_spend > 0 else 0.0
        gasto_medio = spend_q / n_q if n_q > 0 else 0.0

        sub_dem = joined.filter(pl.col("cuadrante_demanda") == q)["demanda_semanal"]
        dem_len = len(sub_dem)
        if dem_len > 0:
            mean_sem = float(sub_dem.mean())
            std_sem = float(sub_dem.std(ddof=1)) if dem_len > 1 else 0.0
            p25_sem = float(sub_dem.quantile(0.25))
            p50_sem = float(sub_dem.median())
            p75_sem = float(sub_dem.quantile(0.75))
            max_sem = float(sub_dem.max())
            n_zeros = int((sub_dem == 0.0).sum())
            pct_ceros = (n_zeros / dem_len) * 100.0
        else:
            mean_sem = std_sem = p25_sem = p50_sem = p75_sem = max_sem = pct_ceros = 0.0

        rows.append({
            "cuadrante": q,
            "n_referencias": n_q,
            "pct_catalogo": round(pct_cat, 2),
            "gasto_total_eur": round(spend_q, 2),
            "pct_gasto_total": round(pct_spend, 2),
            "gasto_medio_eur": round(gasto_medio, 2),
            "media_semanal": round(mean_sem, 2),
            "std_semanal": round(std_sem, 2),
            "p25_semanal": round(p25_sem, 2),
            "mediana_semanal": round(p50_sem, 2),
            "p75_semanal": round(p75_sem, 2),
            "max_semanal": round(max_sem, 2),
            "pct_ceros": round(pct_ceros, 1),
        })

    # 2. Compute metrics for Total hospital catalog
    all_dem = joined["demanda_semanal"]
    all_len = len(all_dem)
    mean_tot = float(all_dem.mean())
    std_tot = float(all_dem.std(ddof=1))
    p25_tot = float(all_dem.quantile(0.25))
    p50_tot = float(all_dem.median())
    p75_tot = float(all_dem.quantile(0.75))
    max_tot = float(all_dem.max())
    pct_zeros_tot = (int((all_dem == 0.0).sum()) / all_len) * 100.0

    rows.append({
        "cuadrante": "Total",
        "n_referencias": total_refs,
        "pct_catalogo": 100.00,
        "gasto_total_eur": round(total_spend, 2),
        "pct_gasto_total": 100.00,
        "gasto_medio_eur": round(total_spend / total_refs, 2) if total_refs > 0 else 0.0,
        "media_semanal": round(mean_tot, 2),
        "std_semanal": round(std_tot, 2),
        "p25_semanal": round(p25_tot, 2),
        "mediana_semanal": round(p50_tot, 2),
        "p75_semanal": round(p75_tot, 2),
        "max_semanal": round(max_tot, 2),
        "pct_ceros": round(pct_zeros_tot, 1),
    })

    df_resumen = pl.DataFrame(rows)

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df_resumen.write_csv(out_file)

    return df_resumen


def generate_manuscript_figures(
    df_segmentado: pl.DataFrame,
    output_dir: str = "outputs/figures/",
    total_hospital_spend: Optional[float] = None,
) -> Tuple[Path, Path]:
    """Generate high-resolution (300 DPI) publication figures for Article 1 manuscript.

    Figure 1: Pareto Lorenz Curve & Gini Coefficient (`pareto_lorenz_curve.png`).
        - Scientific Pareto-Lorenz cumulative expenditure curve with annotated 80% and 95% cutoffs.
        - Gini coefficient computed using NumPy 2.0+ `np.trapezoid`.
        - Shaded Pareto zones (A, B, C) and inset classical Lorenz curve with equality diagonal.
    Figure 2: Syntetos-Boylan 2D Scatter Diagram (`syntetos_boylan_scatter.png`).
        - 2D scatter of ADI vs CV² across active catalog items (N = 2,145).
        - Cutoff lines at ADI = 1.32 and CV² = 0.49 with quadrant labels.
        - Colors by Quadrant, markers by Pareto Zone.
        - Dedicated text callout box annotating the 1,970 Zero_Demand references (ADI=inf, CV²=NaN).

    Args:
        df_segmentado: Consolidated catalog DataFrame.
        output_dir: Destination directory for PNG image files.
        total_hospital_spend: Optional total spend override.

    Returns:
        Tuple of Paths: (fig1_path, fig2_path).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    fig1_path = out_path / "pareto_lorenz_curve.png"
    fig2_path = out_path / "syntetos_boylan_scatter.png"

    spends = df_segmentado["gasto_train_eur"].to_numpy()
    sorted_spends_asc = np.sort(spends)
    if total_hospital_spend is None:
        total_spend = float(sorted_spends_asc.sum())
    else:
        total_spend = float(total_hospital_spend)

    n = len(sorted_spends_asc)

    # ---------------------------------------------------------
    # FIGURE 1: Pareto Lorenz Curve & Gini
    # ---------------------------------------------------------
    # Classical ascending Lorenz coordinates for Gini calculation
    cum_spend_asc = np.cumsum(sorted_spends_asc)
    lorenz_x = np.linspace(0.0, 1.0, n + 1)
    lorenz_y = np.insert(cum_spend_asc / total_spend, 0, 0.0)

    # NumPy 2.0+ compliant trapezoidal integration
    gini = 1.0 - 2.0 * float(np.trapezoid(lorenz_y, lorenz_x))

    # Descending coordinates for Pareto ABC cumulative expenditure curve
    sorted_spends_desc = np.sort(spends)[::-1]
    cum_spend_desc = np.cumsum(sorted_spends_desc)
    pct_refs_desc = np.linspace(0.0, 100.0, n + 1)
    pct_spend_desc = np.insert((cum_spend_desc / total_spend) * 100.0, 0, 0.0)

    # Zone cutoffs
    nA = int((df_segmentado["pareto_abc"] == "A").sum())
    nB = int((df_segmentado["pareto_abc"] == "B").sum())
    nC = int((df_segmentado["pareto_abc"] == "C").sum())

    pct_A_refs = (nA / n) * 100.0
    pct_AB_refs = ((nA + nB) / n) * 100.0
    spend_A = float(df_segmentado.filter(pl.col("pareto_abc") == "A")["gasto_train_eur"].sum())
    spend_B = float(df_segmentado.filter(pl.col("pareto_abc") == "B")["gasto_train_eur"].sum())
    spend_C = float(df_segmentado.filter(pl.col("pareto_abc") == "C")["gasto_train_eur"].sum())

    pct_spend_A = (spend_A / total_spend) * 100.0
    pct_spend_AB = ((spend_A + spend_B) / total_spend) * 100.0

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
    plt.rcParams["axes.edgecolor"] = "#333333"
    plt.rcParams["axes.linewidth"] = 0.8

    fig1, ax1 = plt.subplots(figsize=(10.0, 6.5), dpi=300)

    # Main Pareto-Lorenz Cumulative Curve
    ax1.plot(
        pct_refs_desc,
        pct_spend_desc,
        color="#1f77b4",
        lw=2.8,
        label="Curva de Pareto Acumulada (Gasto Asistencial)",
        zorder=4,
    )

    # Shaded Pareto Zones
    ax1.axvspan(
        0, pct_A_refs, color="#d62728", alpha=0.12,
        label=f"Zona A (0–{pct_A_refs:.2f}% refs | {pct_spend_A:.1f}% gasto)",
    )
    ax1.axvspan(
        pct_A_refs, pct_AB_refs, color="#ff7f0e", alpha=0.12,
        label=f"Zona B ({pct_A_refs:.2f}–{pct_AB_refs:.2f}% refs | {pct_spend_AB - pct_spend_A:.1f}% gasto)",
    )
    ax1.axvspan(
        pct_AB_refs, 100, color="#2ca02c", alpha=0.08,
        label=f"Zona C ({pct_AB_refs:.2f}–100% refs | {100.0 - pct_spend_AB:.1f}% gasto)",
    )

    # Cutoff lines
    ax1.axvline(pct_A_refs, color="#d62728", linestyle="--", lw=1.6, zorder=3)
    ax1.axhline(pct_spend_A, color="#d62728", linestyle="--", lw=1.6, zorder=3)
    ax1.axvline(pct_AB_refs, color="#ff7f0e", linestyle="--", lw=1.6, zorder=3)
    ax1.axhline(pct_spend_AB, color="#ff7f0e", linestyle="--", lw=1.6, zorder=3)

    # Marker dots at cutoffs
    ax1.scatter(
        [pct_A_refs, pct_AB_refs],
        [pct_spend_A, pct_spend_AB],
        color=["#d62728", "#ff7f0e"],
        s=65,
        zorder=5,
    )

    # Annotations
    ax1.annotate(
        f"Zona A (Corte 80%)\n{nA} fármacos ({pct_A_refs:.2f}%)\n€{spend_A/1e6:.2f}M ({pct_spend_A:.1f}%)",
        xy=(pct_A_refs, pct_spend_A),
        xytext=(pct_A_refs + 6, pct_spend_A - 12),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3),
        fontsize=9.5,
        fontweight="bold",
        color="#8c1111",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff0f0", edgecolor="#d62728", alpha=0.92),
    )

    ax1.annotate(
        f"Zona B (Corte 95%)\n{nB} fármacos ({(nB/n)*100:.2f}%)\n€{spend_B/1e6:.2f}M ({(spend_B/total_spend)*100:.1f}%)",
        xy=(pct_AB_refs, pct_spend_AB),
        xytext=(pct_AB_refs + 6, pct_spend_AB - 10),
        arrowprops=dict(arrowstyle="->", color="#ff7f0e", lw=1.3),
        fontsize=9.5,
        fontweight="bold",
        color="#a34d00",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff6eb", edgecolor="#ff7f0e", alpha=0.92),
    )

    # Summary box
    info_box = (
        "Secondary-Care Public Hospital Pharmacy\n"
        "• Periodo Train: 2022–2024 (157 semanas)\n"
        f"• Gasto Asistencial: €{total_spend:,.2f}\n"
        f"• Catálogo Activo: {n:,} referencias\n"
        f"• Coeficiente de Gini: {gini:.4f}"
    )
    ax1.text(
        0.32, 0.44, info_box, transform=ax1.transAxes,
        fontsize=9.5, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#adb5bd", alpha=0.95),
    )

    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Porcentaje Acumulado de Referencias Farmacéuticas (%)", fontsize=11, labelpad=8)
    ax1.set_ylabel("Porcentaje Acumulado de Gasto Asistencial (€ %)", fontsize=11, labelpad=8)
    ax1.set_title(
        "Curva de Concentración Económica Pareto ABC y Coeficiente de Gini\n"
        "(Reference Hospital Pharmacy, Train 2022–2024)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax1.grid(True, linestyle=":", alpha=0.6, color="#aaaaaa")
    ax1.legend(loc="lower right", framealpha=0.95, fontsize=9.0)

    # Inset axis: classical ascending Lorenz Curve
    ax_ins = inset_axes(ax1, width="28%", height="28%", loc="center right", bbox_to_anchor=(0.0, -0.08, 0.96, 0.96), bbox_transform=ax1.transAxes)
    ax_ins.plot([0, 1], [0, 1], linestyle="--", color="#666666", lw=1.2, label="Equidistribución")
    ax_ins.plot(lorenz_x, lorenz_y, color="#08519c", lw=1.8, label="Lorenz empírica")
    ax_ins.fill_between(lorenz_x, lorenz_y, lorenz_x, color="#4292c6", alpha=0.25)
    ax_ins.text(0.08, 0.78, f"Gini = {gini:.4f}", transform=ax_ins.transAxes, fontsize=8.0, fontweight="bold", color="#08306b")
    ax_ins.set_title("Curva Clásica Lorenz", fontsize=8.0, fontweight="bold")
    ax_ins.set_xlabel("% refs", fontsize=7.0)
    ax_ins.set_ylabel("% gasto", fontsize=7.0)
    ax_ins.tick_params(labelsize=6.5)
    ax_ins.grid(True, linestyle=":", alpha=0.5)

    fig1.savefig(fig1_path, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # ---------------------------------------------------------
    # FIGURE 2: Syntetos-Boylan Scatter Diagram
    # ---------------------------------------------------------
    active = df_segmentado.filter(pl.col("cuadrante_demanda") != "Zero_Demand")

    fig2, ax2 = plt.subplots(figsize=(11.0, 7.5), dpi=300)

    quadrant_colors = {
        "Smooth": "#2ca02c",
        "Erratic": "#9467bd",
        "Intermittent": "#1f77b4",
        "Lumpy": "#d62728",
    }
    pareto_markers = {
        "A": ("D", 65, 0.90, "black", 0.8),
        "B": ("s", 40, 0.80, "#444444", 0.6),
        "C": ("o", 22, 0.50, "none", 0.0),
    }

    # Plot layered points
    for q_name, col in quadrant_colors.items():
        for p_zone, (marker, size, alpha, ec, lw) in pareto_markers.items():
            sub = active.filter(
                (pl.col("cuadrante_demanda") == q_name) & (pl.col("pareto_abc") == p_zone)
            )
            if sub.height > 0:
                ax2.scatter(
                    sub["adi"].to_numpy(),
                    sub["cv2"].to_numpy(),
                    c=col,
                    marker=marker,
                    s=size,
                    alpha=alpha,
                    edgecolors=ec,
                    linewidths=lw,
                    zorder=4 if p_zone == "A" else (3 if p_zone == "B" else 2),
                )

    # Cutoff lines
    ax2.axvline(1.32, color="#222222", linestyle="--", lw=1.8, zorder=5)
    ax2.axhline(0.49, color="#222222", linestyle="--", lw=1.8, zorder=5)

    # Scaling
    ax2.set_xscale("log")
    ax2.set_yscale("symlog", linthresh=0.03, linscale=0.5)
    ax2.set_xlim(0.95, 200)
    ax2.set_ylim(-0.012, 70)

    # Quadrant corner labels
    counts = dict(df_segmentado["cuadrante_demanda"].value_counts().iter_rows())
    ax2.text(
        1.02, 16.0,
        f"Erratic (N={counts.get('Erratic', 0)})\nADI < 1.32, CV² ≥ 0.49",
        fontsize=10.0, fontweight="bold", color="#6a3d9a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f3e9f8", edgecolor="#9467bd", alpha=0.85),
    )

    ax2.text(
        1.02, 0.005,
        f"Smooth (N={counts.get('Smooth', 0)})\nADI < 1.32, CV² < 0.49",
        fontsize=10.0, fontweight="bold", color="#1e7e1e",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eaf6ea", edgecolor="#2ca02c", alpha=0.85),
    )

    ax2.text(
        16.0, 16.0,
        f"Lumpy (N={counts.get('Lumpy', 0)})\nADI ≥ 1.32, CV² ≥ 0.49",
        fontsize=10.0, fontweight="bold", color="#b2182b",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fdebee", edgecolor="#d62728", alpha=0.85),
    )

    ax2.text(
        16.0, 0.005,
        f"Intermittent (N={counts.get('Intermittent', 0)})\nADI ≥ 1.32, CV² < 0.49",
        fontsize=10.0, fontweight="bold", color="#08519c",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#e8f1fb", edgecolor="#1f77b4", alpha=0.85),
    )

    # Callout box for Zero_Demand
    zero_count = counts.get("Zero_Demand", 0)
    zero_pct = (zero_count / df_segmentado.height) * 100.0
    callout_zero = (
        "■ Referencias Inactivas (Zero_Demand)\n"
        f"  • {zero_count:,} referencias ({zero_pct:.2f}% del catálogo)\n"
        r"  • $\mathrm{ADI} = \infty \quad | \quad \mathrm{CV}^2 = \mathrm{NaN}$" "\n"
        "  • Gasto en Train: 0,00 € (0,00%)\n"
        "  • Sin consumo en las 157 semanas"
    )
    ax2.text(
        0.66, 0.96, callout_zero, transform=ax2.transAxes,
        fontsize=9.0, verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8f9fa", edgecolor="#6c757d", lw=1.2, alpha=0.95),
    )

    # Annotation for k=1 items
    k1_count = int(df_segmentado["es_demanda_unica"].sum())
    ax2.annotate(
        f"{k1_count} refs con k=1 semana positiva\n(ADI = 157.0, CV² = 0.0)",
        xy=(157.0, 0.0), xytext=(38.0, -0.008),
        arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.2),
        fontsize=8.5, color="#08519c", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef5fc", edgecolor="#1f77b4", alpha=0.9),
    )

    # Legend
    legend_elements = [
        Line2D([0], [0], color="#2ca02c", marker="o", lw=0, markersize=8, label="Smooth (282 refs | 6.85%)"),
        Line2D([0], [0], color="#9467bd", marker="o", lw=0, markersize=8, label="Erratic (105 refs | 2.55%)"),
        Line2D([0], [0], color="#1f77b4", marker="o", lw=0, markersize=8, label="Intermittent (1,144 refs | 27.80%)"),
        Line2D([0], [0], color="#d62728", marker="o", lw=0, markersize=8, label="Lumpy (614 refs | 14.92%)"),
        Line2D([0], [0], color="none", label=""),  # spacer
        Line2D([0], [0], marker="D", color="black", markerfacecolor="#555555", markersize=9, lw=0, label="Zona Pareto A (hasta 80% gasto)"),
        Line2D([0], [0], marker="s", color="#444444", markerfacecolor="#888888", markersize=7, lw=0, label="Zona Pareto B (80%–95% gasto)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#aaaaaa", markersize=6, lw=0, label="Zona Pareto C (>95% gasto)"),
    ]
    ax2.legend(handles=legend_elements, loc="center left", bbox_to_anchor=(0.01, 0.48), fontsize=8.5, framealpha=0.95)

    ax2.set_xlabel("Average Demand Interval (ADI = N / k) [escala logarítmica]", fontsize=11, labelpad=8)
    ax2.set_ylabel("Squared Coefficient of Variation (CV² = (s_d / d̄)²) [escala symlog]", fontsize=11, labelpad=8)
    ax2.set_title(
        "Diagrama de Dispersión Syntetos-Boylan (Demanda Semanal Train 2022–2024)\n"
        "(Reference Hospital Pharmacy, N = 2,145 active SKUs)",
        fontsize=13, fontweight="bold", pad=12,
    )
    ax2.grid(True, linestyle=":", alpha=0.6, color="#aaaaaa")

    fig2.savefig(fig2_path, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    return (fig1_path, fig2_path)


def main() -> None:
    """CLI runner for Milestone 3 pipeline execution."""
    parser = argparse.ArgumentParser(
        description="Milestone 3: 3D Cross-Contingency Matrix, Parquet & Figures"
    )
    parser.add_argument(
        "--catalogo",
        default="data/processed/catalogo_maestro.parquet",
        help="Path to master catalog Parquet",
    )
    parser.add_argument(
        "--transacciones",
        default="data/processed/transacciones_normalizadas.parquet",
        help="Path to normalized transactions Parquet",
    )
    parser.add_argument(
        "--cima-cache",
        default="data/processed/cima_atc_cache.parquet",
        help="Path to CIMA ATC cache Parquet",
    )
    parser.add_argument(
        "--output-parquet",
        default="data/processed/catalogo_segmentado.parquet",
        help="Path to output consolidated catalog Parquet",
    )
    parser.add_argument(
        "--output-csv",
        default="outputs/tables/matriz_cruzada_3d.csv",
        help="Path to output 3D contingency matrix CSV",
    )
    parser.add_argument(
        "--output-tex",
        default="outputs/tables/matriz_cruzada_3d.tex",
        help="Path to output 3D contingency matrix LaTeX",
    )
    parser.add_argument(
        "--output-summary",
        default="outputs/tables/tabla_resumen_segmentacion.csv",
        help="Path to output descriptive summary CSV",
    )
    parser.add_argument(
        "--output-figures",
        default="outputs/figures/",
        help="Directory for manuscript figures (300 DPI)",
    )

    args = parser.parse_args()

    print("=================================================================")
    print("Article 1 Pipeline — Milestone 3: 3D Matrix, Parquet & Figures")
    print("Hospital Pharmacy Cohort (Train: 2022-2024)")
    print("=================================================================")

    # 1. Generate demand matrix
    print("\n[1/5] Building weekly demand matrix (157 weeks)...")
    demand_matrix = build_weekly_demand_matrix(
        transacciones_path=args.transacciones,
        catalogo_path=args.catalogo,
    )
    print(f"      Grid shape: {demand_matrix.shape}")

    # 2. Compute M1 Syntetos-Boylan metrics
    print("\n[2/5] Computing Syntetos-Boylan demand segmentation...")
    m1_metrics = compute_syntetos_boylan_metrics(demand_matrix)
    print(f"      Metrics shape: {m1_metrics.shape}")

    # 3. Consolidate catalog with M1, Pareto, and Clinical
    print("\n[3/5] Generating master consolidated catalog...")
    df_segmentado = generate_consolidated_catalog(
        catalogo_path=args.catalogo,
        transacciones_path=args.transacciones,
        cima_cache_path=args.cima_cache,
        demand_matrix=demand_matrix,
        demand_metrics=m1_metrics,
        output_path=args.output_parquet,
    )
    print(f"      Saved {df_segmentado.height} rows to {args.output_parquet}")

    # 4. Build 3D Contingency Matrix and Descriptive Summary Table
    print("\n[4/5] Building 3D Contingency Matrix and Descriptive Summary Table...")
    m3d = build_3d_contingency_matrix(
        df_segmentado=df_segmentado,
        csv_path=args.output_csv,
        tex_path=args.output_tex,
    )
    print(f"      3D Matrix ({m3d.height} cells) saved to {args.output_csv} & {args.output_tex}")

    df_summary = generate_descriptive_summary_table(
        df_segmentado=df_segmentado,
        demand_matrix=demand_matrix,
        output_path=args.output_summary,
    )
    print(f"      Descriptive Summary ({df_summary.height} rows) saved to {args.output_summary}")

    # 5. Generate manuscript figures at 300 DPI
    print("\n[5/5] Generating manuscript scientific figures (300 DPI)...")
    fig1, fig2 = generate_manuscript_figures(
        df_segmentado=df_segmentado,
        output_dir=args.output_figures,
    )
    print(f"      Figure 1: {fig1}")
    print(f"      Figure 2: {fig2}")

    print("\n=================================================================")
    print("Milestone 3 Execution Completed Successfully!")
    print("=================================================================")


if __name__ == "__main__":
    main()
