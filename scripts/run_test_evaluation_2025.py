"""End-to-End Test Evaluation Script for Milestone 2.2 (Hospital Pharmacy Logistics).

Executes the blind out-of-time test evaluation (2025) across all 4,115 active
pharmaceutical references, runs the Syntetos-Boylan sensitivity analysis and clustering,
performs formal Wilcoxon and Diebold-Mariano HLN hypothesis tests (p < 0.01),
and produces all publication tables and 300 DPI figures for Paper 1.

Usage:
    uv run python scripts/run_test_evaluation_2025.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl

# Ensure workspace root is on sys.path
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from src.models.evaluation import (
    build_test_evaluation_grid,
    compute_benchmark_metrics,
    generate_all_quantiles,
    generate_rolling_test_predictions,
    load_pretrained_models,
)
from src.models.sensitivity import (
    run_syntetos_boylan_sensitivity_sweep,
    run_unsupervised_clustering_benchmark,
)
from src.models.statistical_tests import run_statistical_significance_suite
from src.visualization.figures_paper1 import (
    generate_3d_cross_matrix_test_2025,
    generate_fig_fan_chart_quantiles,
    generate_fig_matriz_3d_heatmap,
    generate_fig_syntetos_boylan_sensitivity,
    generate_fig_wape_benchmark,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_test_evaluation_2025")


def main() -> None:
    """Execute complete Milestone 2.2 pipeline deterministically."""
    start_total = time.time()
    logger.info("=" * 80)
    logger.info("STARTING MILESTONE 2.2: OUT-OF-TIME TEST EVALUATION & BENCHMARK SUITE")
    logger.info("=" * 80)

    tables_dir = Path("outputs/tables")
    figures_dir = Path("outputs/figures")
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------------------------
    # Step 1: Ingest and Construct 2025 Test Evaluation Grid
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 1: CONSTRUCTING 2025 TEST EVALUATION GRID ---")
    t0 = time.time()
    test_df, full_grid = build_test_evaluation_grid(return_full_grid=True)
    logger.info(f"Test grid ready: {test_df.height:,} rows in {time.time() - t0:.2f}s.")

    # -------------------------------------------------------------------------
    # Step 2: Load Pre-Trained Models & Run Rolling One-Step-Ahead Forecasts
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 2: ROLLING ONE-STEP-AHEAD INFERENCE (2025) ---")
    t0 = time.time()
    models = load_pretrained_models()
    predictions = generate_rolling_test_predictions(test_df, models, full_grid_df=full_grid)
    all_quantiles = generate_all_quantiles(test_df, models, predictions)
    logger.info(f"Predictions and quantiles generated for {len(predictions)} models in {time.time() - t0:.2f}s.")

    # Cache consolidated predictions for downstream economic evaluation and audit
    preds_cache_path = Path("data/processed/predicciones_test_2025.parquet")
    out_preds_df = test_df.select([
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
    for col_name, arr in predictions.items():
        out_preds_df = out_preds_df.with_columns(pl.Series(col_name, arr))
    preds_cache_path.parent.mkdir(parents=True, exist_ok=True)
    out_preds_df.write_parquet(preds_cache_path)
    logger.info(f"Consolidated predictions cached to {preds_cache_path} ({out_preds_df.height:,} rows).")

    # -------------------------------------------------------------------------
    # Step 3: Compute Benchmark Metrics (Global & Stratified)
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 3: COMPUTING BENCHMARK EVALUATION METRICS ---")
    t0 = time.time()
    df_global, df_stratified = compute_benchmark_metrics(test_df, predictions, all_quantiles)

    # Order global benchmark chronologically (R3 requirement)
    chronological_order = [
        "Suite_Especializada",
        "ERP_Baseline_SMA4",
        "ERP_Baseline_SMA8",
        "ERP_Baseline_SMA12",
        "ERP_Baseline_SMA26",
        "LightGBM_Global",
        "Croston_Global",
    ]
    df_global["modelo"] = pd.Categorical(df_global["modelo"], categories=chronological_order, ordered=True)
    df_global = df_global.sort_values("modelo").reset_index(drop=True)

    global_path = tables_dir / "benchmark_test_2025_global.csv"
    stratified_path = tables_dir / "benchmark_test_2025_estratificado.csv"
    df_global.to_csv(global_path, index=False, encoding="utf-8")
    df_stratified.to_csv(stratified_path, index=False, encoding="utf-8")

    logger.info(f"Global metrics saved to {global_path}")
    logger.info(f"Stratified metrics saved to {stratified_path} ({len(df_stratified)} rows)")
    logger.info("\nGlobal Test 2025 Benchmark Summary:")
    print(df_global.to_string(index=False))

    # -------------------------------------------------------------------------
    # Step 4: Syntetos-Boylan Sensitivity Sweep & Unsupervised Clustering
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 4: SYNTETOS-BOYLAN SENSITIVITY & CLUSTERING ANALYSIS ---")
    t0 = time.time()
    df_sens = run_syntetos_boylan_sensitivity_sweep(test_df, predictions)
    sens_path = tables_dir / "analisis_sensibilidad_umbrales.csv"
    df_sens.to_csv(sens_path, index=False, encoding="utf-8")
    logger.info(f"Sensitivity grid sweep saved to {sens_path} ({len(df_sens)} configurations)")

    clustering_res = run_unsupervised_clustering_benchmark(test_df, predictions, random_state=42)
    clustering_path = tables_dir / "clustering_no_supervisado_diagnostico.csv"
    df_clustering = pd.concat(
        [clustering_res["kmeans_metrics"], clustering_res["gmm_metrics"]],
        ignore_index=True,
    )
    df_clustering.to_csv(clustering_path, index=False, encoding="utf-8")
    logger.info(
        f"Unsupervised clustering saved to {clustering_path} "
        f"(optimal GMM K={clustering_res['optimal_gmm_k']}) in {time.time() - t0:.2f}s."
    )

    # -------------------------------------------------------------------------
    # Step 5: Paired Statistical Hypothesis Testing (Wilcoxon & Diebold-Mariano HLN)
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 5: PAIRED STATISTICAL HYPOTHESIS TESTS ---")
    t0 = time.time()
    df_stats = run_statistical_significance_suite(test_df, predictions, alpha=0.01)
    stats_path = tables_dir / "tests_estadisticos_significacion.csv"
    df_stats.to_csv(stats_path, index=False, encoding="utf-8")
    logger.info(f"Statistical tests saved to {stats_path} ({len(df_stats)} hypotheses in {time.time() - t0:.2f}s)")

    logger.info("\nSelected Statistical Tests Summary (Specialized Suite vs Competitors):")
    cols_display = ["comparacion", "estrato", "wilcoxon_p_val", "dm_hln_stat", "dm_hln_p_val", "decision_h0"]
    print(df_stats[cols_display].to_string(index=False))

    # -------------------------------------------------------------------------
    # Step 6: 3D Cross-Classification Matrix & Publication Figures (300 DPI)
    # -------------------------------------------------------------------------
    logger.info("\n--- STEP 6: 3D MATRIX & HIGH-RESOLUTION PUBLICATION FIGURES ---")
    t0 = time.time()
    df_3d = generate_3d_cross_matrix_test_2025(
        test_df,
        predictions,
        output_csv=tables_dir / "matriz_cruzada_3d_test_2025.csv",
        output_tex=tables_dir / "matriz_cruzada_3d_test_2025.tex",
    )

    generate_fig_wape_benchmark(
        df_stratified=df_stratified,
        df_global=df_global,
        output_path=figures_dir / "fig_paper1_wape_benchmark.png",
    )
    generate_fig_syntetos_boylan_sensitivity(
        df_sensibilidad=df_sens,
        output_path=figures_dir / "fig_paper1_sensibilidad_syntetos_boylan.png",
    )
    generate_fig_matriz_3d_heatmap(
        df_3d=df_3d,
        output_path=figures_dir / "fig_paper1_matriz_3d_heatmap.png",
    )
    generate_fig_fan_chart_quantiles(
        test_df=test_df,
        predictions=predictions,
        quantiles_dict=all_quantiles,
        output_path=figures_dir / "fig_paper1_fan_chart_quantiles.png",
    )
    logger.info(f"3D matrix and 4 publication figures generated in {time.time() - t0:.2f}s.")

    total_time = time.time() - start_total
    logger.info("=" * 80)
    logger.info(f"MILESTONE 2.2 COMPLETED SUCCESSFULLY IN {total_time:.2f}s!")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
