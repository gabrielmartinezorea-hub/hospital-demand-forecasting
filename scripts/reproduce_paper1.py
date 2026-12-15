#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Master Reproducibility Pipeline for Article 1 (npj Digital Medicine / Zenodo Archive).

Executes the complete, deterministic, anti-leakage computational pipeline for:
"Adaptive machine learning forecasting for heterogeneous pharmaceutical demand in hospital pharmacy"

Stages executed:
1. Temporal Partition & Anti-Leakage Verification (Train: 2022-2024; Test: 2025; Stock: 2026).
2. 3-Fold Rolling-Origin Cross-Validation & Quadrant-Specialized Model Training (2022-2024)
   [skipped if --fast-eval is passed and serialized checkpoints exist in outputs/models/].
3. Out-of-Time Blind Evaluation across all 52 weeks of 2025 (213,980 SKU-week pairs),
   56-point Syntetos-Boylan sensitivity grid, and Paired Wilcoxon + HLN Diebold-Mariano tests.
4. Financial Valuation (WAPE_EUR, Monetary Mismatch, Net Savings across all 12 strata & 38 3D cells).
5. High-Resolution Publication Figures (300 DPI PNGs in outputs/figures/).
6. Independent Challenger Empirical Verification Audit.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("reproduce_paper1")


def _run_step(description: str, cmd: list[str], cwd: Path) -> None:
    logger.info("=" * 80)
    logger.info("STAGE: %s", description)
    logger.info("COMMAND: %s", " ".join(cmd))
    logger.info("=" * 80)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(cwd), check=False)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        logger.error("Stage '%s' failed with exit code %d", description, res.returncode)
        sys.exit(res.returncode)
    logger.info("[OK] Stage '%s' completed in %.2fs", description, elapsed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce all tables, statistical tests, economic evaluations, and figures for Article 1."
    )
    parser.add_argument(
        "--fast-eval",
        action="store_true",
        help="Skip 3-fold CV and model training if serialized models already exist in outputs/models/.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    py_exe = sys.executable

    t_total = time.perf_counter()

    # Stage 1: Verify temporal partitions
    _run_step(
        "1. Verify Strict Temporal Partitions & Anti-Leakage Bounds",
        [py_exe, "scripts/verify_temporal_partitions.py"],
        repo_root,
    )

    # Stage 2: 3-Fold Rolling Origin CV & Final Suite Serialization (2022-2024)
    models_dir = repo_root / "outputs" / "models"
    required_models = [
        "lightgbm_final.joblib",
        "lightgbm_smooth.joblib",
        "xgboost_final.joblib",
        "xgboost_erratic.joblib",
        "hurdle_final.joblib",
        "hurdle_lumpy.joblib",
        "intermittent_params.joblib",
    ]
    has_models = all((models_dir / m).is_file() for m in required_models)

    if args.fast_eval and has_models:
        logger.info("Skipping Stage 2 (--fast-eval enabled and all serialized models present).")
    else:
        _run_step(
            "2. 3-Fold Rolling-Origin Cross-Validation & Quadrant-Specialized Training (2022-2024)",
            [py_exe, "-m", "src.models.cross_validation"],
            repo_root,
        )

    # Stage 3: Out-of-time 2025 evaluation, sensitivity grid, statistical tests, and base figures
    _run_step(
        "3. Out-of-Time 2025 Evaluation, Sensitivity Grid (56 coords) & Hypothesis Testing",
        [py_exe, "scripts/run_test_evaluation_2025.py"],
        repo_root,
    )

    # Stage 4: Economic impact analysis (WAPE_EUR and net savings)
    _run_step(
        "4. Economic Impact Valuation (WAPE_EUR, Monetary Mismatch & Top SKUs)",
        [py_exe, "scripts/run_economic_impact.py"],
        repo_root,
    )

    # Stage 5: Publication composite figures
    _run_step(
        "5a. Generate CDSS Architecture Figure (300 DPI)",
        [py_exe, "scripts/build_cdss_architecture_figure.py"],
        repo_root,
    )
    _run_step(
        "5b. Generate Syntetos-Boylan & Lorenz Pareto Composite Figure (300 DPI)",
        [py_exe, "scripts/build_fig2_composite.py"],
        repo_root,
    )

    # Stage 6: Independent Challenger Empirical Verification Audit
    _run_step(
        "6. Independent Challenger Empirical Verification Audit",
        [py_exe, "scripts/auditoria_economica_challenger.py"],
        repo_root,
    )

    total_elapsed = time.perf_counter() - t_total
    logger.info("=" * 80)
    logger.info("ARTICLE 1 REPRODUCTION PIPELINE COMPLETED SUCCESSFULLY IN %.2fs", total_elapsed)
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
