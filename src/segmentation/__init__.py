"""Demand segmentation module for hospital pharmacy logistics (Syntetos-Boylan, Pareto ABC, Clinical)."""

from src.segmentation.matrix_reporting import (
    build_3d_contingency_matrix,
    generate_consolidated_catalog,
    generate_descriptive_summary_table,
    generate_manuscript_figures,
)
from src.segmentation.pareto_clinical import (
    classify_clinical_categories,
    compute_pareto_abc,
    fetch_and_cache_cima_atc,
)
from src.segmentation.syntetos_boylan import (
    build_weekly_demand_matrix,
    compute_syntetos_boylan_metrics,
)

__all__ = [
    "build_3d_contingency_matrix",
    "build_weekly_demand_matrix",
    "classify_clinical_categories",
    "compute_pareto_abc",
    "compute_syntetos_boylan_metrics",
    "fetch_and_cache_cima_atc",
    "generate_consolidated_catalog",
    "generate_descriptive_summary_table",
    "generate_manuscript_figures",
]
