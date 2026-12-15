"""Evaluation module for economic impact and predictive performance."""

from src.evaluation.economic_impact import (
    calculate_annual_financial_mismatch,
    calculate_cost_weighted_wape,
    calculate_financial_mismatch,
    compute_economic_impact_strata,
    format_latex_booktabs,
    generate_fig_paper1_impacto_economico,
    identify_top_financial_saving_skus,
    load_economic_evaluation_dataset,
)

__all__ = [
    "calculate_financial_mismatch",
    "calculate_annual_financial_mismatch",
    "calculate_cost_weighted_wape",
    "compute_economic_impact_strata",
    "identify_top_financial_saving_skus",
    "load_economic_evaluation_dataset",
    "format_latex_booktabs",
    "generate_fig_paper1_impacto_economico",
]
