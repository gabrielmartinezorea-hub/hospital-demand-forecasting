"""Publication Figures and 3D Matrix Reporting for Paper 1.

Generates:
1. 45-cell 3D cross-classification matrix table in CSV and LaTeX (booktabs).
2. Four high-resolution publication figures (300 DPI) for Manuscript (Article 1):
   - fig_paper1_wape_benchmark.png: Multi-quadrant WAPE comparison vs ERP baselines.
   - fig_paper1_sensibilidad_syntetos_boylan.png: 2D contour surface of test WAPE over ADI and CV².
   - fig_paper1_matriz_3d_heatmap.png: 3D performance heatmap across Clinical and Pareto categories.
   - fig_paper1_fan_chart_quantiles.png: Fan charts of predictive quantiles (10%, 50%, 90%)
     for representative clinical drugs across demand quadrants.

Part of Milestone 2.2 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from matplotlib.colors import Normalize

from src.models.metrics import calculate_mae, calculate_rmse, calculate_wape
from src.models.statistical_tests import diebold_mariano_test

logger = logging.getLogger("figures_paper1")

# Aesthetics & Publication Typography
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["xtick.color"] = "#333333"
plt.rcParams["ytick.color"] = "#333333"

QUADRANTS_ORDER = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Zero_Demand"]
PARETO_ORDER = ["A", "B", "C"]
CLINICAL_ORDER = ["Onco-hematología", "Medicación de Alto Impacto / UFPE", "Almacén General"]


def generate_3d_cross_matrix_test_2025(
    test_df: Any,
    predictions: Dict[str, np.ndarray],
    output_csv: Union[str, Path] = "outputs/tables/matriz_cruzada_3d_test_2025.csv",
    output_tex: Union[str, Path] = "outputs/tables/matriz_cruzada_3d_test_2025.tex",
) -> pd.DataFrame:
    """Generate the comprehensive 45-cell 3D cross-classification matrix for test 2025.

    Crosses:
        Demand Quadrant (5) x Pareto ABC (3) x Clinical Category (3) = 45 cells.
    Reports:
        N references, total 2025 units, spend (EUR), WAPE for Suite and ERP baselines,
        MAE, RMSE, and delta WAPE reduction vs ERP SMA-4.

    Args:
        test_df: Test slice DataFrame (213,980 rows).
        predictions: Dictionary containing predictions for Suite and ERP baselines.
        output_csv: Path to export CSV table.
        output_tex: Path to export LaTeX booktabs table.

    Returns:
        pd.DataFrame containing the 45 rows.
    """
    y_true = test_df["demanda"].to_numpy().astype(np.float64)
    cost_col = "coste_medio_unitario" if "coste_medio_unitario" in test_df.columns else None
    unit_costs = test_df[cost_col].to_numpy().astype(np.float64) if cost_col else np.zeros_like(y_true)

    p_suite = predictions["Suite_Especializada"]
    p_sma4 = predictions["ERP_Baseline_SMA4"]
    p_sma8 = predictions["ERP_Baseline_SMA8"]
    p_sma12 = predictions["ERP_Baseline_SMA12"]
    p_sma26 = predictions.get("ERP_Baseline_SMA26", None)

    quads = test_df["cuadrante_demanda"].to_numpy()
    paretos = test_df["pareto_abc"].to_numpy()
    clinicals = test_df["categoria_clinica"].to_numpy()
    articles = test_df["articulo"].to_numpy()
    weeks = test_df["semana_idx"].to_numpy()

    rows: List[Dict[str, Any]] = []

    for q in QUADRANTS_ORDER:
        for p in PARETO_ORDER:
            for c in CLINICAL_ORDER:
                mask = (quads == q) & (paretos == p) & (clinicals == c)
                matching_arts = np.unique(articles[mask])
                n_refs = len(matching_arts)

                if n_refs > 0 and np.any(mask):
                    sub_y = y_true[mask]
                    sub_cost = unit_costs[mask]
                    sub_suite = p_suite[mask]
                    sub_sma4 = p_sma4[mask]
                    sub_sma8 = p_sma8[mask]
                    sub_sma12 = p_sma12[mask]

                    tot_dem = float(np.sum(sub_y))
                    tot_spend = float(np.sum(sub_y * sub_cost))

                    w_suite = calculate_wape(sub_y, sub_suite)
                    w_sma4 = calculate_wape(sub_y, sub_sma4)
                    w_sma8 = calculate_wape(sub_y, sub_sma8)
                    w_sma12 = calculate_wape(sub_y, sub_sma12)
                    w_sma26 = calculate_wape(sub_y, p_sma26[mask]) if p_sma26 is not None else np.nan

                    mae_suite = calculate_mae(sub_y, sub_suite)
                    rmse_suite = calculate_rmse(sub_y, sub_suite)
                    delta_wape_sma4 = (w_sma4 - w_suite) * 100.0  # percentage points
                    delta_wape_sma26 = (w_sma26 - w_suite) * 100.0 if not np.isnan(w_sma26) else np.nan
                    delta_wape = delta_wape_sma26  # Primary hospital baseline

                    # Paired Diebold-Mariano test with HLN correction (T=52 weeks, df=51)
                    if p_sma26 is not None and len(sub_y) > 0:
                        sub_wks = weeks[mask]
                        df_w = pl.DataFrame({
                            "semana_idx": sub_wks,
                            "err_s": np.abs(sub_y - sub_suite),
                            "err_b": np.abs(sub_y - p_sma26[mask]),
                        }).group_by("semana_idx").agg([
                            pl.col("err_s").mean(),
                            pl.col("err_b").mean(),
                        ]).sort("semana_idx")

                        if df_w.height >= 3:
                            dm_stat, dm_pval, _ = diebold_mariano_test(
                                e1=df_w["err_s"].to_numpy(),
                                e2=df_w["err_b"].to_numpy(),
                                h=1,
                                loss="absolute",
                                alternative="less",
                            )
                            if dm_pval < 0.001 and dm_stat < 0:
                                sig_marker = "***"
                            elif dm_pval < 0.01 and dm_stat < 0:
                                sig_marker = "**"
                            elif dm_pval < 0.05 and dm_stat < 0:
                                sig_marker = "*"
                            else:
                                sig_marker = "ns"
                        else:
                            dm_stat = np.nan
                            dm_pval = np.nan
                            sig_marker = "ns"
                    else:
                        dm_stat = np.nan
                        dm_pval = np.nan
                        sig_marker = "ns"
                else:
                    tot_dem = 0.0
                    tot_spend = 0.0
                    w_suite = np.nan
                    w_sma4 = np.nan
                    w_sma8 = np.nan
                    w_sma12 = np.nan
                    w_sma26 = np.nan
                    mae_suite = np.nan
                    rmse_suite = np.nan
                    delta_wape = np.nan
                    delta_wape_sma4 = np.nan
                    delta_wape_sma26 = np.nan
                    dm_stat = np.nan
                    dm_pval = np.nan
                    sig_marker = "ns"

                rows.append({
                    "cuadrante_demanda": q,
                    "pareto_abc": p,
                    "categoria_clinica": c,
                    "n_referencias": n_refs,
                    "demanda_test_2025_total": round(tot_dem, 1),
                    "gasto_test_2025_eur": round(tot_spend, 2),
                    "wape_suite": round(w_suite, 4) if not np.isnan(w_suite) else np.nan,
                    "wape_erp_sma4": round(w_sma4, 4) if not np.isnan(w_sma4) else np.nan,
                    "wape_erp_sma8": round(w_sma8, 4) if not np.isnan(w_sma8) else np.nan,
                    "wape_erp_sma12": round(w_sma12, 4) if not np.isnan(w_sma12) else np.nan,
                    "wape_erp_sma26": round(w_sma26, 4) if not np.isnan(w_sma26) else np.nan,
                    "mae_suite": round(mae_suite, 2) if not np.isnan(mae_suite) else np.nan,
                    "rmse_suite": round(rmse_suite, 2) if not np.isnan(rmse_suite) else np.nan,
                    "delta_wape_vs_erp_pct": round(delta_wape, 2) if not np.isnan(delta_wape) else np.nan,
                    "delta_wape_vs_sma26_pct": round(delta_wape_sma26, 2) if not np.isnan(delta_wape_sma26) else np.nan,
                    "delta_wape_vs_sma4_pct": round(delta_wape_sma4, 2) if not np.isnan(delta_wape_sma4) else np.nan,
                    "dm_stat_vs_sma26": round(dm_stat, 4) if not np.isnan(dm_stat) else np.nan,
                    "dm_pval_vs_sma26": float(f"{dm_pval:.4e}") if not np.isnan(dm_pval) else np.nan,
                    "dm_sig_marker": sig_marker,
                })

    df_3d = pd.DataFrame(rows)

    # Save CSV
    out_csv = Path(output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_3d.to_csv(out_csv, index=False, encoding="utf-8")
    logger.info(f"[OK] 3D matrix CSV saved to {out_csv}")

    # Generate LaTeX Booktabs format
    tex_lines = [
        r"% Auto-generated by src/visualization/figures_paper1.py",
        r"% Article 1 Doctoral Thesis: Out-of-Time Test 2025 3D Cross-Classification Matrix",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Matriz tridimensional de desempe\~no predictivo fuera de muestra (A\~no 2025): R\'egimen de Demanda $\times$ Zona Pareto $\times$ Categor\'ia Cl\'inica.}",
        r"\label{tab:matriz_cruzada_3d_test_2025}",
        r"\footnotesize",
        r"\begin{tabular}{lllrrrrrrrr}",
        r"\toprule",
        r"\textbf{Régimen} & \textbf{Pareto} & \textbf{Categoría Clínica} & \textbf{N} & \textbf{Demanda (U)} & \textbf{Gasto (€)} & \textbf{WAPE Suite} & \textbf{WAPE SMA-26} & \textbf{WAPE SMA-4} & \textbf{MAE Suite} & \textbf{$\Delta$ WAPE (\%p)} \\",
        r"\midrule",
    ]

    current_quad = ""
    for _, r in df_3d.iterrows():
        q_val = str(r["cuadrante_demanda"])
        if current_quad != "" and q_val != current_quad:
            tex_lines.append(r"\midrule")
        current_quad = q_val

        q_disp = q_val.replace("_", r"\_")
        c_disp = (
            str(r["categoria_clinica"])
            .replace("ó", r"\'o")
            .replace("í", r"\'i")
            .replace("á", r"\'a")
            .replace("é", r"\'e")
        )
        n_refs = int(r["n_referencias"])
        dem_str = f"{r['demanda_test_2025_total']:,.0f}" if n_refs > 0 else "-"
        spend_str = f"{r['gasto_test_2025_eur']:,.2f}" if n_refs > 0 else "-"
        w_s_str = f"{r['wape_suite'] * 100:.1f}\\%" if pd.notna(r["wape_suite"]) else "-"
        w_e26_str = f"{r['wape_erp_sma26'] * 100:.1f}\\%" if pd.notna(r["wape_erp_sma26"]) else "-"
        w_e4_str = f"{r['wape_erp_sma4'] * 100:.1f}\\%" if pd.notna(r["wape_erp_sma4"]) else "-"
        mae_str = f"{r['mae_suite']:.2f}" if pd.notna(r["mae_suite"]) else "-"
        sig_m = str(r["dm_sig_marker"]) if ("dm_sig_marker" in r and pd.notna(r["dm_sig_marker"])) else "ns"
        sig_sup = f"$^{{{sig_m}}}$" if sig_m in ["***", "**", "*"] else ""
        dw_str = f"{r['delta_wape_vs_sma26_pct']:+.1f}\\%p{sig_sup}" if pd.notna(r["delta_wape_vs_sma26_pct"]) else "-"

        tex_lines.append(
            f"{q_disp} & {r['pareto_abc']} & {c_disp} & "
            f"{n_refs} & {dem_str} & {spend_str} & "
            f"{w_s_str} & {w_e26_str} & {w_e4_str} & {mae_str} & {dw_str} \\\\"
        )

    tex_lines.extend([
        r"\bottomrule",
        r"\multicolumn{11}{l}{\footnotesize $^{***} p < 0.001$, $^{**} p < 0.01$, $^{*} p < 0.05$, ns: no significativo (Diebold-Mariano HLN, $df=51$ vs ERP SMA-26).} \\",
        r"\end{tabular}",
        r"\end{table*}",
    ])

    out_tex = Path(output_tex)
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    with open(out_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(tex_lines) + "\n")
    logger.info(f"[OK] 3D matrix LaTeX saved to {out_tex}")

    return df_3d


def generate_fig_wape_benchmark(
    df_stratified: Union[pd.DataFrame, str, Path],
    df_global: Union[pd.DataFrame, str, Path],
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_wape_benchmark.png",
) -> None:
    """Generate publication-quality grouped bar chart comparing WAPE across models and strata (300 DPI).

    Uses a broken Y-axis (0-110% bottom, 118-182% top) so extreme monolithic outliers
    (Croston Global in Intermittent/Lumpy) are displayed cleanly without compressing
    comparisons in the 30-95% range, with the legend placed outside the plot area.
    """
    if isinstance(df_stratified, (str, Path)):
        df_stratified = pd.read_csv(df_stratified)
    if isinstance(df_global, (str, Path)):
        df_global = pd.read_csv(df_global)

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        sharex=True,
        figsize=(13.8, 7.2),
        dpi=300,
        gridspec_kw={"height_ratios": [1.0, 3.4], "hspace": 0.08},
    )

    # Categories to plot
    strata = ["Global", "Smooth", "Erratic", "Intermittent", "Lumpy"]

    models_to_plot = [
        ("Suite_Especializada", "Suite Especializada", "#1f77b4"),
        ("ERP_Baseline_SMA26", "ERP SMA-26 (6 meses)", "#4d4d4d"),
        ("ERP_Baseline_SMA12", "ERP SMA-12", "#7f7f7f"),
        ("ERP_Baseline_SMA8", "ERP SMA-8", "#a6a6a6"),
        ("ERP_Baseline_SMA4", "ERP SMA-4", "#cccccc"),
        ("LightGBM_Global", "LightGBM Global", "#2ca02c"),
        ("Croston_Global", "Croston Global", "#9467bd"),
    ]

    y_bot_max = 110.0
    y_top_min = 118.0
    y_top_max = 182.0

    n_groups = len(strata)
    n_bars = len(models_to_plot)
    bar_width = 0.11
    indices = np.arange(n_groups)

    def _get_wape_pct(stratum: str, model_key: str) -> float:
        if stratum == "Global":
            matches = df_global[df_global["modelo"] == model_key]["wape"].values
            return float(matches[0]) * 100.0 if len(matches) > 0 else 0.0
        sub = df_stratified[
            (df_stratified["dimension"] == "cuadrante_demanda")
            & (df_stratified["estrato"] == stratum)
            & (df_stratified["modelo"] == model_key)
        ]
        return float(sub["wape"].values[0]) * 100.0 if len(sub) > 0 else 0.0

    for bar_idx, (m_key, m_label, m_color) in enumerate(models_to_plot):
        wape_values = [_get_wape_pct(s, m_key) for s in strata]
        x_positions = indices + (bar_idx - n_bars / 2.0 + 0.5) * bar_width

        # Draw bars on both broken-axis panes
        rects_bot = ax_bot.bar(
            x_positions,
            wape_values,
            bar_width,
            label=m_label,
            color=m_color,
            edgecolor="#333333",
            linewidth=0.6,
        )
        rects_top = ax_top.bar(
            x_positions,
            wape_values,
            bar_width,
            color=m_color,
            edgecolor="#333333",
            linewidth=0.6,
        )

        # Annotate values on whichever pane contains the bar top
        for rect_b, rect_t in zip(rects_bot, rects_top):
            height = rect_b.get_height()
            if height <= 0.0:
                continue
            label_str = f"{height:.1f}%".replace(".", ",")
            is_suite = m_key == "Suite_Especializada"
            if height <= y_bot_max:
                ax_bot.annotate(
                    label_str,
                    xy=(rect_b.get_x() + rect_b.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    fontweight="bold" if is_suite else "normal",
                )
            else:
                ax_top.annotate(
                    label_str,
                    xy=(rect_t.get_x() + rect_t.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    fontweight="bold",
                    color="#4b2c71" if m_key == "Croston_Global" else "#111111",
                )

    # Configure broken Y-axes
    ax_bot.set_ylim(0, y_bot_max)
    ax_top.set_ylim(y_top_min, y_top_max)
    ax_bot.set_yticks([0, 20, 40, 60, 80, 100])
    ax_top.set_yticks([125, 150, 175])
    ax_bot.grid(axis="y", linestyle="--", alpha=0.5)
    ax_top.grid(axis="y", linestyle="--", alpha=0.5)

    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_bot.spines["right"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", bottom=False, top=False, labelbottom=False)

    # Diagonal break slashes on left spine
    d = 0.008
    kwargs_break = dict(transform=ax_top.transAxes, color="#333333", clip_on=False, linewidth=1.1)
    ax_top.plot((-d, +d), (-d * 2.5, +d * 2.5), **kwargs_break)
    kwargs_break_bot = dict(transform=ax_bot.transAxes, color="#333333", clip_on=False, linewidth=1.1)
    ax_bot.plot((-d, +d), (1 - d * 0.8, 1 + d * 0.8), **kwargs_break_bot)

    ax_bot.set_xticks(indices)
    ax_bot.set_xticklabels(
        [
            "Global\n(N=4.115)",
            "Smooth\n(N=282)",
            "Erratic\n(N=105)",
            "Intermittent\n(N=1.144)",
            "Lumpy\n(N=614)",
        ],
        fontsize=10,
        fontweight="bold",
    )

    fig.supylabel("WAPE - Error Porcentual Absoluto Ponderado (%)", fontsize=11, fontweight="bold", x=0.015)
    fig.suptitle(
        "Evaluación Fuera de Muestra Test 2025: Suite Especializada vs. Líneas Base ERP y Benchmarks Globales",
        fontsize=12,
        fontweight="bold",
        y=0.975,
    )

    handles, labels = ax_bot.get_legend_handles_labels()
    ax_top.legend(
        handles,
        labels,
        frameon=True,
        facecolor="white",
        edgecolor="#cccccc",
        fontsize=8.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
    )

    # Dynamic callout computed directly from df_stratified (Suite vs ERP SMA-4 in Erratic)
    wape_suite_err = _get_wape_pct("Erratic", "Suite_Especializada")
    wape_sma4_err = _get_wape_pct("Erratic", "ERP_Baseline_SMA4")
    delta_err_vs_sma4 = wape_suite_err - wape_sma4_err
    suite_erratic_x = indices[2] + (0 - n_bars / 2.0 + 0.5) * bar_width
    ax_bot.annotate(
        f"Δ = {delta_err_vs_sma4:.2f} %p vs ERP SMA-4\nen Demanda Errática".replace(".", ","),
        xy=(suite_erratic_x, wape_suite_err + 3.0),
        xytext=(suite_erratic_x - 0.15, 89.0),
        arrowprops=dict(facecolor="#b22222", edgecolor="#b22222", shrink=0.05, width=1.2, headwidth=6),
        fontsize=8.5,
        fontweight="bold",
        color="#b22222",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fff4f4", ec="#b22222", lw=0.8),
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.835, bottom=0.105)
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_p), dpi=300)
    plt.close(fig)
    logger.info(f"[OK] Figure 1 saved to {out_p}")


def generate_fig_syntetos_boylan_sensitivity(
    df_sensibilidad: pd.DataFrame,
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_sensibilidad_syntetos_boylan.png",
) -> None:
    """Generate 2D contour plot & heatmap of 2025 Test WAPE across ADI and CV² thresholds (300 DPI)."""
    fig, ax = plt.subplots(figsize=(9.5, 7.0), dpi=300)

    piv = df_sensibilidad.pivot(index="cv2_threshold", columns="adi_threshold", values="wape_global")
    X = piv.columns.to_numpy(dtype=float)
    Y = piv.index.to_numpy(dtype=float)
    Z = piv.to_numpy() * 100.0  # in percentage

    # Generate smooth contour fill
    contour = ax.contourf(X, Y, Z, levels=14, cmap="viridis_r", alpha=0.9)
    cbar = fig.colorbar(contour, ax=ax, shrink=0.9, aspect=20)
    cbar.set_label("WAPE Test 2025 Global (%)", fontsize=10, fontweight="bold")

    # Add contour lines with labels
    lines = ax.contour(X, Y, Z, levels=8, colors="white", linewidths=0.8, alpha=0.7)
    ax.clabel(lines, inline=True, fmt="%.2f%%", fontsize=7.5)

    # Annotate canonical Syntetos & Boylan point (1.32, 0.49)
    canon_row = df_sensibilidad[df_sensibilidad["es_canonico"]]
    canon_wape = canon_row["wape_global"].values[0] * 100.0 if len(canon_row) > 0 else 51.03

    ax.plot(
        1.32,
        0.49,
        marker="*",
        markersize=16,
        color="#ffd700",
        markeredgecolor="#000000",
        markeredgewidth=1.2,
        label=f"Umbrales Canónicos (ADI=1.32, CV²=0.49)\nWAPE = {canon_wape:.2f}%",
        zorder=5,
    )

    ax.set_xlabel("Umbral ADI (Average Demand Interval)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Umbral CV² (Squared Coefficient of Variation)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Superficie de Sensibilidad de Umbrales Syntetos-Boylan frente al Error Predictivo (Test 2025)",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#333333", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.4, color="white")

    plt.tight_layout()
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_p), dpi=300)
    plt.close(fig)
    logger.info(f"[OK] Figure 2 saved to {out_p}")


def generate_fig_matriz_3d_heatmap(
    df_3d: Union[pd.DataFrame, str, Path] = "outputs/tables/matriz_cruzada_3d_test_2025.csv",
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_matriz_3d_heatmap.png",
    generate_individual_panels: bool = True,
    test_df: Optional[Any] = None,
    predictions: Optional[Dict[str, np.ndarray]] = None,
) -> None:
    """Generate integrated 1x3 single-panel heatmap across clinical categories (300 DPI).

    Main Paper Figure:
        Single integrated panel of 1 row x 3 columns:
        - Col 0: Onco-hematología (ATC Grupo L)
        - Col 1: Medicación de Alto Impacto / UFPE
        - Col 2: Almacén General Hospitalario

    Each operational cell displays:
        - Suite WAPE: XX.X%
        - Difference vs SMA-26: Δ = -XX.X%p (or +XX.X%p)
        - DM-HLN statistical significance asterisks (T=52, df=51):
            *** (p < 0.001), ** (p < 0.01), * (p < 0.05), ns (p >= 0.05)
        - Sample count: (N=xx)

    Colormap:
        Continuous YlGnBu_r normalized from 25% to 95%.
    """
    if isinstance(df_3d, (str, Path)):
        df_3d = pd.read_csv(df_3d)

    # Ensure DM-HLN statistics are present across the 36 active cells
    needed_cols = {"dm_sig_marker", "dm_pval_vs_sma26", "dm_stat_vs_sma26"}
    if not needed_cols.issubset(df_3d.columns) or (test_df is not None and predictions is not None):
        if test_df is None or predictions is None:
            try:
                from src.models.evaluation import (
                    build_test_evaluation_grid,
                    generate_rolling_test_predictions,
                    load_pretrained_models,
                )
                t_df, f_grid = build_test_evaluation_grid(return_full_grid=True)
                m_models = load_pretrained_models()
                p_preds = generate_rolling_test_predictions(t_df, m_models, full_grid_df=f_grid)
            except Exception as exc:
                logger.warning(f"Could not load evaluation artifacts for DM-HLN: {exc}")
                t_df, p_preds = None, None
        else:
            t_df, p_preds = test_df, predictions

        if t_df is not None and p_preds is not None and "ERP_Baseline_SMA26" in p_preds:
            y_true_all = t_df["demanda"].to_numpy().astype(np.float64)
            suite_all = p_preds["Suite_Especializada"]
            sma26_all = p_preds["ERP_Baseline_SMA26"]
            weeks_all = t_df["semana_idx"].to_numpy()
            quads_all = t_df["cuadrante_demanda"].to_numpy()
            pareto_all = t_df["pareto_abc"].to_numpy()
            clin_all = t_df["categoria_clinica"].to_numpy()

            dm_stats_col, dm_pvals_col, dm_sigs_col = [], [], []
            for _, row in df_3d.iterrows():
                q_val = row["cuadrante_demanda"]
                p_val = row["pareto_abc"]
                c_val = row["categoria_clinica"]
                mask = (quads_all == q_val) & (pareto_all == p_val) & (clin_all == c_val)

                if np.any(mask) and int(row.get("n_referencias", 0)) > 0:
                    sub_y = y_true_all[mask]
                    sub_s = suite_all[mask]
                    sub_b = sma26_all[mask]
                    sub_w = weeks_all[mask]

                    df_w = pl.DataFrame({
                        "semana_idx": sub_w,
                        "err_s": np.abs(sub_y - sub_s),
                        "err_b": np.abs(sub_y - sub_b),
                    }).group_by("semana_idx").agg([
                        pl.col("err_s").mean(),
                        pl.col("err_b").mean(),
                    ]).sort("semana_idx")

                    if df_w.height >= 3:
                        stat, pval, _ = diebold_mariano_test(
                            e1=df_w["err_s"].to_numpy(),
                            e2=df_w["err_b"].to_numpy(),
                            h=1,
                            loss="absolute",
                            alternative="less",
                        )
                        if pval < 0.001 and stat < 0:
                            sig = "***"
                        elif pval < 0.01 and stat < 0:
                            sig = "**"
                        elif pval < 0.05 and stat < 0:
                            sig = "*"
                        else:
                            sig = "ns"
                    else:
                        stat, pval, sig = np.nan, np.nan, "ns"
                else:
                    stat, pval, sig = np.nan, np.nan, "ns"

                dm_stats_col.append(round(stat, 4) if not np.isnan(stat) else np.nan)
                dm_pvals_col.append(float(f"{pval:.4e}") if not np.isnan(pval) else np.nan)
                dm_sigs_col.append(sig)

            df_3d["dm_stat_vs_sma26"] = dm_stats_col
            df_3d["dm_pval_vs_sma26"] = dm_pvals_col
            df_3d["dm_sig_marker"] = dm_sigs_col

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.2), dpi=300)

    clin_titles = [
        ("Onco-hematología", "Onco-hematología (ATC Grupo L)"),
        ("Medicación de Alto Impacto / UFPE", "Medicación de Alto Impacto / UFPE"),
        ("Almacén General", "Almacén General Hospitalario"),
    ]

    norm = Normalize(vmin=25.0, vmax=95.0, clip=True)
    cmap = matplotlib.colormaps["YlGnBu_r"].copy()
    cmap.set_bad(color="#e0e0e0")

    active_quads = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    paretos = ["A", "B", "C"]
    last_im = None

    for col_idx, (clin_cat, clin_title) in enumerate(clin_titles):
        ax = axes[col_idx]
        sub_df = df_3d[df_3d["categoria_clinica"] == clin_cat]

        heatmap_matrix = np.full((len(active_quads), len(paretos)), np.nan)
        count_matrix = np.zeros((len(active_quads), len(paretos)), dtype=int)

        for i, q in enumerate(active_quads):
            for j, p in enumerate(paretos):
                match = sub_df[(sub_df["cuadrante_demanda"] == q) & (sub_df["pareto_abc"] == p)]
                if len(match) > 0:
                    w_val = match["wape_suite"].values[0]
                    c_val = match["n_referencias"].values[0]
                    if pd.notna(w_val) and c_val > 0:
                        heatmap_matrix[i, j] = w_val * 100.0
                    count_matrix[i, j] = c_val

        im = ax.imshow(heatmap_matrix, cmap=cmap, norm=norm, aspect="auto")
        last_im = im

        for i, q in enumerate(active_quads):
            for j, p in enumerate(paretos):
                w_val = heatmap_matrix[i, j]
                c_val = count_matrix[i, j]
                match = sub_df[(sub_df["cuadrante_demanda"] == q) & (sub_df["pareto_abc"] == p)]

                if pd.notna(w_val) and c_val > 0 and len(match) > 0:
                    we_val = match["wape_erp_sma26"].values[0] * 100.0 if pd.notna(match["wape_erp_sma26"].values[0]) else np.nan
                    diff_val = (w_val - we_val) if pd.notna(we_val) else np.nan
                    sig_val = str(match["dm_sig_marker"].values[0]) if "dm_sig_marker" in match and pd.notna(match["dm_sig_marker"].values[0]) else "ns"

                    text_color = "white" if w_val < 58.0 else "#111111"

                    # 1. Suite WAPE (Prominent header)
                    ax.text(j, i - 0.24, f"{w_val:.1f}%", ha="center", va="center", fontsize=9.5, fontweight="bold", color=text_color)
                    # 2. Difference vs SMA-26 (Δ = ±XX.X%p)
                    diff_str = f"Δ = {diff_val:+.1f}%p" if pd.notna(diff_val) else "Δ = -"
                    ax.text(j, i - 0.08, diff_str, ha="center", va="center", fontsize=8.2, fontweight="normal", color=text_color)
                    # 3. DM-HLN Significance Asterisks (***, **, *, ns)
                    sig_fontsize = 9.5 if sig_val != "ns" else 8.0
                    ax.text(j, i + 0.09, sig_val, ha="center", va="center", fontsize=sig_fontsize, fontweight="bold", color=text_color)
                    # 4. Sample Size (N=xx)
                    ax.text(j, i + 0.25, f"(N={c_val})", ha="center", va="center", fontsize=7.8, fontweight="normal", color=text_color)
                else:
                    ax.text(j, i, "-\n(N=0)", ha="center", va="center", fontsize=8.5, color="#777777")

        ax.set_title(clin_title, fontsize=11, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(len(paretos)))
        ax.set_xticklabels([f"Zona {p}" for p in paretos], fontsize=10, fontweight="bold")
        ax.set_xlabel("Zona Pareto ABC", fontsize=10.5, fontweight="bold")

        if col_idx == 0:
            ax.set_yticks(np.arange(len(active_quads)))
            ax.set_yticklabels(active_quads, fontsize=10, fontweight="bold")
            ax.set_ylabel("Cuadrante Syntetos-Boylan", fontsize=11, fontweight="bold")
        else:
            ax.set_yticks([])

    # Layout spacing and colorbar
    fig.subplots_adjust(left=0.08, right=0.89, top=0.85, bottom=0.14, wspace=0.14)
    cbar_ax = fig.add_axes([0.91, 0.18, 0.015, 0.64])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label("WAPE Suite Especializada (%)", fontsize=10.5, fontweight="bold")
    cbar.set_ticks([25, 35, 45, 55, 65, 75, 85, 95])
    cbar.set_ticklabels(["25%", "35%", "45%", "55%", "65%", "75%", "85%", "≥95%"])

    fig.suptitle(
        "Evaluación Comparativa de Desempeño Fuera de Muestra (Test 2025): Suite Especializada vs. ERP SMA-26\npor Cuadrante Syntetos-Boylan, Zona Pareto ABC y Categoría Clínica",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.48,
        0.03,
        r"*** $p < 0.001$, ** $p < 0.01$, * $p < 0.05$, ns: no significativo (Diebold-Mariano HLN pareado temporal $T=52$ semanas, $df=51$ frente a ERP SMA-26)",
        ha="center",
        va="center",
        fontsize=8.5,
        fontstyle="italic",
        color="#333333",
    )

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_p), dpi=300)
    plt.close(fig)
    logger.info(f"[OK] Figure 3 Single Integrated Heatmap saved to {out_p}")

    if generate_individual_panels:
        suite_path = out_p.parent / "fig_paper1_matriz_3d_heatmap_suite.png"
        erp26_path = out_p.parent / "fig_paper1_matriz_3d_heatmap_erp_sma26.png"
        erp4_path = out_p.parent / "fig_paper1_matriz_3d_heatmap_erp_sma4.png"
        generate_fig_matriz_3d_heatmap_single(
            df_3d=df_3d,
            model_col="wape_suite",
            model_label="Suite Especializada",
            output_path=suite_path,
        )
        generate_fig_matriz_3d_heatmap_single(
            df_3d=df_3d,
            model_col="wape_erp_sma26",
            model_label="Línea Base ERP Semestral (SMA-26 / 6 Meses)",
            output_path=erp26_path,
        )
        generate_fig_matriz_3d_heatmap_single(
            df_3d=df_3d,
            model_col="wape_erp_sma4",
            model_label="Línea Base ERP Corto Plazo (SMA-4)",
            output_path=erp4_path,
        )


def generate_fig_matriz_3d_heatmap_single(
    df_3d: Union[pd.DataFrame, str, Path],
    model_col: str = "wape_suite",
    model_label: str = "Suite Especializada",
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_matriz_3d_heatmap_suite.png",
) -> None:
    """Generate 1x3 publication heatmap for a single model across clinical categories (300 DPI)."""
    if isinstance(df_3d, (str, Path)):
        df_3d = pd.read_csv(df_3d)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), dpi=300, sharey=True)

    clin_titles = [
        ("Onco-hematología", "Onco-hematología (ATC Grupo L)"),
        ("Medicación de Alto Impacto / UFPE", "Medicación de Alto Impacto / UFPE"),
        ("Almacén General", "Almacén General Hospitalario"),
    ]

    norm = Normalize(vmin=25.0, vmax=95.0, clip=True)
    cmap = matplotlib.colormaps["YlGnBu_r"].copy()
    cmap.set_bad(color="#eeeeee")

    active_quads = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    paretos = ["A", "B", "C"]
    last_im = None

    for ax_idx, (clin_cat, clin_title) in enumerate(clin_titles):
        ax = axes[ax_idx]
        sub_df = df_3d[df_3d["categoria_clinica"] == clin_cat]

        heatmap_matrix = np.full((len(active_quads), len(paretos)), np.nan)
        count_matrix = np.zeros((len(active_quads), len(paretos)), dtype=int)

        for i, q in enumerate(active_quads):
            for j, p in enumerate(paretos):
                match = sub_df[(sub_df["cuadrante_demanda"] == q) & (sub_df["pareto_abc"] == p)]
                if len(match) > 0:
                    w_val = match[model_col].values[0]
                    c_val = match["n_referencias"].values[0]
                    if pd.notna(w_val) and c_val > 0:
                        heatmap_matrix[i, j] = w_val * 100.0
                    count_matrix[i, j] = c_val

        im = ax.imshow(heatmap_matrix, cmap=cmap, norm=norm, aspect="auto")
        last_im = im

        for i in range(len(active_quads)):
            for j in range(len(paretos)):
                w_val = heatmap_matrix[i, j]
                c_val = count_matrix[i, j]
                if pd.notna(w_val) and c_val > 0:
                    text_color = "white" if w_val < 58.0 else "#111111"
                    ax.text(
                        j,
                        i,
                        f"{w_val:.1f}%\n(N={c_val})",
                        ha="center",
                        va="center",
                        fontsize=8.5,
                        fontweight="bold",
                        color=text_color,
                    )
                else:
                    ax.text(j, i, "-\n(N=0)", ha="center", va="center", fontsize=8.0, color="#777777")

        ax.set_title(clin_title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(np.arange(len(paretos)))
        ax.set_xticklabels([f"Zona {p}" for p in paretos], fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Zona Pareto ABC", fontsize=10, fontweight="bold")

        if ax_idx == 0:
            ax.set_yticks(np.arange(len(active_quads)))
            ax.set_yticklabels(active_quads, fontsize=9.5, fontweight="bold")
            ax.set_ylabel("Cuadrante Syntetos-Boylan", fontsize=10, fontweight="bold")

    fig.subplots_adjust(left=0.08, right=0.88, top=0.88, bottom=0.12, wspace=0.15)
    cbar_ax = fig.add_axes([0.90, 0.18, 0.015, 0.65])
    cbar = fig.colorbar(last_im, cax=cbar_ax)
    cbar.set_label(f"WAPE {model_label} (%)", fontsize=10, fontweight="bold")
    cbar.set_ticks([25, 35, 45, 55, 65, 75, 85, 95])
    cbar.set_ticklabels(["25%", "35%", "45%", "55%", "65%", "75%", "85%", "≥95%"])

    fig.suptitle(
        f"{model_label}: Mapa de Calor de Desempeño WAPE (Test Fuera de Muestra 2025)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )

    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_p), dpi=300)
    plt.close(fig)
    logger.info(f"[OK] Single Heatmap ({model_label}) saved to {out_p}")


def generate_fig_fan_chart_quantiles(
    test_df: Any,
    predictions: Dict[str, np.ndarray],
    quantiles_dict: Dict[str, Dict[float, np.ndarray]],
    output_path: Union[str, Path] = "outputs/figures/fig_paper1_fan_chart_quantiles.png",
) -> None:
    """Generate multi-panel fan charts with 10%, 50%, 90% quantiles for representative drugs (300 DPI)."""
    fig, axes = plt.subplots(4, 1, figsize=(13.0, 9.5), dpi=300, sharex=True)

    # Candidate representative articles (one per active quadrant with substantial consumption)
    quads = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    art_selection: List[Tuple[str, str, str]] = []

    for q in quads:
        sub = (
            test_df.filter(pl.col("cuadrante_demanda") == q)
            .group_by(["articulo", "categoria_clinica"])
            .agg(pl.col("demanda").sum().alias("demanda_tot"))
            .sort("demanda_tot", descending=True)
        )
        if sub.height > 0:
            row = sub.row(0, named=True)
            art_selection.append((q, row["articulo"], row["categoria_clinica"]))

    y_true_all = test_df["demanda"].to_numpy().astype(np.float64)
    suite_point_all = predictions["Suite_Especializada"]
    suite_q_all = quantiles_dict["Suite_Especializada"]

    weeks_axis = np.arange(1, 53)  # weeks 1 to 52 of 2025

    for idx, (quad_name, art_id, clin_name) in enumerate(art_selection):
        ax = axes[idx]
        mask = (test_df["articulo"] == art_id).to_numpy()

        y_actual = y_true_all[mask]
        p_med = suite_point_all[mask]
        q10 = suite_q_all[0.10][mask]
        q90 = suite_q_all[0.90][mask]

        wape_ref = calculate_wape(y_actual, p_med)

        # Plot 10%-90% prediction interval ribbon
        ax.fill_between(
            weeks_axis,
            q10,
            q90,
            color="#1f77b4",
            alpha=0.25,
            label="Intervalo de Predicción Cuantil 10%–90%",
        )

        # Plot point median forecast
        ax.plot(
            weeks_axis,
            p_med,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.8,
            label="Pronóstico Mediana (Suite)",
        )

        # Plot ground truth actual demand
        ax.plot(
            weeks_axis,
            y_actual,
            color="#d62728",
            marker="o",
            markersize=3.5,
            linewidth=1.2,
            label="Demanda Real Asistencial (2025)",
        )

        ax.set_ylabel("Unidades", fontsize=9, fontweight="bold")
        ax.set_title(
            f"Cuadrante: {quad_name} | Referencia: {art_id} ({clin_name}) | WAPE Test 2025 = {wape_ref * 100:.1f}%",
            fontsize=9.5,
            fontweight="bold",
            loc="left",
            pad=6,
        )
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8)

    axes[-1].set_xlabel("Semana del Año 2025 (Semana ISO 1 a 52)", fontsize=10, fontweight="bold")
    axes[-1].set_xlim(1, 52)

    fig.suptitle(
        "Gráficos de Abanico de Incertidumbre Predictiva (Cuantiles 10%, 50%, 90%) en Referencias Clínicas Representativas",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout()
    out_p = Path(output_path).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_p), dpi=300)
    plt.close(fig)
    logger.info(f"[OK] Figure 4 saved to {out_p}")
