"""
Generador de la Figura S2 Compuesta (Panel A: Plano Estocástico Syntetos-Boylan real,
Panel B: Curva de Lorenz / Pareto ABC empírica) para npj Digital Medicine (300 DPI).
100% basada en datos empíricos reales de data/processed/catalogo_segmentado.parquet
y outputs/tables/benchmark_test_2025_estratificado.csv (cero datos sintéticos).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = WORKSPACE_DIR / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUTPUT_DIR / "fig_paper1_syntetos_pareto_composite.png"


def _fmt_es(val: float, dec: int = 1) -> str:
    return f"{val:,.{dec}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def build_composite_figure() -> Path:
    cat = pd.read_parquet(WORKSPACE_DIR / "data" / "processed" / "catalogo_segmentado.parquet")
    df_est = pd.read_csv(WORKSPACE_DIR / "outputs" / "tables" / "benchmark_test_2025_estratificado.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 6.2), dpi=300)

    # -------------------------------------------------------------
    # Panel A: Real Empirical Syntetos-Boylan Plane (ADI vs CV^2)
    # -------------------------------------------------------------
    adi_cutoff = 1.32
    cv2_cutoff = 0.49
    x_max_view = 6.0
    y_max_view = 3.5

    tot_vol_2025 = float(
        df_est[(df_est["dimension"] == "cuadrante_demanda") & (df_est["modelo"] == "Suite_Especializada")][
            "demanda_real_total"
        ].sum()
    )

    quad_specs = [
        ("Smooth", "#0284C7", 0.55, 16),
        ("Erratic", "#F59E0B", 0.65, 18),
        ("Intermittent", "#10B981", 0.45, 14),
        ("Lumpy", "#EF4444", 0.45, 14),
    ]

    active = cat[cat["cuadrante_demanda"] != "Zero_Demand"].copy()
    n_outside = int(((active["adi"] > x_max_view) | (active["cv2"] > y_max_view)).sum())

    for q_name, color, alpha, sz in quad_specs:
        sub = active[active["cuadrante_demanda"] == q_name]
        n_q = len(sub)
        vol_q = float(
            df_est[
                (df_est["dimension"] == "cuadrante_demanda")
                & (df_est["estrato"] == q_name)
                & (df_est["modelo"] == "Suite_Especializada")
            ]["demanda_real_total"].iloc[0]
        )
        pct_v = vol_q / tot_vol_2025 * 100.0
        in_view = sub[(sub["adi"] <= x_max_view) & (sub["cv2"] <= y_max_view)]
        n_str = f"{n_q:,}".replace(",", ".")
        ax1.scatter(
            in_view["adi"],
            in_view["cv2"],
            color=color,
            alpha=alpha,
            s=sz,
            edgecolors="none",
            label=f"{q_name} (N={n_str} | {_fmt_es(pct_v, 1)}% vol.)",
        )

    # Canonical threshold dividers
    ax1.axvline(adi_cutoff, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.85)
    ax1.axhline(cv2_cutoff, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.85)

    # Subtle background quadrant shading
    ax1.axvspan(0.72, adi_cutoff, 0, cv2_cutoff / y_max_view, color="#F0F9FF", alpha=0.45, zorder=-1)
    ax1.axvspan(0.72, adi_cutoff, cv2_cutoff / y_max_view, 1, color="#FEF3C7", alpha=0.35, zorder=-1)
    ax1.axvspan(adi_cutoff, x_max_view, 0, cv2_cutoff / y_max_view, color="#ECFDF5", alpha=0.35, zorder=-1)
    ax1.axvspan(adi_cutoff, x_max_view, cv2_cutoff / y_max_view, 1, color="#FEF2F2", alpha=0.35, zorder=-1)

    # Quadrant labels inside clean translucent pills (zero clipping on left spine)
    pill = lambda ec: dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ec, alpha=0.92, lw=0.7)
    ax1.text(
        1.14, 0.24, "SMOOTH\nLightGBM Huber",
        fontsize=6.8, fontweight="bold", color="#0369A1", ha="center", va="center", bbox=pill("#0284C7"),
    )
    ax1.text(
        1.14, 2.85, "ERRATIC\nRolling XGBoost",
        fontsize=6.8, fontweight="bold", color="#B45309", ha="center", va="center", bbox=pill("#F59E0B"),
    )
    ax1.text(
        3.65, 0.29, "INTERMITTENT\nTSB (26 sem.)",
        fontsize=7.8, fontweight="bold", color="#047857", ha="center", va="center", bbox=pill("#10B981"),
    )
    ax1.text(
        3.65, 2.45, "LUMPY\nHurdle Bi-Etapa",
        fontsize=7.8, fontweight="bold", color="#B91C1C", ha="center", va="center", bbox=pill("#EF4444"),
    )

    ax1.set_xlim(0.72, x_max_view)
    ax1.set_ylim(0, y_max_view)
    ax1.set_xlabel(r"Intervalo Medio de Demanda ($\mathrm{ADI} = T_{\mathrm{train}} / k_i$)", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.set_ylabel(r"Coeficiente de Variación al Cuadrado ($CV^2$)", fontsize=10, fontweight="bold", color="#0F172A")
    ax1.set_title(
        r"$\mathbf{a}$  Plano Estocástico Empírico Syntetos-Boylan (N = 2.145 activas)",
        fontsize=11, fontweight="bold", color="#0F172A", loc="left", pad=10,
    )
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    n_out_str = f"{n_outside:,}".replace(",", ".")
    ax1.text(
        0.985, 0.018,
        f"Ventana: ADI ≤ 6,0 y CV² ≤ 3,5 ({n_out_str} referencias extremas fuera de rango)",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.7, fontstyle="italic", color="#334155",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.82),
    )
    ax1.grid(True, linestyle=":", alpha=0.5)

    # -------------------------------------------------------------
    # Panel B: Real Empirical Lorenz Curve & Pareto ABC (4.115 SKUs)
    # -------------------------------------------------------------
    spend_sorted = np.sort(cat["gasto_train_eur"].fillna(0.0).to_numpy(dtype=float))[::-1]
    n_total = len(spend_sorted)
    tot_spend = float(spend_sorted.sum())

    pct_items = np.concatenate([[0.0], np.arange(1, n_total + 1) / n_total * 100.0])
    pct_spend = np.concatenate([[0.0], np.cumsum(spend_sorted) / tot_spend * 100.0])

    # Exact empirical Pareto cutoffs from catalogo_segmentado.parquet
    n_a = int((cat["pareto_abc"] == "A").sum())
    n_b = int((cat["pareto_abc"] == "B").sum())
    n_c = int((cat["pareto_abc"] == "C").sum())
    sp_a = float(cat.loc[cat["pareto_abc"] == "A", "gasto_train_eur"].sum())
    sp_b = float(cat.loc[cat["pareto_abc"] == "B", "gasto_train_eur"].sum())
    sp_c = float(cat.loc[cat["pareto_abc"] == "C", "gasto_train_eur"].sum())

    x_a = n_a / n_total * 100.0
    y_a = sp_a / tot_spend * 100.0
    x_ab = (n_a + n_b) / n_total * 100.0
    y_ab = (sp_a + sp_b) / tot_spend * 100.0

    ax2.plot(pct_items, pct_spend, color="#006699", linewidth=2.2, label="Curva de Lorenz Empírica (Gasto Train 2022–2024)")
    ax2.plot([0, 100], [0, 100], color="#94A3B8", linestyle="--", linewidth=1.2, label="Línea de Equidistribución")

    # Zone shading
    m_a = pct_items <= x_a
    m_b = (pct_items >= x_a) & (pct_items <= x_ab)
    m_c = pct_items >= x_ab
    ax2.fill_between(
        pct_items[m_a], pct_spend[m_a], color="#FCA5A5", alpha=0.38,
        label=f"Zona A ({_fmt_es(x_a, 1)}% SKU | {_fmt_es(y_a, 1)}% gasto)",
    )
    ax2.fill_between(
        pct_items[m_b], pct_spend[m_b], color="#FDE68A", alpha=0.40,
        label=f"Zona B ({_fmt_es(n_b / n_total * 100.0, 1)}% SKU | {_fmt_es(sp_b / tot_spend * 100.0, 1)}% gasto)",
    )
    ax2.fill_between(
        pct_items[m_c], pct_spend[m_c], color="#A7F3D0", alpha=0.25,
        label=f"Zona C ({_fmt_es(n_c / n_total * 100.0, 1)}% SKU | {_fmt_es(sp_c / tot_spend * 100.0, 1)}% gasto)",
    )

    # Guide lines & clean arrowed callouts (zero overlap with blue curve)
    ax2.axvline(x_a, color="#DC2626", linestyle=":", linewidth=1.1)
    ax2.axhline(y_a, color="#DC2626", linestyle=":", linewidth=1.1)
    ax2.plot(x_a, y_a, "o", color="#DC2626", markersize=6.5, zorder=5)
    ax2.annotate(
        f"Zona A: {_fmt_es(x_a, 1)}% SKU ({n_a})\n{_fmt_es(y_a, 1)}% gasto ({_fmt_es(sp_a / 1e6, 1)} M€)",
        xy=(x_a, y_a),
        xytext=(18.0, 68.0),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.1),
        fontsize=8.2, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5", edgecolor="#DC2626", lw=0.7),
    )

    ax2.axvline(x_ab, color="#D97706", linestyle=":", linewidth=1.1)
    ax2.axhline(y_ab, color="#D97706", linestyle=":", linewidth=1.1)
    ax2.plot(x_ab, y_ab, "o", color="#D97706", markersize=6.5, zorder=5)
    ax2.annotate(
        f"Zonas A+B: {_fmt_es(x_ab, 1)}% SKU ({n_a + n_b})\n{_fmt_es(y_ab, 1)}% gasto ({_fmt_es((sp_a + sp_b) / 1e6, 1)} M€)",
        xy=(x_ab, y_ab),
        xytext=(24.0, 82.0),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1),
        fontsize=8.2, fontweight="bold", color="#B45309",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFFBEB", edgecolor="#D97706", lw=0.7),
    )

    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("Porcentaje Acumulado de Medicamentos (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax2.set_ylabel("Porcentaje Acumulado del Gasto Farmacéutico (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax2.set_title(
        r"$\mathbf{b}$  Curva de Lorenz Empírica y Pareto ABC (4.115 SKU; 109,9 M€)",
        fontsize=11, fontweight="bold", color="#0F172A", loc="left", pad=10,
    )
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.95, edgecolor="#CBD5E1")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300.03, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figura S2 compuesta empírica generada exitosamente en: {OUT_PATH} (300 DPI)")
    return OUT_PATH


if __name__ == "__main__":
    build_composite_figure()
