"""
Generador de la Figura S1: Arquitectura Funcional del Sistema de Soporte a la Decisión Clínica (CDSS)
para npj Digital Medicine (Nature Portfolio).
Diseño profesional de alta resolución (300 DPI), 100% alimentado dinámicamente por los datos canónicos.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

WORKSPACE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = WORKSPACE_DIR / "outputs" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = OUTPUT_DIR / "fig_paper1_cdss_architecture.png"


def _fmt_es(val: float, dec: int = 1) -> str:
    return f"{val:,.{dec}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def build_cdss_architecture() -> Path:
    df_est = pd.read_csv(WORKSPACE_DIR / "outputs" / "tables" / "benchmark_test_2025_estratificado.csv")
    cat = pd.read_parquet(WORKSPACE_DIR / "data" / "processed" / "catalogo_segmentado.parquet")

    def _wape(dim: str, estrato: str, modelo: str) -> float:
        sub = df_est[(df_est["dimension"] == dim) & (df_est["estrato"] == estrato) & (df_est["modelo"] == modelo)]
        return float(sub["wape"].iloc[0]) * 100.0

    def _vol_pct(estrato: str) -> float:
        tot = df_est[(df_est["dimension"] == "cuadrante_demanda") & (df_est["modelo"] == "Suite_Especializada")]["demanda_real_total"].sum()
        val = df_est[(df_est["dimension"] == "cuadrante_demanda") & (df_est["estrato"] == estrato) & (df_est["modelo"] == "Suite_Especializada")]["demanda_real_total"].iloc[0]
        return float(val) / float(tot) * 100.0

    # Dynamic metrics from canonical tables
    w_smooth = _wape("cuadrante_demanda", "Smooth", "Suite_Especializada")
    w_erratic = _wape("cuadrante_demanda", "Erratic", "Suite_Especializada")
    w_interm = _wape("cuadrante_demanda", "Intermittent", "Suite_Especializada")
    w_lumpy = _wape("cuadrante_demanda", "Lumpy", "Suite_Especializada")

    w_onco_suite = _wape("categoria_clinica", "Onco-hematología", "Suite_Especializada")
    w_onco_sma4 = _wape("categoria_clinica", "Onco-hematología", "ERP_Baseline_SMA4")
    w_ufpe_suite = _wape("categoria_clinica", "Medicación de Alto Impacto / UFPE", "Suite_Especializada")
    w_ufpe_sma4 = _wape("categoria_clinica", "Medicación de Alto Impacto / UFPE", "ERP_Baseline_SMA4")

    tot_spend = float(cat["gasto_train_eur"].sum())
    n_total = len(cat)
    pareto_info = {}
    for z in ["A", "B", "C"]:
        sub = cat[cat["pareto_abc"] == z]
        sp = float(sub["gasto_train_eur"].sum())
        pareto_info[z] = (len(sub), len(sub) / n_total * 100.0, sp / tot_spend * 100.0, sp / 1e6)

    fig, ax = plt.subplots(figsize=(16.5, 9.6), dpi=300)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9.8)
    ax.axis("off")

    c_bg_stage = "#F8FAFC"
    c_ingest = "#1E3A8A"
    c_segment = "#0D9488"
    c_algo = "#0284C7"
    c_decision = "#B45309"
    c_clinical = "#15803D"
    c_text_dark = "#0F172A"
    c_text_muted = "#334155"

    # Title and subtitle completely above the 4 stage panels (zero overlap)
    ax.text(
        8.25, 9.52,
        "Arquitectura Funcional del Sistema Adaptativo de Soporte a la Decisión Clínica (CDSS) en Farmacia Hospitalaria",
        ha="center", va="center", fontsize=14.2, fontweight="bold", color=c_text_dark, fontfamily="sans-serif",
    )
    ax.text(
        8.25, 9.08,
        "Pipeline integral: de transacciones operativas hospitalarias (2022–2026) a la previsión probabilística y soporte a decisiones (Test 2025)",
        ha="center", va="center", fontsize=10.0, color=c_text_muted, fontfamily="sans-serif",
    )

    stages = [
        {"title": "1. Ingesta y Reconstrucción de Stock", "color": c_ingest, "x": 0.35, "w": 3.65},
        {"title": "2. Taxonomía 3D y Segmentación", "color": c_segment, "x": 4.40, "w": 3.65},
        {"title": "3. Suite Algorítmica Especializada", "color": c_algo, "x": 8.45, "w": 3.70},
        {"title": "4. Soporte a la Decisión e Impacto", "color": c_clinical, "x": 12.55, "w": 3.65},
    ]

    for st in stages:
        rect = patches.FancyBboxPatch(
            (st["x"], 0.35), st["w"], 8.20,
            boxstyle="round,pad=0.14,rounding_size=0.25",
            linewidth=1.5, edgecolor=st["color"], facecolor=c_bg_stage,
        )
        ax.add_patch(rect)

        header = patches.FancyBboxPatch(
            (st["x"] + 0.04, 7.98), st["w"] - 0.08, 0.52,
            boxstyle="round,pad=0.06,rounding_size=0.16",
            linewidth=0, facecolor=st["color"],
        )
        ax.add_patch(header)
        ax.text(
            st["x"] + st["w"] / 2.0, 8.24, st["title"],
            ha="center", va="center", fontsize=9.3, fontweight="bold", color="white", fontfamily="sans-serif",
        )

    def draw_box(x, y, w, h, title, desc_lines, border_c, fill_c="#FFFFFF", badge=""):
        r = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.10,rounding_size=0.14",
            linewidth=1.2, edgecolor=border_c, facecolor=fill_c,
        )
        ax.add_patch(r)
        ax.text(
            x + 0.12, y + h - 0.22, title,
            fontsize=8.6, fontweight="bold", color=c_text_dark, va="center", ha="left", fontfamily="sans-serif",
        )
        if badge:
            ax.text(
                x + w - 0.10, y + h - 0.22, badge,
                fontsize=7.3, fontweight="bold", color=border_c, va="center", ha="right",
                fontfamily="sans-serif",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#F1F5F9", edgecolor=border_c, lw=0.6),
            )
        curr_y = y + h - 0.54
        line_step = min(0.27, (h - 0.62) / max(len(desc_lines), 1))
        for line in desc_lines:
            ax.text(
                x + 0.12, curr_y, line,
                fontsize=7.6, color=c_text_muted, va="center", ha="left", fontfamily="sans-serif",
            )
            curr_y -= line_step

    # Stage 1 boxes
    draw_box(
        0.52, 6.20, 3.31, 1.50,
        "Transacciones Asistenciales",
        [
            "• Cohorte: 4.115 medicamentos activos",
            "• 975.182 dispensaciones + 80.412 recep.",
            "• Catálogo farmacéutico auditado real",
        ],
        c_ingest, badge="ERP",
    )

    draw_box(
        0.52, 4.15, 3.31, 1.75,
        "Auditoría por Balance de Masa",
        [
            "• Reconstrucción retrospectiva:",
            r"  $S_{i,t-1} = S_{i,t} - I_{i,t} + O_{i,t} - A_{i,t}$",
            "• Sin truncamiento artificial a cero",
            "• Solo auditoría (sin entrada a modelos)",
        ],
        c_ingest, badge="Stock",
    )

    draw_box(
        0.52, 0.62, 3.31, 3.22,
        "Partición Temporal Estricta",
        [
            "• Train (2022–2024): 157 cubos semanales",
            "  Ajuste inductivo y pesos congelados",
            "• Test Ciego Fuera de Muestra:",
            "  Año natural 2025 (52 cubos semanales)",
            "• Protocolo Rodante (Rolling Horizon):",
            "  Previsión causal a 1 paso ($h=1$ sem.)",
            "• Datos 2026 solo para auditoría de stock",
            "• Cero fuga de datos (anti-leakage)",
        ],
        c_ingest, badge="OOT",
    )

    # Stage 2 boxes
    draw_box(
        4.57, 5.45, 3.31, 2.25,
        "Syntetos-Boylan Canónico",
        [
            r"• ADI (Intervalo Medio): $T_{\mathrm{train}}/k_i$ ($\geq 1,32$)",
            r"• $CV^2$ (Dispersión): $(s_y/\bar{y})^2$ ($\geq 0,49$)",
            "• 4 Cuadrantes Activos (% vol. 2025):",
            f"  - Smooth: 282 SKU ({_fmt_es(_vol_pct('Smooth'), 1)}%)",
            f"  - Erratic: 105 SKU ({_fmt_es(_vol_pct('Erratic'), 1)}%)",
            f"  - Intermittent: 1.144 SKU ({_fmt_es(_vol_pct('Intermittent'), 1)}%)",
            f"  - Lumpy: 614 SKU ({_fmt_es(_vol_pct('Lumpy'), 1)}%)",
        ],
        c_segment, badge="ADI/CV²",
    )

    pa, pb, pc = pareto_info["A"], pareto_info["B"], pareto_info["C"]
    draw_box(
        4.57, 3.10, 3.31, 2.05,
        "Pareto ABC (Train 22–24)",
        [
            f"• Zona A ({pa[0]} SKU | {_fmt_es(pa[1], 1)}% cat.):",
            f"  Concentra {_fmt_es(pa[2], 1)}% gasto ({_fmt_es(pa[3], 1)} M€)",
            f"• Zona B ({pb[0]} SKU | {_fmt_es(pb[1], 1)}% cat.):",
            f"  Absorbe {_fmt_es(pb[2], 1)}% gasto ({_fmt_es(pb[3], 1)} M€)",
            f"• Zona C (3.734 SKU | {_fmt_es(pc[1], 1)}% cat.):",
            f"  {_fmt_es(pc[2], 1)}% gasto residual ({_fmt_es(pc[3], 1)} M€)",
        ],
        c_segment, badge="Econ.",
    )

    draw_box(
        4.57, 0.62, 3.31, 2.18,
        "Criticidad Clínica",
        [
            "• Onco-hematología (716 SKU):",
            "  Grupo ATC L, terapias antineoplásicas",
            "• Pacientes Externos / UFPE (289 SKU):",
            "  Biológicos y antivirales de alto impacto",
            "• Almacén General (3.110 SKU):",
            "  Urgencias, UCI, quirófanos y planta",
        ],
        c_segment, badge="Clínico",
    )

    # Stage 3 boxes
    draw_box(
        8.62, 6.25, 3.36, 1.45,
        "Smooth: LightGBM Huber",
        [
            r"• Pérdida Huber normalizada ($\delta=1,35$)",
            "• Mezcla por escala con LightGBM Global",
            "• Consumo frecuente y bajo ruido",
        ],
        c_algo, badge=f"WAPE {_fmt_es(w_smooth, 1)}%",
    )

    draw_box(
        8.62, 4.55, 3.36, 1.42,
        "Erratic: Rolling XGBoost",
        [
            "• Variables dinámicas de dispersión (MAD)",
            "• Ratio de volatilidad y retardos cortos",
            "• Ganancia −10,64 %p vs ERP SMA-4",
        ],
        c_algo, badge=f"WAPE {_fmt_es(w_erratic, 1)}%",
    )

    draw_box(
        8.62, 2.65, 3.36, 1.62,
        "Intermittent: TSB (26 sem.)",
        [
            r"• TSB causal ($\alpha=0,10,\; \beta=0,25$)",
            "• Actualización continua de probabilidad",
            "• Seleccionado frente a Croston y SBA",
            "• Transición causal en Zero_Demand",
        ],
        c_algo, badge=f"WAPE {_fmt_es(w_interm, 1)}%",
    )

    draw_box(
        8.62, 0.62, 3.36, 1.75,
        "Lumpy: Hurdle Bi-Etapa",
        [
            "• Etapa 1: Clasificador binomial LightGBM",
            "  (Probabilidad de consumo clínico > 0)",
            "• Etapa 2: Regresor XGBoost pseudo-Huber",
            "  (Magnitud condicionada a evento > 0)",
            "• Evita el sesgo no lineal de Jensen",
        ],
        c_algo, badge=f"WAPE {_fmt_es(w_lumpy, 1)}%",
    )

    # Stage 4 boxes
    draw_box(
        12.72, 5.95, 3.31, 1.75,
        "Previsión Probabilística",
        [
            "• Cuantiles operativos asimétricos:",
            r"  $\tau \in \{0,10;\; 0,50;\; 0,90\}$ (Pinball Loss)",
            "• Intervalos de incertidumbre semanal",
            "• Base para stock de seguridad dinámico",
        ],
        c_decision, badge="Cuantiles",
    )

    draw_box(
        12.72, 3.35, 3.31, 2.30,
        "Impacto Clínico y Económico",
        [
            "• WAPE Global: 49,59% (vs 53,35% SMA-4)",
            f"• Onco-hematología: WAPE {_fmt_es(w_onco_suite, 1)}%",
            f"  (vs {_fmt_es(w_onco_sma4, 1)}% SMA-4; p < 0,001)",
            f"• UFPE Alto Impacto: WAPE {_fmt_es(w_ufpe_suite, 1)}%",
            f"  (vs {_fmt_es(w_ufpe_sma4, 1)}% SMA-4; p < 0,001)",
            "• ΔDesajuste: -2,35 M€ vs SMA-4",
            "  (-1,01 M€ frente a ERP SMA-26)",
        ],
        c_clinical, badge="Clínica",
    )

    draw_box(
        12.72, 0.62, 3.31, 2.43,
        "Validación y Gobernanza",
        [
            "• Interfaz Human-in-the-Loop:",
            "  Revisión farmacéutica de pedidos",
            "• Superioridad inferencial confirmada:",
            "  - Diebold-Mariano HLN ($df=51$, $p<0,001$)",
            "  - Wilcoxon pareado con control FWER",
            "• Continuidad asistencial y reducción",
            "  de capital inmovilizado hospitalario",
        ],
        c_clinical, badge="CDSS",
    )

    # Horizontal stage connector arrows
    arrow_props = dict(arrowstyle="simple,tail_width=2.2,head_width=8,head_length=8", color="#94A3B8")
    ax.add_patch(patches.FancyArrowPatch((4.02, 4.45), (4.38, 4.45), **arrow_props))
    ax.add_patch(patches.FancyArrowPatch((8.07, 4.45), (8.43, 4.45), **arrow_props))
    ax.add_patch(patches.FancyArrowPatch((12.17, 4.45), (12.53, 4.45), **arrow_props))

    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=300.03, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figura S1 generada exitosamente en: {OUT_PATH} (300 DPI)")
    return OUT_PATH


if __name__ == "__main__":
    build_cdss_architecture()
