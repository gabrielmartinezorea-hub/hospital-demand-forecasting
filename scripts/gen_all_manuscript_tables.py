#!/usr/bin/env python3
import pandas as pd

df_tests = pd.read_csv("outputs/tables/tests_estadisticos_significacion.csv")
df_strat = pd.read_csv("outputs/tables/benchmark_test_2025_estratificado.csv")
df_global = pd.read_csv("outputs/tables/benchmark_test_2025_global.csv")

# -------------------------------------------------------------
# TABLE 1
# -------------------------------------------------------------
models_t1 = [
    ("Suite_Especializada", "Specialized Suite (Proposed Architecture)", "Suite Especializada (Arquitectura Propuesta)"),
    ("ERP_Baseline_SMA4", "Hospital ERP Baseline (SMA-4 Weeks)", "Línea Base ERP Hospitalario (SMA-4 Semanas)"),
    ("ERP_Baseline_SMA8", "Hospital ERP Baseline (SMA-8 Weeks)", "Línea Base ERP Hospitalario (SMA-8 Semanas)"),
    ("ERP_Baseline_SMA12", "Hospital ERP Baseline (SMA-12 Weeks)", "Línea Base ERP Hospitalario (SMA-12 Semanas)"),
    ("ERP_Baseline_SMA26", "Hospital ERP Baseline (SMA-26 Weeks / 6 Months)", "Línea Base ERP Hospitalario (SMA-26 Semanas / 6 Meses)"),
    ("LightGBM_Global", "Monolithic Global LightGBM Regressor", "Regresor LightGBM Global Monolítico"),
    ("Croston_Global", "Monolithic Global Croston Estimator", "Estimador Croston Global Monolítico"),
]

t1_tex_en = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Global Out-of-Time Predictive Benchmark (Calendar Year 2025, 52 Weeks, 4,115 SKUs, 213,980 Observations).}",
    r"\label{tab:table1_global_benchmark}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"Forecasting Model / Operational Architecture & WAPE (\%) & MAE (units) & RMSE (units) & Pinball Loss ($\tau=0.10$) & Pinball Loss ($\tau=0.50$) & Pinball Loss ($\tau=0.90$) \\",
    r"\midrule",
]
for m_id, m_en, _ in models_t1:
    r = df_global[df_global["modelo"] == m_id].iloc[0]
    w_str = f"\\textbf{{{r['wape']*100:.2f}\\%}}" if m_id == "Suite_Especializada" else f"{r['wape']*100:.2f}\\%"
    m_str = f"\\textbf{{{r['mae']:.2f}}}" if m_id == "Suite_Especializada" else f"{r['mae']:.2f}"
    rmse_str = f"\\textbf{{{r['rmse']:.2f}}}" if m_id == "LightGBM_Global" else f"{r['rmse']:.2f}"
    name_str = f"\\textbf{{{m_en}}}" if m_id == "Suite_Especializada" else m_en
    t1_tex_en.append(f"{name_str} & {w_str} & {m_str} & {rmse_str} & {r['pinball_0.1']:.2f} & {r['pinball_0.5']:.2f} & {r['pinball_0.9']:.2f} \\\\")
t1_tex_en.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Note}: MAE, RMSE, and pinball loss metrics are evaluated in basic physical dosage units (tablets, capsules, vials, ampoules). Chronological ordering reflects operational moving-average window expansion (SMA-4, SMA-8, SMA-12, SMA-26).}",
    r"\end{table}",
])

t1_md_en = [
    r"**Table 1: Global Out-of-Time Predictive Benchmark (Calendar Year 2025, 52 Weeks, 4,115 SKUs, 213,980 Observations).**  ",
    r"*Note*: MAE, RMSE, and pinball loss metrics are evaluated in basic physical dosage units (tablets, capsules, vials, ampoules). Chronological ordering reflects operational moving-average window expansion (SMA-4, SMA-8, SMA-12, SMA-26).",
    r"",
    r"| Forecasting Model / Operational Architecture | WAPE (%) | MAE (units) | RMSE (units) | Pinball Loss ($\tau=0.10$) | Pinball Loss ($\tau=0.50$) | Pinball Loss ($\tau=0.90$) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for m_id, m_en, _ in models_t1:
    r = df_global[df_global["modelo"] == m_id].iloc[0]
    w_str = f"**{r['wape']*100:.2f}%**" if m_id == "Suite_Especializada" else f"{r['wape']*100:.2f}%"
    m_str = f"**{r['mae']:.2f}**" if m_id == "Suite_Especializada" else f"{r['mae']:.2f}"
    rmse_str = f"**{r['rmse']:.2f}**" if m_id == "LightGBM_Global" else f"{r['rmse']:.2f}"
    name_str = f"**{m_en}**" if m_id == "Suite_Especializada" else m_en
    t1_md_en.append(f"| {name_str} | {w_str} | {m_str} | {rmse_str} | {r['pinball_0.1']:.2f} | {r['pinball_0.5']:.2f} | {r['pinball_0.9']:.2f} |")

t1_tex_es = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Benchmark Predictivo Global Fuera de Muestra (Año Natural 2025, 52 Semanas, 4.115 SKU, 213.980 Observaciones).}",
    r"\label{tab:table1_global_benchmark}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lcccccc}",
    r"\toprule",
    r"Modelo Predictivo / Arquitectura Operativa & WAPE (\%) & MAE (unidades) & RMSE (unidades) & Pinball Loss ($\tau=0.10$) & Pinball Loss ($\tau=0.50$) & Pinball Loss ($\tau=0.90$) \\",
    r"\midrule",
]
for m_id, _, m_es in models_t1:
    r = df_global[df_global["modelo"] == m_id].iloc[0]
    w_str = f"\\textbf{{{r['wape']*100:.2f}\\%}}" if m_id == "Suite_Especializada" else f"{r['wape']*100:.2f}\\%"
    m_str = f"\\textbf{{{r['mae']:.2f}}}" if m_id == "Suite_Especializada" else f"{r['mae']:.2f}"
    rmse_str = f"\\textbf{{{r['rmse']:.2f}}}" if m_id == "LightGBM_Global" else f"{r['rmse']:.2f}"
    name_str = f"\\textbf{{{m_es}}}" if m_id == "Suite_Especializada" else m_es
    t1_tex_es.append(f"{name_str} & {w_str} & {m_str} & {rmse_str} & {r['pinball_0.1']:.2f} & {r['pinball_0.5']:.2f} & {r['pinball_0.9']:.2f} \\\\")
t1_tex_es.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Nota}: Las métricas de MAE, RMSE y función de pérdida de pinball están expresadas en unidades posológicas físicas básicas (comprimidos, cápsulas, viales, ampollas). La ordenación cronológica refleja la expansión de ventanas móviles del ERP (SMA-4, SMA-8, SMA-12, SMA-26).}",
    r"\end{table}",
])

t1_md_es = [
    r"**Tabla 1: Benchmark Predictivo Global Fuera de Muestra (Año Natural 2025, 52 Semanas, 4.115 SKU, 213.980 Observaciones).**  ",
    r"*Nota*: Las métricas de MAE, RMSE y función de pérdida de pinball están expresadas en unidades posológicas físicas básicas (comprimidos, cápsulas, viales, ampollas). La ordenación cronológica refleja la expansión de ventanas móviles del ERP (SMA-4, SMA-8, SMA-12, SMA-26).",
    r"",
    r"| Modelo Predictivo / Arquitectura Operativa | WAPE (%) | MAE (unidades) | RMSE (unidades) | Pinball Loss ($\tau=0.10$) | Pinball Loss ($\tau=0.50$) | Pinball Loss ($\tau=0.90$) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for m_id, _, m_es in models_t1:
    r = df_global[df_global["modelo"] == m_id].iloc[0]
    w_str = f"**{r['wape']*100:.2f}%**" if m_id == "Suite_Especializada" else f"{r['wape']*100:.2f}%"
    m_str = f"**{r['mae']:.2f}**" if m_id == "Suite_Especializada" else f"{r['mae']:.2f}"
    rmse_str = f"**{r['rmse']:.2f}**" if m_id == "LightGBM_Global" else f"{r['rmse']:.2f}"
    name_str = f"**{m_es}**" if m_id == "Suite_Especializada" else m_es
    t1_md_es.append(f"| {name_str} | {w_str} | {m_str} | {rmse_str} | {r['pinball_0.1']:.2f} | {r['pinball_0.5']:.2f} | {r['pinball_0.9']:.2f} |")


# -------------------------------------------------------------
# TABLE 2: STRATIFIED BENCHMARK (EXPLICIT GAIN VS SMA-26 AND SMA-4)
# -------------------------------------------------------------
panels_t2 = [
    ("Panel A: Demand Quadrants", "Panel A: Cuadrantes de Demanda", [
        ("cuadrante_demanda", "Smooth", "Smooth Demand", "Demanda Regular (Smooth)"),
        ("cuadrante_demanda", "Erratic", "Erratic Demand", "Demanda Errática (Erratic)"),
        ("cuadrante_demanda", "Intermittent", "Intermittent Demand", "Demanda Intermitente (Intermittent)"),
        ("cuadrante_demanda", "Lumpy", "Lumpy Demand", "Demanda Lumpy"),
        ("cuadrante_demanda", "Zero_Demand", "Zero_Demand (Reactivated)", "Zero_Demand (Reactivados)"),
    ]),
    ("Panel B: Pareto Economic Tiers", "Panel B: Niveles Económicos de Pareto", [
        ("pareto_abc", "A", "Zone A (Top 80% Spend)", "Zona A (80% Gasto Acumulado)"),
        ("pareto_abc", "B", "Zone B (Next 15% Spend)", "Zona B (15% Gasto Siguiente)"),
        ("pareto_abc", "C", "Zone C (Residual 5% Spend)", "Zona C (5% Gasto Residual)"),
    ]),
    ("Panel C: Clinical Categories", "Panel C: Categorías Clínicas", [
        ("categoria_clinica", "Onco-hematología", "Onco-hematology (ATC Group L)", "Onco-hematología (Grupo ATC L)"),
        ("categoria_clinica", "Medicación de Alto Impacto / UFPE", "High-Impact Outpatient (UFPE)", "Pacientes Externos (UFPE)"),
        ("categoria_clinica", "Almacén General", "General Hospital Warehouse", "Almacén General Hospitalario"),
    ]),
]

def get_t2_row(dim, est):
    sub = df_strat[(df_strat["dimension"] == dim) & (df_strat["estrato"] == est)]
    n_ref = int(sub["n_referencias"].iloc[0])
    dem = float(sub["demanda_real_total"].iloc[0])
    w_suite = sub[sub["modelo"] == "Suite_Especializada"]["wape"].iloc[0] * 100
    w_sma4 = sub[sub["modelo"] == "ERP_Baseline_SMA4"]["wape"].iloc[0] * 100
    w_sma8 = sub[sub["modelo"] == "ERP_Baseline_SMA8"]["wape"].iloc[0] * 100
    w_sma12 = sub[sub["modelo"] == "ERP_Baseline_SMA12"]["wape"].iloc[0] * 100
    w_sma26 = sub[sub["modelo"] == "ERP_Baseline_SMA26"]["wape"].iloc[0] * 100
    w_lgb = sub[sub["modelo"] == "LightGBM_Global"]["wape"].iloc[0] * 100
    w_croston = sub[sub["modelo"] == "Croston_Global"]["wape"].iloc[0] * 100
    gain_sma26 = w_sma26 - w_suite
    gain_sma4 = w_sma4 - w_suite
    return n_ref, dem, w_suite, w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston, gain_sma26, gain_sma4

t2_tex_en = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Granular Out-of-Time Benchmark Stratified Across Demand Quadrants, Pareto Tiers, and Clinical Categories.}",
    r"\label{tab:table2_stratified_benchmark}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lccccccccccc}",
    r"\toprule",
    r"Analytical Stratum & References ($N$) & 2025 Demand (Units) & Specialized Suite WAPE (\%) & ERP SMA-4 WAPE (\%) & ERP SMA-8 WAPE (\%) & ERP SMA-12 WAPE (\%) & ERP SMA-26 WAPE (\%) & LightGBM Global WAPE (\%) & Croston Global WAPE (\%) & Gain ($\Delta$ vs SMA-26) & Gain ($\Delta$ vs SMA-4) \\",
    r"\midrule",
]
for p_en, _, items in panels_t2:
    t2_tex_en.append(f"\\multicolumn{{12}}{{l}}{{\\textbf{{{p_en}}}}} \\\\")
    for dim, est, name_en, _ in items:
        n_ref, dem, w_suite, w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston, g26, g4 = get_t2_row(dim, est)
        b_suite = f"\\textbf{{{w_suite:.2f}\\%}}" if w_suite <= min(w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston) else f"{w_suite:.2f}\\%"
        g26_str = f"\\textbf{{{g26:+.2f}\\%p}}" if g26 > 5.0 else f"{g26:+.2f}\\%p"
        g4_str = f"\\textbf{{{g4:+.2f}\\%p}}" if g4 > 5.0 else f"{g4:+.2f}\\%p"
        t2_tex_en.append(f"{name_en} & {n_ref:,} & {dem:,.1f} & {b_suite} & {w_sma4:.2f}\\% & {w_sma8:.2f}\\% & {w_sma12:.2f}\\% & {w_sma26:.2f}\\% & {w_lgb:.2f}\\% & {w_croston:.2f}\\% & {g26_str} & {g4_str} \\\\")
    t2_tex_en.append(r"\midrule")
t2_tex_en[-1] = r"\bottomrule"
t2_tex_en.extend([
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Note}: Demand volumes, MAE, and RMSE are evaluated in basic physical dosage units (tablets, capsules, vials, ampoules). Chronological ERP columns (SMA-4, SMA-8, SMA-12, SMA-26) contrast monthly to half-yearly heuristics. Gain columns report percentage point reduction in WAPE ($\text{WAPE}_{\text{base}} - \text{WAPE}_{\text{suite}}$) favoring the Specialized Suite against both the 6-month planning standard (SMA-26) and the 4-week operational rule (SMA-4). In Panel A, the 81.82\% WAPE in Zero\_Demand reflects 140,444 units demanded across 1,970 historically inactive items that experienced zero consumption during 2022--2024 and resumed activity in 2025. In Panel C, the Specialized Suite outperforms SMA-26 across all three clinical services: Onco-hematology (+1.30\%p), Outpatient UFPE (+3.74\%p), and General Warehouse (+3.12\%p).}",
    r"\end{table}",
])

t2_md_en = [
    r"**Table 2: Granular Out-of-Time Benchmark Stratified Across Demand Quadrants, Pareto Tiers, and Clinical Categories.**",
    r"",
    r"| Analytical Stratum | References ($N$) | 2025 Demand (Units) | Specialized Suite WAPE (%) | ERP SMA-4 WAPE (%) | ERP SMA-8 WAPE (%) | ERP SMA-12 WAPE (%) | ERP SMA-26 WAPE (%) | LightGBM Global WAPE (%) | Croston Global WAPE (%) | Gain ($\Delta$ vs SMA-26) | Gain ($\Delta$ vs SMA-4) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for p_en, _, items in panels_t2:
    t2_md_en.append(f"| **{p_en}** | | | | | | | | | | | |")
    for dim, est, name_en, _ in items:
        n_ref, dem, w_suite, w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston, g26, g4 = get_t2_row(dim, est)
        b_suite = f"**{w_suite:.2f}%**" if w_suite <= min(w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston) else f"{w_suite:.2f}%"
        g26_str = f"**{g26:+.2f}%p**" if g26 > 5.0 else f"{g26:+.2f}%p"
        g4_str = f"**{g4:+.2f}%p**" if g4 > 5.0 else f"{g4:+.2f}%p"
        t2_md_en.append(f"| {name_en} | {n_ref:,} | {dem:,.1f} | {b_suite} | {w_sma4:.2f}% | {w_sma8:.2f}% | {w_sma12:.2f}% | {w_sma26:.2f}% | {w_lgb:.2f}% | {w_croston:.2f}% | {g26_str} | {g4_str} |")

t2_tex_es = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Benchmark Granular Fuera de Muestra Estratificado por Cuadrantes de Demanda, Niveles de Pareto y Categorías Clínicas.}",
    r"\label{tab:table2_stratified_benchmark}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lccccccccccc}",
    r"\toprule",
    r"Estrato Analítico & Referencias ($N$) & Demanda 2025 (Unidades) & Suite Especializada WAPE (\%) & ERP SMA-4 WAPE (\%) & ERP SMA-8 WAPE (\%) & ERP SMA-12 WAPE (\%) & ERP SMA-26 WAPE (\%) & LightGBM Global WAPE (\%) & Croston Global WAPE (\%) & Ganancia ($\Delta$ vs SMA-26) & Ganancia ($\Delta$ vs SMA-4) \\",
    r"\midrule",
]
for _, p_es, items in panels_t2:
    t2_tex_es.append(f"\\multicolumn{{12}}{{l}}{{\\textbf{{{p_es}}}}} \\\\")
    for dim, est, _, name_es in items:
        n_ref, dem, w_suite, w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston, g26, g4 = get_t2_row(dim, est)
        b_suite = f"\\textbf{{{w_suite:.2f}\\%}}" if w_suite <= min(w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston) else f"{w_suite:.2f}\\%"
        g26_str = f"\\textbf{{{g26:+.2f}\\%p}}" if g26 > 5.0 else f"{g26:+.2f}\\%p"
        g4_str = f"\\textbf{{{g4:+.2f}\\%p}}" if g4 > 5.0 else f"{g4:+.2f}\\%p"
        t2_tex_es.append(f"{name_es} & {n_ref:,} & {dem:,.1f} & {b_suite} & {w_sma4:.2f}\\% & {w_sma8:.2f}\\% & {w_sma12:.2f}\\% & {w_sma26:.2f}\\% & {w_lgb:.2f}\\% & {w_croston:.2f}\\% & {g26_str} & {g4_str} \\\\")
    t2_tex_es.append(r"\midrule")
t2_tex_es[-1] = r"\bottomrule"
t2_tex_es.extend([
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Nota}: Los volúmenes de demanda, el MAE y el RMSE se evalúan en unidades físicas básicas de dosificación (comprimidos, cápsulas, viales, ampollas). Las columnas del ERP se ordenan cronológicamente (SMA-4, SMA-8, SMA-12, SMA-26). Las columnas de ganancia reportan la reducción en puntos porcentuales del WAPE ($\text{WAPE}_{\text{base}} - \text{WAPE}_{\text{suite}}$) frente al estándar semestral del hospital (SMA-26) y la regla mensual (SMA-4). En el Panel A, el WAPE del 81.82\% en Zero\_Demand refleja 140.444 unidades demandadas en 1.970 ítems históricamente inactivos que reanudaron consumo en 2025. En el Panel C, la Suite Especializada supera a SMA-26 en todos los servicios clínicos: Onco-hematología (+1.30\%p), Pacientes Externos UFPE (+3.74\%p) y Almacén General (+3.12\%p).}",
    r"\end{table}",
])

t2_md_es = [
    r"**Tabla 2: Benchmark Granular Fuera de Muestra Estratificado por Cuadrantes de Demanda, Niveles de Pareto y Categorías Clínicas.**",
    r"",
    r"| Estrato Analítico | Referencias ($N$) | Demanda 2025 (Unidades) | Suite Especializada WAPE (%) | ERP SMA-4 WAPE (%) | ERP SMA-8 WAPE (%) | ERP SMA-12 WAPE (%) | ERP SMA-26 WAPE (%) | LightGBM Global WAPE (%) | Croston Global WAPE (%) | Ganancia ($\Delta$ vs SMA-26) | Ganancia ($\Delta$ vs SMA-4) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
]
for _, p_es, items in panels_t2:
    t2_md_es.append(f"| **{p_es}** | | | | | | | | | | | |")
    for dim, est, _, name_es in items:
        n_ref, dem, w_suite, w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston, g26, g4 = get_t2_row(dim, est)
        b_suite = f"**{w_suite:.2f}%**" if w_suite <= min(w_sma4, w_sma8, w_sma12, w_sma26, w_lgb, w_croston) else f"{w_suite:.2f}%"
        g26_str = f"**{g26:+.2f}%p**" if g26 > 5.0 else f"{g26:+.2f}%p"
        g4_str = f"**{g4:+.2f}%p**" if g4 > 5.0 else f"{g4:+.2f}%p"
        t2_md_es.append(f"| {name_es} | {n_ref:,} | {dem:,.1f} | {b_suite} | {w_sma4:.2f}% | {w_sma8:.2f}% | {w_sma12:.2f}% | {w_sma26:.2f}% | {w_lgb:.2f}% | {w_croston:.2f}% | {g26_str} | {g4_str} |")


# -------------------------------------------------------------
# TABLE 4: STATISTICAL HYPOTHESIS TESTING (SYMMETRICAL PANELS A, B, C)
# -------------------------------------------------------------
strata_info_en = [
    ("Global", "Full Catalog", 4115),
    ("Activos_Total", "Active Catalog", 2145),
    ("Smooth", "Smooth Demand", 282),
    ("Erratic", "Erratic Demand", 105),
    ("Intermittent", "Intermittent Demand", 1144),
    ("Lumpy", "Lumpy Demand", 614),
    ("Zona_A", "Pareto Zone A", 134),
    ("Zona_B", "Pareto Zone B", 247),
    ("Zona_C", "Pareto Zone C", 3734),
    ("Onco-hematología", "Onco-hematology", 716),
    ("Medicación de Alto Impacto / UFPE", "Outpatient (UFPE)", 289),
    ("Almacén General", "General Warehouse", 3110),
]

strata_info_es = [
    ("Global", "Catálogo Completo", 4115),
    ("Activos_Total", "Catálogo Activo", 2145),
    ("Smooth", "Demanda Regular (Smooth)", 282),
    ("Erratic", "Demanda Errática (Erratic)", 105),
    ("Intermittent", "Demanda Intermitente (Intermittent)", 1144),
    ("Lumpy", "Demanda Lumpy", 614),
    ("Zona_A", "Pareto Zona A", 134),
    ("Zona_B", "Pareto Zona B", 247),
    ("Zona_C", "Pareto Zona C", 3734),
    ("Onco-hematología", "Onco-hematología", 716),
    ("Medicación de Alto Impacto / UFPE", "Pacientes Externos (UFPE)", 289),
    ("Almacén General", "Almacén General", 3110),
]

def format_p_tex(p):
    if p < 1e-15:
        base, exp = f"{p:.2e}".split("e")
        return f"${base} \\times 10^{{{int(exp)}}}$"
    elif p < 0.001:
        base, exp = f"{p:.2e}".split("e")
        return f"${base} \\times 10^{{{int(exp)}}}$"
    elif p >= 0.9999:
        return "$1.0000$"
    else:
        return f"${p:.4f}$"

def format_p_md(p):
    if p < 1e-15:
        return f"{p:.2e}"
    elif p < 0.001:
        return f"{p:.2e}"
    elif p >= 0.9999:
        return "1.0000"
    else:
        return f"{p:.4f}"

def format_dec_en(dec):
    if "Superioridad Significativa" in dec:
        return "Reject $H_0$ (Both Sig.)"
    elif "Significativo en Diebold-Mariano" in dec:
        return "Reject $H_0$ (DM Sig.)"
    elif "Significativo en Wilcoxon" in dec:
        return "Reject $H_0$ (Wilcoxon Sig.)"
    else:
        return "Fail to Reject $H_0$"

def format_dec_es(dec):
    if "Superioridad Significativa" in dec:
        return "Rechazar $H_0$ (Ambos Sig.)"
    elif "Significativo en Diebold-Mariano" in dec:
        return "Rechazo Parcial (DM Sig.)"
    elif "Significativo en Wilcoxon" in dec:
        return "Rechazo Parcial (Wilcoxon Sig.)"
    else:
        return "No Rechazar $H_0$"

t4_tex_en = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Inferential Hypothesis Testing Across Catalog Strata: Specialized Suite vs Hospital ERP Baselines (Diebold-Mariano HLN and Wilcoxon Signed-Rank Tests under FWER $p < 0.01$).}",
    r"\label{tab:table4_statistical_tests}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lcccccccccccc}",
    r"\toprule",
    r"Evaluation Stratum & $N$ & Base WAPE & Suite WAPE & $\Delta$ WAPE & Base MAE & Suite MAE & $\Delta$ MAE & Wilcoxon $W$ & $p$-value ($W$) & DM $S_{DM}^*$ & $p$-value (DM) & Decision $H_0$ ($\alpha=0.01$) \\",
    r"\midrule",
    r"\multicolumn{13}{l}{\textbf{Panel A: Specialized Suite vs Hospital ERP Baseline SMA-26 (6-Month Primary Planning Standard)}} \\",
]
sub26 = df_tests[df_tests["comparador"] == "ERP_Baseline_SMA26"]
for skey, sname, n in strata_info_en:
    r = sub26[sub26["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_tex_en.append(f"{sname} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_en.append(r"\midrule")
t4_tex_en.append(r"\multicolumn{13}{l}{\textbf{Panel B: Specialized Suite vs Hospital ERP Operational Heuristic SMA-4 (4-Week Moving Average)}} \\")
sub4 = df_tests[df_tests["comparador"] == "ERP_Baseline_SMA4"]
for skey, sname, n in strata_info_en:
    r = sub4[sub4["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_tex_en.append(f"{sname} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_en.append(r"\midrule")
t4_tex_en.append(r"\multicolumn{13}{l}{\textbf{Panel C: Complementary Model Contrasts (Selected Strata vs Intermediate ERP and Monolithic Baselines)}} \\")
comp_selection = [
    ("ERP_Baseline_SMA8", "Activos_Total", "Suite vs SMA-8 (Active Catalog)", 2145),
    ("ERP_Baseline_SMA8", "Erratic", "Suite vs SMA-8 (Erratic Demand)", 105),
    ("ERP_Baseline_SMA12", "Activos_Total", "Suite vs SMA-12 (Active Catalog)", 2145),
    ("ERP_Baseline_SMA12", "Erratic", "Suite vs SMA-12 (Erratic Demand)", 105),
    ("LightGBM_Global", "Global", "Suite vs Monolithic LightGBM (Full Catalog)", 4115),
    ("LightGBM_Global", "Erratic", "Suite vs Monolithic LightGBM (Erratic Demand)", 105),
    ("Croston_Global", "Global", "Suite vs Monolithic Croston (Full Catalog)", 4115),
    ("Croston_Global", "Intermittent", "Suite vs Monolithic Croston (Intermittent)", 1144),
]
for comp_name, skey, label, n in comp_selection:
    sub = df_tests[df_tests["comparador"] == comp_name]
    r = sub[sub["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_tex_en.append(f"{label} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_en.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Note}: All hypothesis tests evaluated across the 52 out-of-time weeks of 2025 ($T=52$). Positive $\Delta\text{WAPE} = \text{WAPE}_{\text{base}} - \text{WAPE}_{\text{suite}}$ and positive $\Delta\text{MAE} = \text{MAE}_{\text{base}} - \text{MAE}_{\text{suite}}$ denote predictive gains favoring the Specialized Suite. Inferential tests are one-tailed directional tests ($H_1: \text{Loss}(\text{Suite}) < \text{Loss}(\text{Base})$). Diebold-Mariano incorporates Harvey-Leybourne-Newbold (HLN) finite-sample correction ($df=51$). Formal significance threshold is set at family-wise error rate (FWER) $\alpha = 0.01$ under conservative Bonferroni correction ($\alpha_{\text{Bonf}} = 2.78 \times 10^{-4}$).}",
    r"\end{table}",
])

# Table 4 MD EN
t4_md_en = [
    r"**Table 4: Inferential Statistical Hypothesis Testing of Predictive Superiority (Diebold-Mariano HLN and Wilcoxon Signed-Rank Tests under FWER $p < 0.01$).**",
    r"",
    r"| Evaluation Stratum | References ($N$) | Periods ($T$) | Base WAPE (%) | Suite WAPE (%) | $\Delta$ WAPE (%p) | Base MAE (units) | Suite MAE (units) | $\Delta$ MAE | Wilcoxon $W$ | Wilcoxon $p$-value | DM HLN $S_{DM}^*$ | DM HLN $p$-value | Formal Decision ($\alpha=0.01$) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    r"| **Panel A: Specialized Suite vs Hospital ERP Baseline SMA-26 (6-Month Primary Planning Standard)** | | | | | | | | | | | | | |",
]
for skey, sname, n in strata_info_en:
    r = sub26[sub26["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_md_en.append(f"| {sname} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

t4_md_en.append(r"| **Panel B: Specialized Suite vs Hospital ERP Operational Heuristic SMA-4 (4-Week Moving Average)** | | | | | | | | | | | | | |")
for skey, sname, n in strata_info_en:
    r = sub4[sub4["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_md_en.append(f"| {sname} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

t4_md_en.append(r"| **Panel C: Complementary Model Contrasts (Selected Strata vs Intermediate ERP and Monolithic Baselines)** | | | | | | | | | | | | | |")
for comp_name, skey, label, n in comp_selection:
    sub = df_tests[df_tests["comparador"] == comp_name]
    r = sub[sub["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_en(r['decision_h0'])
    t4_md_en.append(f"| {label} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

# Table 4 TeX ES
t4_tex_es = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Contrastes de Hipótesis Estadísticas Inferenciales de Superioridad Predictiva a través de Estratos del Catálogo (Tests de Diebold-Mariano HLN y Wilcoxon bajo FWER $p < 0.01$).}",
    r"\label{tab:table4_statistical_tests}",
    r"\begin{adjustbox}{width=\textwidth}",
    r"\begin{tabular}{lcccccccccccc}",
    r"\toprule",
    r"Estrato de Evaluación & $N$ & WAPE Base & WAPE Suite & $\Delta$ WAPE & MAE Base & MAE Suite & $\Delta$ MAE & Wilcoxon $W$ & $p$-valor ($W$) & DM $S_{DM}^*$ & $p$-valor (DM) & Decisión $H_0$ ($\alpha=0.01$) \\",
    r"\midrule",
    r"\multicolumn{13}{l}{\textbf{Panel A: Suite Especializada vs Línea Base ERP Hospitalario SMA-26 (Estándar Semestral Primario de Planificación)}} \\",
]
for skey, sname, n in strata_info_es:
    r = sub26[sub26["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_tex_es.append(f"{sname} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_es.append(r"\midrule")
t4_tex_es.append(r"\multicolumn{13}{l}{\textbf{Panel B: Suite Especializada vs Heurística Operativa ERP Hospitalario SMA-4 (Media Móvil a 4 Semanas)}} \\")
for skey, sname, n in strata_info_es:
    r = sub4[sub4["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_tex_es.append(f"{sname} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_es.append(r"\midrule")
t4_tex_es.append(r"\multicolumn{13}{l}{\textbf{Panel C: Contrastes Complementarios (Estratos Seleccionados vs Líneas Base Intermedias y Modelos Monolíticos)}} \\")
comp_selection_es = [
    ("ERP_Baseline_SMA8", "Activos_Total", "Suite vs SMA-8 (Catálogo Activo)", 2145),
    ("ERP_Baseline_SMA8", "Erratic", "Suite vs SMA-8 (Demanda Errática)", 105),
    ("ERP_Baseline_SMA12", "Activos_Total", "Suite vs SMA-12 (Catálogo Activo)", 2145),
    ("ERP_Baseline_SMA12", "Erratic", "Suite vs SMA-12 (Demanda Errática)", 105),
    ("LightGBM_Global", "Global", "Suite vs LightGBM Monolítico (Catálogo Completo)", 4115),
    ("LightGBM_Global", "Erratic", "Suite vs LightGBM Monolítico (Demanda Errática)", 105),
    ("Croston_Global", "Global", "Suite vs Croston Monolítico (Catálogo Completo)", 4115),
    ("Croston_Global", "Intermittent", "Suite vs Croston Monolítico (Demanda Intermitente)", 1144),
]
for comp_name, skey, label, n in comp_selection_es:
    sub = df_tests[df_tests["comparador"] == comp_name]
    r = sub[sub["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}\\%p" if r['delta_wape_pct'] != 0 else "0.00\\%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_tex_es.append(f"{label} & {n:,} & {r['wape_base']*100:.2f}\\% & {r['wape_suite']*100:.2f}\\% & {dw_str} & {r['mae_base']:.2f} & {r['mae_suite']:.2f} & {dm_str} & {r['wilcoxon_stat']:,.1f} & {format_p_tex(r['wilcoxon_p_val'])} & {r['dm_hln_stat']:.4f} & {format_p_tex(r['dm_hln_p_val'])} & {dec} \\\\")

t4_tex_es.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{adjustbox}",
    r"\vspace{0.5em}",
    r"\raggedright\footnotesize{\textit{Nota}: Todos los contrastes de hipótesis fueron evaluados sobre las 52 semanas fuera de muestra de 2025 ($T=52$). Valores positivos de $\Delta\text{WAPE} = \text{WAPE}_{\text{base}} - \text{WAPE}_{\text{suite}}$ y de $\Delta\text{MAE} = \text{MAE}_{\text{base}} - \text{MAE}_{\text{suite}}$ denotan ganancias predictivas a favor de la Suite Especializada. Los contrastes inferenciales son unilaterales direccionales ($H_1: \text{Loss}(\text{Suite}) < \text{Loss}(\text{Base})$). El test de Diebold-Mariano incorpora la corrección de muestra finita de Harvey-Leybourne-Newbold (HLN) con $df=51$ grados de libertad. El umbral formal de significación se establece en una tasa de error por familia (FWER) $\alpha = 0.01$ bajo corrección conservadora de Bonferroni ($\alpha_{\text{Bonf}} = 2.78 \times 10^{-4}$).}",
    r"\end{table}",
])

# Table 4 MD ES
t4_md_es = [
    r"**Tabla 4: Contrastes de Hipótesis Estadísticas Inferenciales de Superioridad Predictiva (Tests de Diebold-Mariano HLN y Wilcoxon bajo FWER $p < 0.01$).**",
    r"",
    r"| Estrato de Evaluación | Referencias ($N$) | Periodos ($T$) | WAPE Base (%) | WAPE Suite (%) | $\Delta$ WAPE (%p) | MAE Base (unidades) | MAE Suite (unidades) | $\Delta$ MAE | Wilcoxon $W$ | $p$-valor Wilcoxon | DM HLN $S_{DM}^*$ | $p$-valor DM HLN | Decisión Formal $H_0$ ($\alpha=0.01$) |",
    r"| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    r"| **Panel A: Suite Especializada vs Línea Base ERP Hospitalario SMA-26 (Estándar Semestral Primario de Planificación)** | | | | | | | | | | | | | |",
]
for skey, sname, n in strata_info_es:
    r = sub26[sub26["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_md_es.append(f"| {sname} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

t4_md_es.append(r"| **Panel B: Suite Especializada vs Heurística Operativa ERP Hospitalario SMA-4 (Media Móvil a 4 Semanas)** | | | | | | | | | | | | | |")
for skey, sname, n in strata_info_es:
    r = sub4[sub4["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_md_es.append(f"| {sname} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

t4_md_es.append(r"| **Panel C: Contrastes Complementarios (Estratos Seleccionados vs Líneas Base Intermedias y Modelos Monolíticos)** | | | | | | | | | | | | | |")
for comp_name, skey, label, n in comp_selection_es:
    sub = df_tests[df_tests["comparador"] == comp_name]
    r = sub[sub["estrato"] == skey].iloc[0]
    dw_str = f"{r['delta_wape_pct']:+.2f}%p" if r['delta_wape_pct'] != 0 else "0.00%p"
    dm_str = f"{r['delta_mae']:+.2f}"
    dec = format_dec_es(r['decision_h0'])
    t4_md_es.append(f"| {label} | {n:,} | 52 | {r['wape_base']*100:.2f}% | {r['wape_suite']*100:.2f}% | {dw_str} | {r['mae_base']:.2f} | {r['mae_suite']:.2f} | {dm_str} | {r['wilcoxon_stat']:,.1f} | {format_p_md(r['wilcoxon_p_val'])} | {r['dm_hln_stat']:.4f} | {format_p_md(r['dm_hln_p_val'])} | {dec} |")

print("Successfully formatted all manuscript tables from canonical CSVs!")
