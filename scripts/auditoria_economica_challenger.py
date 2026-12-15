"""Independent Empirical Challenger Audit Script for Milestone 2.3 (Economic Impact).

This script performs independent, adversarial verification of all numerical claims,
spend aggregations, financial mismatch calculations, savings figures, and Top 5 SKUs
for Paper 1 (npj Digital Medicine).
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models.features import compute_semana_idx

TOTAL_SPEND_CLAIM = 46703440.73
SAVINGS_SMA4_GLOBAL_CLAIM = 2346055.93
SAVINGS_SMA4_PARETO_A_CLAIM = 1690213.88
SAVINGS_SMA26_PARETO_A_CLAIM = 761024.80
SAVINGS_SMA26_ERRATIC_CLAIM = 156126.10

def run_empirical_audit():
    print("=" * 80)
    print("CHALLENGER 1: INDEPENDENT NUMERICAL EMPIRICAL VERIFICATION AUDIT")
    print("=" * 80)

    # 1. Verify Raw Test Data Spend from transacciones_normalizadas.parquet
    print("\n--- STEP 1: VERIFY RAW TEST DATA SPEND ---")
    tx_path = Path("data/processed/transacciones_normalizadas.parquet")
    cat_path = Path("data/processed/catalogo_segmentado.parquet")
    preds_path = Path("data/processed/predicciones_test_2025.parquet")

    df_tx = pl.read_parquet(tx_path)
    df_cat = pl.read_parquet(cat_path)

    # Filter transactions for 2025 SALIDA_ASISTENCIAL
    start_dt = date(2022, 1, 1)
    end_dt = date(2025, 12, 31)
    test_start_dt = date(2025, 1, 1)

    filtered_tx = df_tx.filter(
        (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
        & (pl.col("fecha") >= start_dt)
        & (pl.col("fecha") <= end_dt)
    )

    # Map weekly indices
    tx_art_col = "articulo_raw" if "articulo_raw" in filtered_tx.columns else "articulo"
    tx_weekly = (
        filtered_tx.with_columns(
            compute_semana_idx(pl.col("fecha"), start_dt).alias("semana_idx"),
            pl.col("cantidad_principal").abs().cast(pl.Float64).alias("demanda_semanal"),
        )
        .group_by([pl.col(tx_art_col).alias("articulo"), "semana_idx"])
        .agg(pl.col("demanda_semanal").sum().alias("demanda"))
    )

    # Test weeks are 157 to 208
    tx_test = tx_weekly.filter((pl.col("semana_idx") >= 157) & (pl.col("semana_idx") <= 208))

    cat_art_col = "articulo_raw" if "articulo_raw" in df_cat.columns else "articulo"
    cat_costs = df_cat.select([pl.col(cat_art_col).alias("articulo"), pl.col("coste_medio_unitario")])
    tx_test_with_cost = tx_test.join(cat_costs, on="articulo", how="left")

    raw_test_spend = float(
        tx_test_with_cost.select(
            (pl.col("demanda") * pl.col("coste_medio_unitario")).sum()
        ).item()
    )
    print(f"Direct raw transactions 2025 test spend: {raw_test_spend:.2f} €")
    assert np.isclose(raw_test_spend, TOTAL_SPEND_CLAIM, atol=0.01), (
        f"Raw test spend mismatch: {raw_test_spend} vs claimed {TOTAL_SPEND_CLAIM}"
    )
    print(f"  [PASS] Raw transactions spend matches {TOTAL_SPEND_CLAIM:,.2f} € exactly!")

    # 2. Verify spend and row-level calculations in predicciones_test_2025.parquet
    print("\n--- STEP 2: VERIFY PREDICTIONS DATASET ROW-LEVEL CALCULATIONS ---")
    df_preds = pl.read_parquet(preds_path).to_pandas()
    assert len(df_preds) == 4115 * 52, f"Expected 213,980 rows, got {len(df_preds)}"
    assert df_preds["articulo"].nunique() == 4115, "Expected 4,115 unique articles"
    assert df_preds["semana_idx"].nunique() == 52, "Expected 52 weeks"

    # Compute row-level spend and mismatches
    df_preds["spend"] = df_preds["demanda"] * df_preds["coste_medio_unitario"]
    preds_total_spend = df_preds["spend"].sum()
    print(f"Predictions table total spend: {preds_total_spend:.2f} €")
    assert np.isclose(preds_total_spend, TOTAL_SPEND_CLAIM, atol=0.01), (
        f"Predictions total spend mismatch: {preds_total_spend} vs claimed {TOTAL_SPEND_CLAIM}"
    )
    print(f"  [PASS] Predictions table spend matches {TOTAL_SPEND_CLAIM:,.2f} € exactly!")

    # Mismatches
    df_preds["m_suite"] = df_preds["coste_medio_unitario"] * np.abs(df_preds["demanda"] - df_preds["Suite_Especializada"])
    df_preds["m_sma26"] = df_preds["coste_medio_unitario"] * np.abs(df_preds["demanda"] - df_preds["ERP_Baseline_SMA26"])
    df_preds["m_sma4"] = df_preds["coste_medio_unitario"] * np.abs(df_preds["demanda"] - df_preds["ERP_Baseline_SMA4"])

    m_suite_global = df_preds["m_suite"].sum()
    m_sma26_global = df_preds["m_sma26"].sum()
    m_sma4_global = df_preds["m_sma4"].sum()

    print(f"Global Mismatch Suite: {m_suite_global:.2f} €")
    print(f"Global Mismatch SMA-26: {m_sma26_global:.2f} €")
    print(f"Global Mismatch SMA-4: {m_sma4_global:.2f} €")

    global_savings_vs_sma4 = m_sma4_global - m_suite_global
    print(f"Global Savings vs SMA-4: {global_savings_vs_sma4:.2f} € (Claim: {SAVINGS_SMA4_GLOBAL_CLAIM:.2f} €)")
    assert np.isclose(global_savings_vs_sma4, SAVINGS_SMA4_GLOBAL_CLAIM, atol=0.01), (
        f"Global savings vs SMA-4 mismatch: {global_savings_vs_sma4} vs {SAVINGS_SMA4_GLOBAL_CLAIM}"
    )
    print("  [PASS] Global savings vs SMA-4 verified!")

    # 3. Verify Strata Conservation
    print("\n--- STEP 3: VERIFY STRATA CONSERVATION INVARIANTS ---")

    # Pareto ABC
    pareto_spend = df_preds.groupby("pareto_abc")["spend"].sum()
    print("Spend by Pareto ABC:")
    for p, s in pareto_spend.items():
        print(f"  Pareto {p}: {s:,.2f} € ({s/preds_total_spend*100:.2f}%)")
    sum_pareto = pareto_spend.sum()
    assert np.isclose(sum_pareto, preds_total_spend, atol=0.01), f"Pareto sum mismatch: {sum_pareto}"
    print(f"  [PASS] Pareto sum equals total spend ({sum_pareto:.2f} €)!")

    # Clinical Categories
    clinical_spend = df_preds.groupby("categoria_clinica")["spend"].sum()
    print("Spend by Clinical Category:")
    for c, s in clinical_spend.items():
        print(f"  {c}: {s:,.2f} € ({s/preds_total_spend*100:.2f}%)")
    sum_clinical = clinical_spend.sum()
    assert np.isclose(sum_clinical, preds_total_spend, atol=0.01), f"Clinical sum mismatch: {sum_clinical}"
    print(f"  [PASS] Clinical sum equals total spend ({sum_clinical:.2f} €)!")

    # Demand Quadrants
    quadrant_spend = df_preds.groupby("cuadrante_demanda")["spend"].sum()
    print("Spend by Demand Quadrant:")
    for q, s in quadrant_spend.items():
        print(f"  {q}: {s:,.2f} € ({s/preds_total_spend*100:.2f}%)")
    sum_quadrant = quadrant_spend.sum()
    assert np.isclose(sum_quadrant, preds_total_spend, atol=0.01), f"Quadrant sum mismatch: {sum_quadrant}"
    print(f"  [PASS] Quadrant sum equals total spend ({sum_quadrant:.2f} €)!")

    # 3D Matrix cells
    df_preds["cell_3d"] = (
        df_preds["cuadrante_demanda"] + " | " +
        "Zona " + df_preds["pareto_abc"] + " | " +
        df_preds["categoria_clinica"]
    )
    cell_spend = df_preds.groupby("cell_3d")["spend"].sum()
    sum_3d = cell_spend.sum()
    assert np.isclose(sum_3d, preds_total_spend, atol=0.01), f"3D cell sum mismatch: {sum_3d}"
    print(f"  [PASS] 3D matrix cells sum equals total spend ({sum_3d:.2f} €) across {len(cell_spend)} active cells!")

    # 4. Verify Master Table impacto_economico_test_2025.csv Reconciliations
    print("\n--- STEP 4: VERIFY MASTER TABLE impacto_economico_test_2025.csv ---")
    table_path = Path("outputs/tables/impacto_economico_test_2025.csv")
    df_tab = pd.read_csv(table_path)

    # Check Global row
    row_global = df_tab[df_tab["dimension"] == "global"].iloc[0]
    assert np.isclose(row_global["gasto_real_2025_eur"], preds_total_spend, atol=0.01)
    assert np.isclose(row_global["desajuste_suite_eur"], m_suite_global, atol=0.01)
    assert np.isclose(row_global["desajuste_erp_sma26_eur"], m_sma26_global, atol=0.01)
    assert np.isclose(row_global["desajuste_erp_sma4_eur"], m_sma4_global, atol=0.01)
    assert np.isclose(row_global["delta_eur_vs_sma4"], SAVINGS_SMA4_GLOBAL_CLAIM, atol=0.01)
    print("  [PASS] Table global row matches row-level aggregations exactly!")

    # Check Pareto Zona A savings
    row_pareto_a = df_tab[(df_tab["dimension"] == "pareto_abc") & (df_tab["estrato"] == "Zona A")].iloc[0]
    sub_a = df_preds[df_preds["pareto_abc"] == "A"]
    calc_pareto_a_sma4_savings = sub_a["m_sma4"].sum() - sub_a["m_suite"].sum()
    calc_pareto_a_sma26_savings = sub_a["m_sma26"].sum() - sub_a["m_suite"].sum()

    print(f"Pareto A Savings vs SMA-4: {calc_pareto_a_sma4_savings:.2f} € (Claim: {SAVINGS_SMA4_PARETO_A_CLAIM:.2f} €)")
    print(f"Pareto A Savings vs SMA-26: {calc_pareto_a_sma26_savings:.2f} € (Claim: {SAVINGS_SMA26_PARETO_A_CLAIM:.2f} €)")
    assert np.isclose(calc_pareto_a_sma4_savings, SAVINGS_SMA4_PARETO_A_CLAIM, atol=0.01)
    assert np.isclose(calc_pareto_a_sma26_savings, SAVINGS_SMA26_PARETO_A_CLAIM, atol=0.01)
    assert np.isclose(row_pareto_a["delta_eur_vs_sma4"], SAVINGS_SMA4_PARETO_A_CLAIM, atol=0.01)
    assert np.isclose(row_pareto_a["delta_eur_vs_sma26"], SAVINGS_SMA26_PARETO_A_CLAIM, atol=0.01)
    print("  [PASS] Pareto Zona A savings vs SMA-4 and SMA-26 verified!")

    # Check Erratic demand savings vs SMA-26
    row_erratic = df_tab[(df_tab["dimension"] == "cuadrante_demanda") & (df_tab["estrato"] == "Erratic")].iloc[0]
    sub_erratic = df_preds[df_preds["cuadrante_demanda"] == "Erratic"]
    calc_erratic_sma26_savings = sub_erratic["m_sma26"].sum() - sub_erratic["m_suite"].sum()

    print(f"Erratic Savings vs SMA-26: {calc_erratic_sma26_savings:.2f} € (Claim: {SAVINGS_SMA26_ERRATIC_CLAIM:.2f} €)")
    assert np.isclose(calc_erratic_sma26_savings, SAVINGS_SMA26_ERRATIC_CLAIM, atol=0.01)
    assert np.isclose(row_erratic["delta_eur_vs_sma26"], SAVINGS_SMA26_ERRATIC_CLAIM, atol=0.01)
    print("  [PASS] Erratic demand savings vs SMA-26 verified!")

    # Check each dimension sums in table
    for dim in ["pareto_abc", "categoria_clinica", "cuadrante_demanda"]:
        sub_tab = df_tab[df_tab["dimension"] == dim]
        sum_spend_tab = sub_tab["gasto_real_2025_eur"].sum()
        sum_m_suite_tab = sub_tab["desajuste_suite_eur"].sum()
        sum_m_sma26_tab = sub_tab["desajuste_erp_sma26_eur"].sum()
        sum_m_sma4_tab = sub_tab["desajuste_erp_sma4_eur"].sum()

        assert np.isclose(sum_spend_tab, TOTAL_SPEND_CLAIM, atol=0.05), f"{dim} spend sum mismatch in table: {sum_spend_tab}"
        assert np.isclose(sum_m_suite_tab, m_suite_global, atol=0.05), f"{dim} m_suite sum mismatch in table: {sum_m_suite_tab}"
        assert np.isclose(sum_m_sma26_tab, m_sma26_global, atol=0.05), f"{dim} m_sma26 sum mismatch in table: {sum_m_sma26_tab}"
        assert np.isclose(sum_m_sma4_tab, m_sma4_global, atol=0.05), f"{dim} m_sma4 sum mismatch in table: {sum_m_sma4_tab}"
        print(f"  [PASS] Dimension '{dim}' in master table strictly conserves spend and mismatches!")

    # 5. Verify Top 5 SKUs
    print("\n--- STEP 5: VERIFY TOP 5 SKUS RANKING AND EXACT SAVINGS ---")
    top_path = Path("outputs/tables/top_skus_ahorro_economico_2025.csv")
    df_top = pd.read_csv(top_path)
    assert len(df_top) == 5, f"Expected 5 SKUs, got {len(df_top)}"

    # Re-calculate SKU-level savings independently from df_preds
    sku_agg = df_preds.groupby("articulo").agg(
        total_demand=("demanda", "sum"),
        total_spend=("spend", "sum"),
        m_suite=("m_suite", "sum"),
        m_sma26=("m_sma26", "sum"),
        m_sma4=("m_sma4", "sum"),
    )
    sku_agg["delta_eur_vs_sma26"] = sku_agg["m_sma26"] - sku_agg["m_suite"]
    sku_agg["delta_eur_vs_sma4"] = sku_agg["m_sma4"] - sku_agg["m_suite"]
    top_5_calc = sku_agg.sort_values(by="delta_eur_vs_sma26", ascending=False).head(5)

    print("Calculated Top 5 SKUs by savings vs SMA-26:")
    for rank, (art, row) in enumerate(top_5_calc.iterrows(), start=1):
        top_row = df_top.iloc[rank - 1]
        print(f"  #{rank}: {art} | Spend: {row['total_spend']:,.2f} € | Savings vs SMA-26: {row['delta_eur_vs_sma26']:,.2f} €")
        assert top_row["articulo"] == art, f"Rank #{rank} article mismatch: {top_row['articulo']} vs {art}"
        assert np.isclose(top_row["delta_eur_vs_sma26"], row["delta_eur_vs_sma26"], atol=0.01)
        assert np.isclose(top_row["spend"], row["total_spend"], atol=0.01)
        assert np.isclose(top_row["m_suite"], row["m_suite"], atol=0.01)
        assert np.isclose(top_row["m_sma26"], row["m_sma26"], atol=0.01)
        assert np.isclose(top_row["m_sma4"], row["m_sma4"], atol=0.01)
        assert np.isclose(top_row["delta_eur_vs_sma4"], row["delta_eur_vs_sma4"], atol=0.01)

    print("  [PASS] Top 5 SKUs ranking, spend, mismatches, and net savings verified exactly!")

    # 6. Absence of NaNs, Infs, Negatives, or Mathematical Anomalies
    print("\n--- STEP 6: CHECK ABSENCE OF NANS, INFS, NEGATIVES, ANOMALIES ---")
    cols_to_check = [
        "demanda", "coste_medio_unitario", "spend",
        "Suite_Especializada", "ERP_Baseline_SMA26", "ERP_Baseline_SMA4",
        "m_suite", "m_sma26", "m_sma4"
    ]
    for c in cols_to_check:
        assert not df_preds[c].isna().any(), f"NaNs detected in column {c}"
        assert not np.isinf(df_preds[c]).any(), f"Infs detected in column {c}"

    # Verify strictly non-negative
    for c in cols_to_check:
        assert (df_preds[c] >= 0.0).all(), f"Negative values detected in column {c}"

    # Verify master table has no NaNs in numeric columns
    num_cols = df_tab.select_dtypes(include=[np.number]).columns
    assert not df_tab[num_cols].isna().any().any(), "Master table contains NaNs in numeric columns"

    print("  [PASS] Zero NaNs, zero Infs, strictly non-negative mismatches and demands confirmed!")

    print("\n" + "=" * 80)
    print("ALL EMPIRICAL VERIFICATION CHECKS PASSED PERFECTLY!")
    print("=" * 80)

if __name__ == "__main__":
    run_empirical_audit()
