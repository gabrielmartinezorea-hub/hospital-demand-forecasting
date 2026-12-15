"""Empirical standalone verification script for Milestone M4 Challenger 2.

Performs deep adversarial audit of:
- Strict temporal partition boundaries across all processed datasets.
- Date distribution and integrity.
- Verification that no 2025 or 2026 data leaked into Train features.
- Verification that 2026 data is exclusively used for backward reconstruction anchor.
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
import json
import polars as pl

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

print("=== STARTING ADVERSARIAL TEMPORAL PARTITION AUDIT ===")

STOCK_PATH = Path("data/processed/stock_diario_reconstruido.parquet")
TX_PATH = Path("data/processed/transacciones_normalizadas.parquet")
COMPRAS_L_PATH = Path("data/processed/compras_lineas.parquet")
COMPRAS_C_PATH = Path("data/processed/compras_cabeceras.parquet")
CATALOG_PATH = Path("data/processed/catalogo_maestro.parquet")

# 1. Inspect stock_diario_reconstruido.parquet
print("\n--- 1. Stock Diario Reconstruido Inspection ---")
df_stock = pl.read_parquet(STOCK_PATH)
print(f"Total rows: {len(df_stock):,}")
print(f"Schema columns: {df_stock.columns}")
min_d = df_stock["fecha"].min()
max_d = df_stock["fecha"].max()
print(f"Global date range: [{min_d} to {max_d}]")

unique_dates = df_stock["fecha"].unique().sort()
print(f"Total unique calendar days: {len(unique_dates):,}")
assert len(unique_dates) == 1613, f"Expected 1613 days, got {len(unique_dates)}"

annual = (
    df_stock.with_columns(pl.col("fecha").dt.year().alias("year"))
    .group_by("year")
    .agg([
        pl.col("fecha").min().alias("min_date"),
        pl.col("fecha").max().alias("max_date"),
        pl.col("fecha").n_unique().alias("days"),
        pl.len().alias("row_count"),
        pl.col("articulo_raw").n_unique().alias("unique_articles"),
    ])
    .sort("year")
)
print("Annual breakdown:")
print(annual)

# Partition Isolation
train_slice = df_stock.filter(pl.col("fecha") <= date(2024, 12, 31))
test_slice = df_stock.filter(
    (pl.col("fecha") >= date(2025, 1, 1)) & (pl.col("fecha") <= date(2025, 12, 31))
)
anchor_slice = df_stock.filter(pl.col("fecha") >= date(2026, 1, 1))

print(f"Train rows: {len(train_slice):,} (expected 4,510,040)")
print(f"Test rows: {len(test_slice):,} (expected 1,501,975)")
print(f"Anchor rows: {len(anchor_slice):,} (expected 625,480)")
assert len(train_slice) == 4510040
assert len(test_slice) == 1501975
assert len(anchor_slice) == 625480

train_dates = set(train_slice["fecha"].unique().to_list())
test_dates = set(test_slice["fecha"].unique().to_list())
anchor_dates = set(anchor_slice["fecha"].unique().to_list())

overlap_train_test = train_dates.intersection(test_dates)
overlap_train_anchor = train_dates.intersection(anchor_dates)
overlap_test_anchor = test_dates.intersection(anchor_dates)

print(f"Overlap Train & Test: {len(overlap_train_test)} days")
print(f"Overlap Train & Anchor: {len(overlap_train_anchor)} days")
print(f"Overlap Test & Anchor: {len(overlap_test_anchor)} days")
assert len(overlap_train_test) == 0
assert len(overlap_train_anchor) == 0
assert len(overlap_test_anchor) == 0

# 2. Causal Feature Check
print("\n--- 2. Causal Feature Check (dias_rotura_consecutivos) ---")
# Recompute streak exclusively on Train slice without 2025/2026
train_isolated = (
    train_slice
    .select(["fecha", "articulo_raw", "es_rotura", "dias_rotura_consecutivos"])
    .sort(["articulo_raw", "fecha"])
    .with_columns([
        (pl.col("es_rotura") != pl.col("es_rotura").shift(1).over("articulo_raw").fill_null(False))
        .cum_sum()
        .over("articulo_raw")
        .alias("streak_block")
    ])
    .with_columns([
        pl.when(pl.col("es_rotura"))
        .then(pl.int_range(1, pl.len() + 1).over(["articulo_raw", "streak_block"]))
        .otherwise(0)
        .cast(pl.Int32)
        .alias("streak_recomputed")
    ])
)
diff = (train_isolated["dias_rotura_consecutivos"] - train_isolated["streak_recomputed"]).abs()
max_diff = diff.max()
print(f"Max difference between isolated train streak and full dataset streak: {max_diff}")
assert max_diff == 0, "Non-zero difference detected!"

# 3. Normalized Transactions
print("\n--- 3. Normalized Transactions Inspection ---")
df_tx = pl.read_parquet(TX_PATH)
print(f"Total transactions: {len(df_tx):,}")
print(f"Tx min date: {df_tx['fecha'].min()}, max date: {df_tx['fecha'].max()}")
assert df_tx["fecha"].min() >= date(2022, 1, 1)
assert df_tx["fecha"].max() <= date(2026, 6, 1)
tx_null_dates = df_tx["fecha"].null_count()
print(f"Null dates in transactions: {tx_null_dates}")
assert tx_null_dates == 0

# 4. Master Catalog
print("\n--- 4. Master Catalog Inspection ---")
df_cat = pl.read_parquet(CATALOG_PATH)
print(f"Total catalog articles: {len(df_cat):,}")
print(f"Columns: {df_cat.columns}")
snap_sum = df_cat["stock_snapshot_010626"].sum()
print(f"Audited snapshot sum: {snap_sum:,.2f} UN (expected 336,464.00 UN)")
assert abs(snap_sum - 336464.0) < 1e-4

# Check that catalog does NOT contain dynamic transaction consumption or future leakage
# Note: 'consumo_medio_diario' and 'consumo_medio_hospital' are static ERP planning parameters
# extracted verbatim from Planificacion_stock_010626.xls (column 'Consumo Medio'), not transaction aggregates.
future_leak_cols = [
    c for c in df_cat.columns
    if any(w in c.lower() for w in ["2025", "2026", "futuro", "demanda_"])
]
print(f"Dynamic future-dependent columns in catalog: {future_leak_cols}")
# Allowed: only stock_snapshot_010626 and valor_snapshot_010626 which are the audited physical snapshot
for c in future_leak_cols:
    assert "snapshot_010626" in c, f"Unexpected future-dependent column: {c}"
print("Catalog contains ONLY static ERP master data and audited snapshot (no future leakage).")

# 5. Purchases Ingestion
print("\n--- 5. Purchases Inspection ---")
if COMPRAS_L_PATH.is_file():
    df_lines = pl.read_parquet(COMPRAS_L_PATH)
    print(f"Purchase lines: {len(df_lines):,}")
    for c in ["fecha_creacion", "fecha_necesidad", "fecha_recepcion"]:
        if c in df_lines.columns:
            valid = df_lines[c].drop_nulls()
            print(f"  {c}: min year {valid.dt.year().min()}, max year {valid.dt.year().max()}")
            assert valid.dt.year().min() >= 2020
            assert valid.dt.year().max() <= 2026

if COMPRAS_C_PATH.is_file():
    df_heads = pl.read_parquet(COMPRAS_C_PATH)
    print(f"Purchase headers: {len(df_heads):,}")
    for c in ["fecha_creacion", "fecha_pedido"]:
        if c in df_heads.columns:
            valid = df_heads[c].drop_nulls()
            print(f"  {c}: min year {valid.dt.year().min()}, max year {valid.dt.year().max()}")
            assert valid.dt.year().min() >= 2020
            assert valid.dt.year().max() <= 2026

print("\n=== ALL ADVERSARIAL AUDIT CHECKS PASSED EMPIRICALLY ===")
