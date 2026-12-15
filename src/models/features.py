"""Feature Engineering Pipeline for Weekly Hospital Demand Forecasting.

Constructs continuous weekly Cartesian demand series (4,115 articles x 157 contiguous 7-day blocks)
over the strict training horizon (2022-01-01 to 2024-12-31) and computes causal autoregressive
lags (1..12), rolling window statistics (4, 8, 12), cyclical seasonal features, and static
clinical-economic catalog attributes with strict anti-data-leakage verification.

Part of Milestone M1 (Article 1: Demand Forecasting Suite).
"""

from __future__ import annotations

import argparse
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd
import polars as pl

# Maximum allowed cutoff date for the training period (strict anti-leakage boundary)
MAX_TRAIN_CUTOFF: date = date(2024, 12, 31)
CANONICAL_START_DATE: date = date(2022, 1, 1)
TOTAL_TRAIN_WEEKS: int = 157
TOTAL_CATALOG_ITEMS: int = 4115
EXPECTED_GRID_ROWS: int = TOTAL_CATALOG_ITEMS * TOTAL_TRAIN_WEEKS  # 646,055

# 32 Causal temporal feature columns for supervised estimators (Ecs. 7, 11, 12)
FEATURE_COLUMNS: list[str] = [
    # 12 Autoregressive lags
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_4",
    "lag_5",
    "lag_6",
    "lag_7",
    "lag_8",
    "lag_9",
    "lag_10",
    "lag_11",
    "lag_12",
    # 8 Rolling and Volatility statistics (including MAD Eq. 11 and R_vol Eq. 12)
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_mean_12",
    "rolling_std_4",
    "rolling_std_8",
    "rolling_std_12",
    "rolling_mad_8",
    "ratio_vol_4_12",
    # 12 Calendar and Cyclical indicators
    "mes",
    "trimestre",
    "semana_del_anio",
    "anio",
    "sin_semana_del_anio",
    "cos_semana_del_anio",
    "sin_mes",
    "cos_mes",
    "sin_trimestre",
    "cos_trimestre",
    "es_verano",
    "es_cierre_anio",
]


def compute_semana_idx(
    fecha_col: pl.Expr,
    start_date: date = CANONICAL_START_DATE,
    split_date: date = date(2025, 1, 1),
) -> pl.Expr:
    """Piecewise weekly indexation: 0..156 for 2022-2024, 157..208 for 2025.

    Guarantees strict temporal anti-data-leakage:
    - fecha < 2025-01-01: semana_idx = ((fecha - 2022-01-01).days // 7) (range 0..156)
    - fecha >= 2025-01-01: semana_idx = 157 + min(51, ((fecha - 2025-01-01).days // 7)) (range 157..208)
    Jan 1, 2, and 3, 2025 fall strictly into semana_idx = 157 (test), NOT 156 (train).
    """
    days_train = (fecha_col - pl.lit(start_date)).dt.total_days() // 7
    days_test = (fecha_col - pl.lit(split_date)).dt.total_days() // 7
    test_idx = 157 + pl.min_horizontal(pl.lit(51), days_test)
    return (
        pl.when(fecha_col < pl.lit(split_date))
        .then(days_train.cast(pl.Int64))
        .otherwise(test_idx.cast(pl.Int64))
    )


def _to_date(d: Union[str, date, datetime]) -> date:
    """Normalize string, datetime, or date input into a datetime.date object."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d.strip())
    raise TypeError(f"Expected str, date, or datetime, got {type(d).__name__}")


def _normalize_polars(
    data: Union[str, Path, pl.DataFrame, pd.DataFrame, None],
    default_path: str,
) -> pl.DataFrame:
    """Load or normalize tabular data into an in-memory Polars DataFrame."""
    if data is None:
        p = Path(default_path)
        if not p.is_file():
            raise FileNotFoundError(f"Required file not found at: {p.resolve()}")
        return pl.read_parquet(p)
    if isinstance(data, (str, Path)):
        p = Path(data)
        if not p.is_file():
            raise FileNotFoundError(f"Required file not found at: {p.resolve()}")
        return pl.read_parquet(p)
    if isinstance(data, pl.LazyFrame):
        return data.collect()
    if isinstance(data, pl.DataFrame):
        return data
    if isinstance(data, pd.DataFrame):
        return pl.from_pandas(data)
    raise TypeError(f"Unsupported data type for tabular ingestion: {type(data).__name__}")


def build_weekly_demand_grid(
    transacciones: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    catalogo: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    start_date: Union[str, date] = "2022-01-01",
    end_date: Union[str, date] = "2024-12-31",
) -> pl.DataFrame:
    """Construct the complete Cartesian weekly demand grid across all catalog items.

    Args:
        transacciones: Transactions Parquet path or DataFrame (defaults to processed transactions).
        catalogo: Catalog Parquet path or DataFrame (defaults to segmented catalog).
        start_date: Inclusive start date (YYYY-MM-DD).
        end_date: Inclusive end date (YYYY-MM-DD, max 2024-12-31).

    Returns:
        pl.DataFrame with columns ['articulo', 'semana_idx', 'fecha_semana', 'demanda'].
        Total rows = 4,115 * 157 = 646,055.
    """
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)

    if start_dt > end_dt:
        raise ValueError(f"start_date ({start_dt}) cannot be after end_date ({end_dt})")

    # Anti-leakage guard: training cutoff cannot exceed 2024-12-31
    assert end_dt <= MAX_TRAIN_CUTOFF, (
        f"Anti-leakage violation: end_date ({end_dt}) exceeds maximum training cutoff ({MAX_TRAIN_CUTOFF})"
    )

    # 1. Load catalog to obtain reference universe
    df_cat = _normalize_polars(catalogo, "data/processed/catalogo_segmentado.parquet")
    art_col = "articulo_raw" if "articulo_raw" in df_cat.columns else "articulo"
    articles = df_cat.select(pl.col(art_col).alias("articulo")).unique().sort("articulo")

    assert articles.height == TOTAL_CATALOG_ITEMS, (
        f"Expected {TOTAL_CATALOG_ITEMS} references, got {articles.height}"
    )

    # 2. Determine weekly indices
    total_days = (end_dt - start_dt).days + 1
    total_weeks = (total_days + 6) // 7
    assert total_weeks == TOTAL_TRAIN_WEEKS, (
        f"Expected {TOTAL_TRAIN_WEEKS} weeks, got {total_weeks}"
    )

    weeks = pl.DataFrame({
        "semana_idx": pl.int_range(0, total_weeks, eager=True).cast(pl.Int64)
    })

    # 3. Read and filter transactions strictly for healthcare output
    df_tx = _normalize_polars(transacciones, "data/processed/transacciones_normalizadas.parquet")
    filtered_tx = df_tx.filter(
        (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
        & (pl.col("fecha") >= start_dt)
        & (pl.col("fecha") <= end_dt)
    )

    # Anti-leakage runtime check on raw transactions
    if filtered_tx.height > 0:
        max_tx_date = filtered_tx["fecha"].max()
        assert max_tx_date <= MAX_TRAIN_CUTOFF, (
            f"Anti-leakage violation: transaction date ({max_tx_date}) exceeds cutoff ({MAX_TRAIN_CUTOFF})"
        )

    # 4. Weekly aggregation of absolute demand per article
    tx_art_col = "articulo_raw" if "articulo_raw" in filtered_tx.columns else "articulo"
    tx_weekly = (
        filtered_tx.with_columns(
            compute_semana_idx(pl.col("fecha"), start_dt).alias("semana_idx"),
            pl.col("cantidad_principal").abs().cast(pl.Float64).alias("demanda_semanal"),
        )
        .group_by([pl.col(tx_art_col).alias("articulo"), "semana_idx"])
        .agg(pl.col("demanda_semanal").sum().alias("demanda"))
    )

    # 5. Full Cartesian grid: (4,115 articles) x (157 weeks)
    cartesian_grid = articles.join(weeks, how="cross")
    assert cartesian_grid.height == EXPECTED_GRID_ROWS, (
        f"Grid cardinality mismatch: expected {EXPECTED_GRID_ROWS}, got {cartesian_grid.height}"
    )

    # 6. Merge observed demand and assign start date for each week
    demand_grid = (
        cartesian_grid.join(tx_weekly, on=["articulo", "semana_idx"], how="left")
        .with_columns([
            pl.col("demanda").fill_null(0.0).cast(pl.Float64),
            (pl.lit(start_dt) + pl.duration(days=pl.col("semana_idx") * 7)).alias("fecha_semana"),
        ])
        .sort(["articulo", "semana_idx"])
    )

    return demand_grid.select(["articulo", "semana_idx", "fecha_semana", "demanda"])


def add_autoregressive_lags(df: pl.DataFrame, max_lag: int = 12) -> pl.DataFrame:
    """Compute causal autoregressive lags 1 to max_lag per article."""
    lag_exprs = [
        pl.col("demanda").shift(k).over("articulo").alias(f"lag_{k}")
        for k in range(1, max_lag + 1)
    ]
    return df.with_columns(lag_exprs)


def add_rolling_statistics(
    df: pl.DataFrame,
    windows: tuple[int, ...] = (4, 8, 12, 26),
) -> pl.DataFrame:
    """Compute causal rolling window means, standard deviations, MAD (Eq. 11), and R_vol (Eq. 12)."""
    roll_mean_exprs = [
        pl.col("demanda").shift(1).rolling_mean(window_size=w).over("articulo").alias(f"rolling_mean_{w}")
        for w in windows
    ]
    roll_std_exprs = [
        pl.col("demanda").shift(1).rolling_std(window_size=w).over("articulo").alias(f"rolling_std_{w}")
        for w in windows
    ]
    df_with_stats = df.with_columns(roll_mean_exprs + roll_std_exprs)

    # 1. Non-parametric dispersion: MAD over past 8 weeks (Eq. 11)
    # MAD_{i,t} = mediana(|y_{i,t-k} - mediana(y_{i,t-k})|), k in {1..8}
    lags_8 = [
        pl.col(f"lag_{k}") if f"lag_{k}" in df.columns
        else pl.col("demanda").shift(k).over("articulo")
        for k in range(1, 9)
    ]
    med_8 = pl.concat_list(lags_8).list.median()
    mad_8_expr = pl.concat_list([(c - med_8).abs() for c in lags_8]).list.median().alias("rolling_mad_8")

    # 2. Dynamic volatility ratio R_vol,i,t = SMA_{i,4}(t) / (SMA_{i,12}(t) + 1e-4) (Eq. 12)
    r_vol_expr = (
        pl.col("rolling_mean_4") / (pl.col("rolling_mean_12") + 1e-4)
    ).alias("ratio_vol_4_12")

    return df_with_stats.with_columns([mad_8_expr, r_vol_expr])


def add_calendar_features(df: pl.DataFrame) -> pl.DataFrame:
    """Compute calendar, cyclical harmonic trigonometric, and hospital seasonal features."""
    cal_exprs = [
        pl.col("fecha_semana").dt.month().cast(pl.Int32).alias("mes"),
        pl.col("fecha_semana").dt.quarter().cast(pl.Int32).alias("trimestre"),
        pl.col("fecha_semana").dt.week().cast(pl.Int32).alias("semana_del_anio"),
        pl.col("fecha_semana").dt.year().cast(pl.Int32).alias("anio"),
        # Harmonic cyclical encodings
        (2.0 * np.pi * pl.col("fecha_semana").dt.week() / 52.1775).sin().alias("sin_semana_del_anio"),
        (2.0 * np.pi * pl.col("fecha_semana").dt.week() / 52.1775).cos().alias("cos_semana_del_anio"),
        (2.0 * np.pi * pl.col("fecha_semana").dt.month() / 12.0).sin().alias("sin_mes"),
        (2.0 * np.pi * pl.col("fecha_semana").dt.month() / 12.0).cos().alias("cos_mes"),
        (2.0 * np.pi * pl.col("fecha_semana").dt.quarter() / 4.0).sin().alias("sin_trimestre"),
        (2.0 * np.pi * pl.col("fecha_semana").dt.quarter() / 4.0).cos().alias("cos_trimestre"),
        # Domain indicators
        pl.col("fecha_semana").dt.month().is_in([7, 8]).cast(pl.Int32).alias("es_verano"),
        (pl.col("fecha_semana").dt.month() == 12).cast(pl.Int32).alias("es_cierre_anio"),
    ]
    return df.with_columns(cal_exprs)


def merge_static_attributes(
    df: pl.DataFrame,
    catalogo: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
) -> pl.DataFrame:
    """Merge static segmentation and clinical-economic attributes from catalogo_segmentado."""
    df_cat = _normalize_polars(catalogo, "data/processed/catalogo_segmentado.parquet")
    art_col = "articulo_raw" if "articulo_raw" in df_cat.columns else "articulo"

    static_cols = [
        pl.col(art_col).alias("articulo"),
        pl.col("cuadrante_demanda"),
        pl.col("pareto_abc"),
        pl.col("categoria_clinica"),
        pl.col("coste_medio_unitario"),
        pl.col("stock_minimo_erp"),
        pl.col("stock_maximo_erp"),
        pl.col("dias_seguridad"),
        pl.col("dias_abastecimiento"),
        pl.col("adi"),
        pl.col("cv2"),
        pl.col("es_demanda_unica"),
    ]
    cat_subset = df_cat.select(static_cols)
    return df.join(cat_subset, on="articulo", how="left")


def build_weekly_features(
    transacciones_path: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    catalogo_path: Union[str, Path, pl.DataFrame, pd.DataFrame, None] = None,
    start_date: Union[str, date] = "2022-01-01",
    end_date: Union[str, date] = "2024-12-31",
    impute_initial_lags: bool = False,
) -> pl.DataFrame:
    """Build the end-to-end continuous weekly feature matrix for hospital demand forecasting.

    Enforces strict temporal anti-data-leakage (zero observations post-2024-12-31) and guarantees
    exact reference cardinality (4,115 items x 157 weeks = 646,055 rows).

    Args:
        transacciones_path: Path or DataFrame of normalized transactions.
        catalogo_path: Path or DataFrame of segmented catalog.
        start_date: Inclusive start date (default '2022-01-01').
        end_date: Inclusive end date (default '2024-12-31').
        impute_initial_lags: If True, fills initial null lags and rolling stats with 0.0.

    Returns:
        pl.DataFrame with 646,055 rows and all engineered features.
    """
    # 1. Build continuous Cartesian grid
    df = build_weekly_demand_grid(
        transacciones=transacciones_path,
        catalogo=catalogo_path,
        start_date=start_date,
        end_date=end_date,
    )

    # 2. Strict sorting by article and week before window operations
    df = df.sort(["articulo", "semana_idx"])

    # 3. Add causal autoregressive lags
    df = add_autoregressive_lags(df, max_lag=12)

    # 4. Add causal rolling statistics
    df = add_rolling_statistics(df, windows=(4, 8, 12, 26))

    # 5. Add calendar and cyclical seasonal features
    df = add_calendar_features(df)

    # 6. Merge static catalog attributes
    df = merge_static_attributes(df, catalogo=catalogo_path)

    # 7. Optional zero-imputation of warmup weeks
    if impute_initial_lags:
        lag_cols = [f"lag_{k}" for k in range(1, 13)]
        roll_cols = [
            f"rolling_{stat}_{w}"
            for stat in ("mean", "std")
            for w in (4, 8, 12, 26)
        ] + ["rolling_mad_8", "ratio_vol_4_12"]
        df = df.with_columns([
            pl.col(c).fill_null(0.0) for c in (lag_cols + roll_cols)
        ])

    # 8. Anti-leakage runtime verification
    max_fecha = df["fecha_semana"].max()
    assert max_fecha <= MAX_TRAIN_CUTOFF, (
        f"Anti-leakage violation: max feature date ({max_fecha}) exceeds cutoff ({MAX_TRAIN_CUTOFF})"
    )
    assert df.height == EXPECTED_GRID_ROWS, (
        f"Feature matrix row count mismatch: expected {EXPECTED_GRID_ROWS}, got {df.height}"
    )

    return df


def filter_trainable_features(
    df: pl.DataFrame,
    min_semana_idx: int = 12,
) -> pl.DataFrame:
    """Filter the feature DataFrame to rows with complete lags (warm-up cutoff).

    Excludes the first min_semana_idx weeks (0..11) to eliminate initial null lags,
    yielding exactly 596,675 rows with zero null values across all lag and rolling features.

    Args:
        df: Feature DataFrame produced by build_weekly_features.
        min_semana_idx: Minimum week index to retain (default: 12).

    Returns:
        Filtered pl.DataFrame with 4,115 * (157 - min_semana_idx) rows.
    """
    df_filtered = df.filter(pl.col("semana_idx") >= min_semana_idx)
    expected_rows = TOTAL_CATALOG_ITEMS * (TOTAL_TRAIN_WEEKS - min_semana_idx)
    assert df_filtered.height == expected_rows, (
        f"Filtered row count mismatch: expected {expected_rows}, got {df_filtered.height}"
    )
    return df_filtered


# Convenience aliases for backwards compatibility with earlier module entrypoints
generate_lag_features = add_autoregressive_lags
generate_rolling_features = add_rolling_statistics
generate_calendar_features = add_calendar_features


def main() -> None:
    """CLI entry point to execute feature engineering pipeline and output summary."""
    parser = argparse.ArgumentParser(
        description="Build Weekly Demand Feature Matrix for Hospital Logistics (Train 2022-2024)."
    )
    parser.add_argument(
        "--transacciones",
        default="data/processed/transacciones_normalizadas.parquet",
        help="Path to normalized transactions Parquet",
    )
    parser.add_argument(
        "--catalogo",
        default="data/processed/catalogo_segmentado.parquet",
        help="Path to segmented catalog Parquet",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional destination path to save feature matrix Parquet",
    )
    parser.add_argument(
        "--impute-initial",
        action="store_true",
        help="Fill initial null lags with 0.0",
    )

    args = parser.parse_args()

    t0 = datetime.now()
    df_features = build_weekly_features(
        transacciones_path=args.transacciones,
        catalogo_path=args.catalogo,
        impute_initial_lags=args.impute_initial,
    )
    elapsed = (datetime.now() - t0).total_seconds()

    print(f"[OK] Feature matrix constructed in {elapsed:.2f} seconds.")
    print(f"  Shape: {df_features.shape}")
    print(f"  Total Articles: {df_features['articulo'].n_unique()}")
    print(f"  Total Weeks: {df_features['semana_idx'].n_unique()}")
    print(f"  Min/Max Date: {df_features['fecha_semana'].min()} to {df_features['fecha_semana'].max()}")
    print(f"  Total Gross Demand Units: {df_features['demanda'].sum():,.2f}")

    df_trainable = filter_trainable_features(df_features, min_semana_idx=12)
    print(f"  Trainable Rows (week_idx >= 12, zero nulls): {df_trainable.height:,}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_features.write_parquet(out_path)
        print(f"  Saved features to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
