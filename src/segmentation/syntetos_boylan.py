"""Mathematical Syntetos-Boylan weekly demand segmentation module.

Implements discrete weekly demand matrix generation and canonical Syntetos & Boylan (2005)
classification (Smooth, Erratic, Intermittent, Lumpy, and Zero_Demand) on hospital pharmacy
consumption data with strict temporal anti-data-leakage isolation (Train: 2022-2024).
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Union

import polars as pl

# Maximum allowed cutoff date for the model training period (strict anti-leakage boundary)
MAX_TRAIN_CUTOFF: date = date(2024, 12, 31)
CANONICAL_START_DATE: date = date(2022, 1, 1)
TOTAL_TRAIN_WEEKS: int = 157
DEFAULT_ADI_THRESHOLD: float = 1.32
DEFAULT_CV2_THRESHOLD: float = 0.49


def _to_date(d: Union[str, date, datetime]) -> date:
    """Normalize string, datetime, or date input into a datetime.date object."""
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d.strip())
    raise TypeError(f"Expected str, date, or datetime, got {type(d).__name__}")


def build_weekly_demand_matrix(
    transacciones_path: str = "data/processed/transacciones_normalizadas.parquet",
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
) -> pl.DataFrame:
    """Build the complete Cartesian weekly demand matrix across all catalog references.

    Filters transactions strictly for healthcare consumption ('SALIDA_ASISTENCIAL') within
    the date bounds [start_date, end_date], asserting zero records post-2024-12-31. Aggregates
    absolute demand quantities into discrete 7-day continuous weekly bins. Then constructs a full
    Cartesian grid across all catalog references and weekly intervals, filling zero-demand weeks
    with 0.0.

    Args:
        transacciones_path: Path to normalized transactions Parquet file.
        catalogo_path: Path to master catalog Parquet file.
        start_date: Inclusive start date (ISO string 'YYYY-MM-DD' or date).
        end_date: Inclusive end date (ISO string 'YYYY-MM-DD' or date).

    Returns:
        pl.DataFrame with columns: ['articulo_raw', 'week_idx', 'demanda_semanal'].
        Total rows = (catalog references count) * (total weeks count).
    """
    start_dt = _to_date(start_date)
    end_dt = _to_date(end_date)

    if start_dt > end_dt:
        raise ValueError(f"start_date ({start_dt}) cannot be after end_date ({end_dt})")

    # Anti-leakage guard: training cutoff cannot exceed 2024-12-31
    assert end_dt <= MAX_TRAIN_CUTOFF, (
        f"Anti-leakage violation: end_date ({end_dt}) exceeds maximum training cutoff ({MAX_TRAIN_CUTOFF})"
    )

    tx_file = Path(transacciones_path)
    if not tx_file.is_file():
        raise FileNotFoundError(f"Normalized transactions file not found at: {tx_file.resolve()}")

    cat_file = Path(catalogo_path)
    if not cat_file.is_file():
        raise FileNotFoundError(f"Master catalog file not found at: {cat_file.resolve()}")

    # 1. Read master catalog to establish universal reference key scope
    catalogo = pl.read_parquet(cat_file)
    if "articulo_raw" not in catalogo.columns:
        raise ValueError(f"Master catalog at {catalogo_path} is missing required column 'articulo_raw'")

    articles = catalogo.select("articulo_raw").unique().sort("articulo_raw")
    total_articles = articles.height

    # 2. Determine discrete weekly indices (continuous 7-day buckets)
    # Total days in [start_dt, end_dt] is (end_dt - start_dt).days + 1
    total_days = (end_dt - start_dt).days + 1
    total_weeks = (total_days + 6) // 7  # Ceiling division
    weeks = pl.DataFrame(
        {"week_idx": pl.int_range(0, total_weeks, eager=True).cast(pl.Int64)}
    )

    # 3. Read and strictly filter healthcare output transactions
    tx = pl.read_parquet(tx_file)
    for col in ("articulo_raw", "fecha", "categoria_canonica", "cantidad_principal"):
        if col not in tx.columns:
            raise ValueError(f"Transactions dataset is missing required column: '{col}'")

    filtered_tx = tx.filter(
        (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
        & (pl.col("fecha") >= start_dt)
        & (pl.col("fecha") <= end_dt)
    )

    # Anti-leakage runtime assertion: confirm no filtered record has date > 2024-12-31
    if filtered_tx.height > 0:
        max_tx_date = filtered_tx["fecha"].max()
        assert max_tx_date <= MAX_TRAIN_CUTOFF, (
            f"Anti-leakage violation: transaction date ({max_tx_date}) exceeds cutoff ({MAX_TRAIN_CUTOFF})"
        )

    # 4. Weekly aggregation of absolute demand magnitude per reference
    tx_weekly = (
        filtered_tx.with_columns(
            ((pl.col("fecha") - start_dt).dt.total_days() // 7)
            .cast(pl.Int64)
            .alias("week_idx"),
            pl.col("cantidad_principal").abs().cast(pl.Float64).alias("demanda"),
        )
        .group_by(["articulo_raw", "week_idx"])
        .agg(pl.col("demanda").sum().alias("demanda_semanal"))
    )

    # 5. Full Cartesian product: (all references) x (all weeks)
    cartesian_grid = articles.join(weeks, how="cross")
    expected_rows = total_articles * total_weeks
    assert cartesian_grid.height == expected_rows, (
        f"Grid cardinality mismatch: expected {expected_rows}, got {cartesian_grid.height}"
    )

    # 6. Merge observed weekly demand into Cartesian grid, zero-filling unobserved weeks
    demand_matrix = (
        cartesian_grid.join(tx_weekly, on=["articulo_raw", "week_idx"], how="left")
        .with_columns(pl.col("demanda_semanal").fill_null(0.0).cast(pl.Float64))
        .sort(["articulo_raw", "week_idx"])
    )

    return demand_matrix.select(["articulo_raw", "week_idx", "demanda_semanal"])


def compute_syntetos_boylan_metrics(
    demand_df: pl.DataFrame,
    total_weeks: int = 157,
    adi_threshold: float = 1.32,
    cv2_threshold: float = 0.49,
) -> pl.DataFrame:
    """Compute mathematical Syntetos-Boylan demand segmentation metrics.

    Calculates Average Demand Interval (ADI = N / k) and Squared Coefficient of Variation
    (CV² = (s_d / mean_d)²) over non-zero demand periods, classifying each item into canonical
    quadrants: Smooth, Erratic, Intermittent, Lumpy, or Zero_Demand.

    Mathematical Edge Case Rules:
    - k == 0 (no positive demand):
        adi = inf, cv2 = nan, cuadrante_demanda = 'Zero_Demand', es_demanda_unica = False
    - k == 1 (single positive demand period):
        adi = total_weeks / 1.0, s_d = 0.0 -> cv2 = 0.0,
        cuadrante_demanda = 'Intermittent', es_demanda_unica = True
    - k >= 2 (multiple positive demand periods):
        adi = total_weeks / k, s_d = sample std (ddof=1), cv2 = (s_d / mean_d)²,
        es_demanda_unica = False
        Quadrants:
            Smooth:       adi < adi_threshold  and cv2 < cv2_threshold
            Erratic:      adi < adi_threshold  and cv2 >= cv2_threshold
            Intermittent: adi >= adi_threshold and cv2 < cv2_threshold
            Lumpy:        adi >= adi_threshold and cv2 >= cv2_threshold

    Args:
        demand_df: pl.DataFrame containing at least ['articulo_raw', 'demanda_semanal'].
        total_weeks: Total weeks in the evaluation horizon (default: 157).
        adi_threshold: ADI cutoff boundary (default: 1.32).
        cv2_threshold: CV² cutoff boundary (default: 0.49).

    Returns:
        pl.DataFrame with columns:
            ['articulo_raw', 'adi', 'cv2', 'cuadrante_demanda',
             'k_semanas_positivas', 'demanda_total_train', 'es_demanda_unica']
    """
    if isinstance(demand_df, pl.LazyFrame):
        demand_df = demand_df.collect()

    for col in ("articulo_raw", "demanda_semanal"):
        if col not in demand_df.columns:
            raise ValueError(f"demand_df missing required column: '{col}'")

    if demand_df.height == 0:
        return pl.DataFrame(
            schema={
                "articulo_raw": pl.String,
                "adi": pl.Float64,
                "cv2": pl.Float64,
                "cuadrante_demanda": pl.String,
                "k_semanas_positivas": pl.Int64,
                "demanda_total_train": pl.Float64,
                "es_demanda_unica": pl.Boolean,
            }
        )

    # 1. Total demand per reference across all weeks
    total_demand = demand_df.group_by("articulo_raw").agg(
        pl.col("demanda_semanal").sum().cast(pl.Float64).alias("demanda_total_train")
    )

    # 2. Non-zero demand periods (k, sample mean, and unbiased sample std with ddof=1)
    pos_demand = demand_df.filter(pl.col("demanda_semanal") > 0)
    pos_stats = pos_demand.group_by("articulo_raw").agg(
        pl.len().cast(pl.Int64).alias("k_semanas_positivas"),
        pl.col("demanda_semanal").mean().cast(pl.Float64).alias("mean_d"),
        pl.col("demanda_semanal").std(ddof=1).cast(pl.Float64).alias("std_d"),
    )

    # 3. Join positive stats with total demand
    metrics = (
        total_demand.join(pos_stats, on="articulo_raw", how="left")
        .with_columns(
            pl.col("k_semanas_positivas").fill_null(0).cast(pl.Int64),
            pl.col("demanda_total_train").fill_null(0.0).cast(pl.Float64),
        )
    )

    # 4. Mathematical assignment of ADI, CV², and single demand flag
    metrics = metrics.with_columns(
        pl.when(pl.col("k_semanas_positivas") == 0)
        .then(pl.lit(float("inf")))
        .when(pl.col("k_semanas_positivas") == 1)
        .then(pl.lit(float(total_weeks) / 1.0))
        .otherwise(pl.lit(float(total_weeks)) / pl.col("k_semanas_positivas").cast(pl.Float64))
        .cast(pl.Float64)
        .alias("adi"),

        pl.when(pl.col("k_semanas_positivas") == 0)
        .then(pl.lit(float("nan")))
        .when(pl.col("k_semanas_positivas") == 1)
        .then(pl.lit(0.0))
        .otherwise((pl.col("std_d") / pl.col("mean_d")).pow(2))
        .cast(pl.Float64)
        .alias("cv2"),

        (pl.col("k_semanas_positivas") == 1).alias("es_demanda_unica"),
    )

    # 5. Canonical Syntetos-Boylan quadrant categorization
    metrics = metrics.with_columns(
        pl.when(pl.col("k_semanas_positivas") == 0)
        .then(pl.lit("Zero_Demand"))
        .when((pl.col("adi") < adi_threshold) & (pl.col("cv2") < cv2_threshold))
        .then(pl.lit("Smooth"))
        .when((pl.col("adi") < adi_threshold) & (pl.col("cv2") >= cv2_threshold))
        .then(pl.lit("Erratic"))
        .when((pl.col("adi") >= adi_threshold) & (pl.col("cv2") < cv2_threshold))
        .then(pl.lit("Intermittent"))
        .otherwise(pl.lit("Lumpy"))
        .alias("cuadrante_demanda")
    )

    output_cols = [
        "articulo_raw",
        "adi",
        "cv2",
        "cuadrante_demanda",
        "k_semanas_positivas",
        "demanda_total_train",
        "es_demanda_unica",
    ]

    return metrics.select(output_cols).sort("articulo_raw")


def run_pipeline(
    transacciones_path: str = "data/processed/transacciones_normalizadas.parquet",
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
    adi_threshold: float = DEFAULT_ADI_THRESHOLD,
    cv2_threshold: float = DEFAULT_CV2_THRESHOLD,
    output_metrics_path: str | None = None,
    output_demand_path: str | None = None,
) -> pl.DataFrame:
    """Execute the end-to-end Syntetos-Boylan segmentation pipeline and report results."""
    print("=" * 70)
    print("Hospital Pharmacy Logistics - Syntetos-Boylan Demand Segmentation")
    print(f"Training Window: {start_date} to {end_date} (Max Cutoff: {MAX_TRAIN_CUTOFF})")
    print(f"Thresholds: ADI Cutoff = {adi_threshold}, CV2 Cutoff = {cv2_threshold}")
    print("=" * 70)

    print("\n[Step 1/2] Building 157-week Cartesian demand matrix...")
    demand_matrix = build_weekly_demand_matrix(
        transacciones_path=transacciones_path,
        catalogo_path=catalogo_path,
        start_date=start_date,
        end_date=end_date,
    )
    print(f"  -> Generated demand matrix with shape: {demand_matrix.shape}")
    print(f"  -> Total distinct articles: {demand_matrix['articulo_raw'].n_unique()}")
    print(f"  -> Total weeks: {demand_matrix['week_idx'].n_unique()}")
    print(f"  -> Total non-zero demand units: {demand_matrix['demanda_semanal'].sum():,.2f}")

    if output_demand_path:
        out_demand = Path(output_demand_path)
        out_demand.parent.mkdir(parents=True, exist_ok=True)
        demand_matrix.write_parquet(out_demand)
        print(f"  -> Saved demand matrix to: {out_demand.resolve()}")

    print("\n[Step 2/2] Computing Syntetos-Boylan metrics and quadrant categorization...")
    total_weeks = demand_matrix["week_idx"].n_unique()
    metrics = compute_syntetos_boylan_metrics(
        demand_df=demand_matrix,
        total_weeks=total_weeks,
        adi_threshold=adi_threshold,
        cv2_threshold=cv2_threshold,
    )
    print(f"  -> Metrics computed for {metrics.height} references.")

    # Validation assertions against authoritative ground truth
    total_refs = metrics.height
    quadrant_counts = dict(metrics["cuadrante_demanda"].value_counts().iter_rows())
    k1_count = int(metrics["es_demanda_unica"].sum())
    null_quadrants = int(metrics["cuadrante_demanda"].null_count())

    print("\n" + "-" * 70)
    print("Syntetos-Boylan Segmentation Summary:")
    print(f"  Total catalog references: {total_refs}")
    for quadrant in ("Zero_Demand", "Smooth", "Erratic", "Intermittent", "Lumpy"):
        cnt = quadrant_counts.get(quadrant, 0)
        pct = (cnt / total_refs) * 100.0 if total_refs > 0 else 0.0
        extra = f" (including {k1_count} with k=1 single demand)" if quadrant == "Intermittent" else ""
        print(f"  - {quadrant:15s}: {cnt:5d} ({pct:6.2f}%){extra}")
    print(f"  - Single Demand (k=1)  : {k1_count:5d} ({(k1_count / total_refs) * 100.0:.2f}%)")
    print(f"  - Nulls in quadrant    : {null_quadrants:5d}")
    print("-" * 70)

    # Assertions
    assert total_refs == 4115, f"Expected 4,115 references, got {total_refs}"
    assert null_quadrants == 0, f"Found {null_quadrants} null values in cuadrante_demanda"
    assert quadrant_counts.get("Zero_Demand", 0) == 1970, f"Expected 1970 Zero_Demand, got {quadrant_counts.get('Zero_Demand')}"
    assert quadrant_counts.get("Smooth", 0) == 282, f"Expected 282 Smooth, got {quadrant_counts.get('Smooth')}"
    assert quadrant_counts.get("Erratic", 0) == 105, f"Expected 105 Erratic, got {quadrant_counts.get('Erratic')}"
    assert quadrant_counts.get("Intermittent", 0) == 1144, f"Expected 1144 Intermittent, got {quadrant_counts.get('Intermittent')}"
    assert quadrant_counts.get("Lumpy", 0) == 614, f"Expected 614 Lumpy, got {quadrant_counts.get('Lumpy')}"
    assert k1_count == 177, f"Expected 177 single demand references, got {k1_count}"
    print("All authoritative ground truth assertions PASSED successfully.\n")

    if output_metrics_path:
        out_metrics = Path(output_metrics_path)
        out_metrics.parent.mkdir(parents=True, exist_ok=True)
        metrics.write_parquet(out_metrics)
        print(f"Saved metrics dataset to: {out_metrics.resolve()}")

    return metrics


def main() -> None:
    """CLI entry point for Syntetos-Boylan weekly demand segmentation."""
    parser = argparse.ArgumentParser(
        description="Syntetos-Boylan Weekly Demand Segmentation Pipeline for Hospital Logistics."
    )
    parser.add_argument(
        "--transacciones",
        default="data/processed/transacciones_normalizadas.parquet",
        help="Path to normalized transactions Parquet file",
    )
    parser.add_argument(
        "--catalogo",
        default="data/processed/catalogo_maestro.parquet",
        help="Path to master catalog Parquet file",
    )
    parser.add_argument(
        "--start-date",
        default="2022-01-01",
        help="Start date for training window (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        default="2024-12-31",
        help="End date for training window (YYYY-MM-DD, max 2024-12-31)",
    )
    parser.add_argument(
        "--adi-threshold",
        type=float,
        default=DEFAULT_ADI_THRESHOLD,
        help="ADI cutoff threshold (default: 1.32)",
    )
    parser.add_argument(
        "--cv2-threshold",
        type=float,
        default=DEFAULT_CV2_THRESHOLD,
        help="CV2 cutoff threshold (default: 0.49)",
    )
    parser.add_argument(
        "--output-metrics",
        default=None,
        help="Optional destination path for segmented metrics Parquet",
    )
    parser.add_argument(
        "--output-demand",
        default=None,
        help="Optional destination path for Cartesian weekly demand matrix Parquet",
    )

    args = parser.parse_args()

    try:
        run_pipeline(
            transacciones_path=args.transacciones,
            catalogo_path=args.catalogo,
            start_date=args.start_date,
            end_date=args.end_date,
            adi_threshold=args.adi_threshold,
            cv2_threshold=args.cv2_threshold,
            output_metrics_path=args.output_metrics,
            output_demand_path=args.output_demand,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
