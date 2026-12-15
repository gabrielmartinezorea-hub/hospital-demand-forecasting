"""Retrospective backward daily stock reconstruction module (Milestone M3).

Reconstructs continuous daily inventory series from 2026-06-01 back to 2022-01-01
across all 4,115 master catalog references, preserving exact algebraic balance
and negative stock episodes without artificial zero-clamping.

Anchor state at 2026-06-01 is anchored to the audited physical inventory snapshot
from XXORL_Exportación_a_Excel_de_e_010626.xls (336,464.00 UN).
Reconstruction uses the closed-form vectorized forward cumulative sum identity:
    S_0[i] = S_T[i] - TotalDelta[i]
    stock_final[t, i] = S_0[i] + cum_sum(delta)[t, i]
    stock_inicial[t, i] = stock_final[t, i] - delta[t, i]
"""

from __future__ import annotations

import argparse
from datetime import date
import logging
from pathlib import Path
import time
from typing import Any

import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Default filepaths relative to repository root
DEFAULT_CATALOG_PATH = Path("data/processed/catalogo_maestro.parquet")
DEFAULT_TRANSACTIONS_PATH = Path("data/processed/transacciones_normalizadas.parquet")
DEFAULT_OUTPUT_PATH = Path("data/processed/stock_diario_reconstruido.parquet")

DEFAULT_START_DATE = "2022-01-01"
DEFAULT_END_DATE = "2026-06-01"


def _parse_date(d: str | date) -> date:
    """Sanitize date string or date object to standard datetime.date."""
    if isinstance(d, date):
        return d
    return date.fromisoformat(str(d).strip())


def generate_daily_grid(
    catalog_path: str | Path | pl.DataFrame = DEFAULT_CATALOG_PATH,
    start_date: str | date = DEFAULT_START_DATE,
    end_date: str | date = DEFAULT_END_DATE,
) -> pl.DataFrame:
    """Generate complete Cartesian product grid of (articulo_raw, fecha).

    Parameters
    ----------
    catalog_path : str, Path, or pl.DataFrame
        Path to master catalog Parquet or DataFrame containing 'articulo_raw'
        and 'stock_snapshot_010626'.
    start_date : str or date
        Beginning of the continuous calendar series (inclusive, default 2022-01-01).
    end_date : str or date
        Anchor closing date of the series (inclusive, default 2026-06-01).

    Returns
    -------
    pl.DataFrame
        Cross-joined Cartesian grid containing:
        ['articulo_raw', 'stock_snapshot_010626', 'fecha'].
    """
    s_date = _parse_date(start_date)
    e_date = _parse_date(end_date)

    if isinstance(catalog_path, pl.DataFrame):
        cat = catalog_path.select(["articulo_raw", "stock_snapshot_010626"])
    else:
        cat = pl.read_parquet(catalog_path).select(["articulo_raw", "stock_snapshot_010626"])

    fechas = pl.date_range(s_date, e_date, interval="1d", eager=True).to_frame("fecha")
    return cat.join(fechas, how="cross")


def aggregate_daily_transactions(
    transactions_path: str | Path | pl.DataFrame = DEFAULT_TRANSACTIONS_PATH,
    start_date: str | date = DEFAULT_START_DATE,
    end_date: str | date = DEFAULT_END_DATE,
) -> pl.DataFrame:
    """Aggregate raw transactions to daily article deltas and canonical breakdowns.

    Parameters
    ----------
    transactions_path : str, Path, or pl.DataFrame
        Path to normalized transactions Parquet or pre-loaded DataFrame.
    start_date : str or date
        Start date boundary for transaction filtering (inclusive).
    end_date : str or date
        End date boundary for transaction filtering (inclusive).

    Returns
    -------
    pl.DataFrame
        Aggregated daily movements per (fecha, articulo_raw) with canonical
        component columns.
    """
    s_date = _parse_date(start_date)
    e_date = _parse_date(end_date)

    if isinstance(transactions_path, pl.DataFrame):
        tx = transactions_path
    else:
        tx = pl.read_parquet(transactions_path)

    # Filter strictly to the target reconstruction window
    tx_filtered = tx.filter(pl.col("fecha").is_between(s_date, e_date))

    # Aggregations:
    # - entradas: sum of positive quantities for ENTRADA (all cp >= 0)
    # - salidas_asistenciales: sum of absolute quantities for SALIDA_ASISTENCIAL (positive magnitude)
    # - devoluciones: net returns (DEVOLUCION_ASISTENCIAL + DEVOLUCION_PROVEEDOR)
    # - mermas_caducidades: sum of loss from waste/expiry (-cp for CADUCIDAD_MERMA, positive magnitude)
    # - ajustes: net physical inventory recount adjustments
    # - transferencias_net: net inter-warehouse transfers (0.0 hospital-wide)
    # - delta_stock: exact sum of all cantidad_principal
    return tx_filtered.group_by(["fecha", "articulo_raw"]).agg([
        pl.col("cantidad_principal").sum().alias("delta_stock"),
        pl.col("cantidad_principal")
        .filter(pl.col("categoria_canonica") == "ENTRADA")
        .sum()
        .fill_null(0.0)
        .alias("entradas"),
        (-pl.col("cantidad_principal")
         .filter(pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL"))
        .sum()
        .fill_null(0.0)
        .alias("salidas_asistenciales"),
        pl.col("cantidad_principal")
        .filter(
            pl.col("categoria_canonica").is_in(
                ["DEVOLUCION_ASISTENCIAL", "DEVOLUCION_PROVEEDOR"]
            )
        )
        .sum()
        .fill_null(0.0)
        .alias("devoluciones"),
        (-pl.col("cantidad_principal")
         .filter(pl.col("categoria_canonica") == "CADUCIDAD_MERMA"))
        .sum()
        .fill_null(0.0)
        .alias("mermas_caducidades"),
        pl.col("cantidad_principal")
        .filter(pl.col("categoria_canonica") == "AJUSTE_INVENTARIO")
        .sum()
        .fill_null(0.0)
        .alias("ajustes"),
        pl.col("cantidad_principal")
        .filter(pl.col("categoria_canonica") == "TRANSFERENCIA_INTERNA")
        .sum()
        .fill_null(0.0)
        .alias("transferencias_net"),
    ])


def reconstruct_daily_stock(
    catalog_path: str | Path | pl.DataFrame = DEFAULT_CATALOG_PATH,
    transactions_path: str | Path | pl.DataFrame = DEFAULT_TRANSACTIONS_PATH,
    output_path: str | Path | None = DEFAULT_OUTPUT_PATH,
    start_date: str | date = DEFAULT_START_DATE,
    end_date: str | date = DEFAULT_END_DATE,
) -> pl.DataFrame:
    """Execute closed-form vectorized backward daily stock reconstruction.

    Parameters
    ----------
    catalog_path : str, Path, or pl.DataFrame
        Source catalog dataset with article codes and snapshot stock.
    transactions_path : str, Path, or pl.DataFrame
        Source normalized movements dataset.
    output_path : str, Path, or None
        Target path to save ZSTD-compressed Parquet. If None, result is not saved.
    start_date : str or date
        Start date of historical reconstruction (default '2022-01-01').
    end_date : str or date
        Anchor snapshot date (default '2026-06-01').

    Returns
    -------
    pl.DataFrame
        Reconstructed daily stock matrix (6,637,495 rows x 14 columns).
    """
    s_date = _parse_date(start_date)
    e_date = _parse_date(end_date)

    logger.info(
        f"Starting daily stock reconstruction: window [{s_date} -> {e_date}]"
    )
    t0 = time.perf_counter()

    # 1. Build Cartesian grid (articles x calendar days)
    grid = generate_daily_grid(
        catalog_path=catalog_path,
        start_date=s_date,
        end_date=e_date,
    )
    n_articles = grid["articulo_raw"].n_unique()
    n_days = grid["fecha"].n_unique()
    expected_rows = n_articles * n_days
    logger.info(
        f"Cartesian grid initialized: {n_articles:,} articles x {n_days:,} days = {expected_rows:,} rows"
    )

    # 2. Aggregate transactions to daily article sums
    tx_daily = aggregate_daily_transactions(
        transactions_path=transactions_path,
        start_date=s_date,
        end_date=e_date,
    )

    # 3. Left join grid with daily deltas and fill unrecorded days with 0.0
    df = (
        grid.join(tx_daily, on=["fecha", "articulo_raw"], how="left")
        .with_columns([
            pl.col("delta_stock").fill_null(0.0),
            pl.col("entradas").fill_null(0.0),
            pl.col("salidas_asistenciales").fill_null(0.0),
            pl.col("devoluciones").fill_null(0.0),
            pl.col("mermas_caducidades").fill_null(0.0),
            pl.col("ajustes").fill_null(0.0),
            pl.col("transferencias_net").fill_null(0.0),
        ])
        .sort(["articulo_raw", "fecha"])
    )

    # 4. Closed-form Vectorized Backward Stock Calculation
    # Let S_T = stock_snapshot_010626, TotalDelta = sum_{t=1..T}(delta_stock)
    # Then S_0 = S_T - TotalDelta
    # stock_final[t] = S_0 + cum_sum(delta_stock)[t]
    # stock_inicial[t] = stock_final[t] - delta_stock[t]
    df = df.with_columns([
        (pl.col("stock_snapshot_010626") - pl.col("delta_stock").sum().over("articulo_raw")).alias("stock_inicial_total"),
        pl.col("delta_stock").cum_sum().over("articulo_raw").alias("cum_delta"),
    ])

    df = df.with_columns([
        (pl.col("stock_inicial_total") + pl.col("cum_delta")).alias("stock_final"),
    ])

    df = df.with_columns([
        (pl.col("stock_final") - pl.col("delta_stock")).alias("stock_inicial"),
        (pl.col("stock_final") <= 0.0).alias("es_rotura"),
        pl.when(pl.col("stock_final") < 0.0)
        .then(-pl.col("stock_final"))
        .otherwise(0.0)
        .alias("deficit_unidades"),
    ])

    # 5. Vectorized Consecutive Stockout Streak (dias_rotura_consecutivos)
    # Step A: Run-length block segmentation per article
    df = df.with_columns([
        (pl.col("es_rotura") != pl.col("es_rotura").shift(1).over("articulo_raw").fill_null(False))
        .cum_sum()
        .over("articulo_raw")
        .alias("streak_block")
    ])

    # Step B: Sequential enumeration within stockout blocks
    df = df.with_columns([
        pl.when(pl.col("es_rotura"))
        .then(pl.int_range(1, pl.len() + 1).over(["articulo_raw", "streak_block"]))
        .otherwise(0)
        .cast(pl.Int32)
        .alias("dias_rotura_consecutivos")
    ])

    # 6. Final projection of 14 canonical columns
    final_cols = [
        "fecha",
        "articulo_raw",
        "stock_inicial",
        "entradas",
        "salidas_asistenciales",
        "devoluciones",
        "mermas_caducidades",
        "ajustes",
        "transferencias_net",
        "delta_stock",
        "stock_final",
        "es_rotura",
        "deficit_unidades",
        "dias_rotura_consecutivos",
    ]
    df = df.select(final_cols)

    t1 = time.perf_counter()
    logger.info(
        f"Reconstruction completed in {t1 - t0:.3f} s: {len(df):,} rows generated"
    )

    # 7. Persist to Parquet if output_path is specified
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Saving Parquet with ZSTD level 3 to {out_p}...")
        df.write_parquet(out_p, compression="zstd", compression_level=3)
        file_size_mb = out_p.stat().st_size / (1024 * 1024)
        logger.info(f"Parquet saved successfully: {file_size_mb:.2f} MB")

    return df


def get_article_stock_history(
    df_or_path: str | Path | pl.DataFrame,
    articulo_raw: str,
) -> pl.DataFrame:
    """Retrieve full continuous daily stock time series for a single article.

    Parameters
    ----------
    df_or_path : str, Path, or pl.DataFrame
        Path to reconstructed Parquet file or pre-loaded DataFrame.
    articulo_raw : str
        Master article key (e.g. '010022.CNA').

    Returns
    -------
    pl.DataFrame
        Filtered and sorted DataFrame for the specified article.
    """
    if isinstance(df_or_path, (str, Path)):
        return (
            pl.scan_parquet(str(df_or_path))
            .filter(pl.col("articulo_raw") == articulo_raw)
            .sort("fecha")
            .collect()
        )
    elif isinstance(df_or_path, pl.DataFrame):
        return (
            df_or_path
            .filter(pl.col("articulo_raw") == articulo_raw)
            .sort("fecha")
        )
    else:
        raise TypeError(
            f"Expected str, Path, or pl.DataFrame, got {type(df_or_path).__name__}"
        )


def verify_mass_balance(
    df_reconstructed: pl.DataFrame,
    catalog_df: str | Path | pl.DataFrame = DEFAULT_CATALOG_PATH,
) -> dict[str, Any]:
    """Verify exact mass balance conservation against the audited 01/06/2026 snapshot.

    Parameters
    ----------
    df_reconstructed : pl.DataFrame
        Reconstructed daily stock DataFrame.
    catalog_df : str, Path, or pl.DataFrame
        Master catalog dataset with 'stock_snapshot_010626'.

    Returns
    -------
    dict[str, Any]
        Audit dictionary with discrepancy metrics, continuity errors,
        and integrity flags.
    """
    if isinstance(catalog_df, (str, Path)):
        cat = pl.read_parquet(catalog_df)
    else:
        cat = catalog_df

    cat_snap = cat.select(["articulo_raw", "stock_snapshot_010626"])
    max_date = df_reconstructed["fecha"].max()

    # Filter reconstructed stock on the closing snapshot anchor date
    snap_day = df_reconstructed.filter(pl.col("fecha") == max_date)
    comparison = snap_day.join(cat_snap, on="articulo_raw", how="inner")

    abs_diff = (
        comparison["stock_final"] - comparison["stock_snapshot_010626"]
    ).abs()
    max_article_err = float(abs_diff.max())
    mean_article_err = float(abs_diff.mean())

    total_reconstructed_snap = float(snap_day["stock_final"].sum())
    total_catalog_snap = float(cat_snap["stock_snapshot_010626"].sum())
    total_diff = abs(total_reconstructed_snap - total_catalog_snap)

    discrepant_count = int((abs_diff > 1e-6).sum())

    # Daily continuity check: stock_inicial[t] == stock_final[t-1]
    min_date = df_reconstructed["fecha"].min()
    shifted = df_reconstructed.with_columns([
        pl.col("stock_final").shift(1).over("articulo_raw").alias("prev_final")
    ]).filter(pl.col("fecha") > min_date)
    continuity_max_err = float(
        (shifted["stock_inicial"] - shifted["prev_final"]).abs().max()
    )

    # Daily step equation check: stock_final == stock_inicial + delta_stock
    step_err = float(
        (
            df_reconstructed["stock_final"]
            - (df_reconstructed["stock_inicial"] + df_reconstructed["delta_stock"])
        )
        .abs()
        .max()
    )

    # Component consistency check:
    # delta_stock == entradas - salidas_asistenciales + devoluciones - mermas_caducidades + ajustes + transferencias_net
    comp_calc = (
        df_reconstructed["entradas"]
        - df_reconstructed["salidas_asistenciales"]
        + df_reconstructed["devoluciones"]
        - df_reconstructed["mermas_caducidades"]
        + df_reconstructed["ajustes"]
        + df_reconstructed["transferencias_net"]
    )
    comp_err = float((comp_calc - df_reconstructed["delta_stock"]).abs().max())

    # Negative stock statistics
    neg_subset = df_reconstructed.filter(pl.col("stock_final") < 0.0)
    neg_days_count = len(neg_subset)
    neg_articles_count = neg_subset["articulo_raw"].n_unique()

    is_conserved = bool(
        max_article_err < 1e-6
        and total_diff < 1e-4
        and continuity_max_err < 1e-6
        and step_err < 1e-6
        and comp_err < 1e-6
    )

    return {
        "anchor_date": str(max_date),
        "articles_checked": len(comparison),
        "total_catalog_snapshot_stock": total_catalog_snap,
        "total_reconstructed_snapshot_stock": total_reconstructed_snap,
        "total_difference": total_diff,
        "max_article_error": max_article_err,
        "mean_article_error": mean_article_err,
        "discrepant_articles_count": discrepant_count,
        "continuity_max_error": continuity_max_err,
        "step_balance_max_error": step_err,
        "component_balance_max_error": comp_err,
        "negative_stock_days_count": neg_days_count,
        "negative_stock_articles_count": neg_articles_count,
        "is_conserved": is_conserved,
    }


def main() -> None:
    """CLI entry point to execute retrospective backward daily stock reconstruction."""
    parser = argparse.ArgumentParser(
        description="Retrospective backward daily stock reconstruction engine (Milestone M3)"
    )
    parser.add_argument(
        "--catalog",
        default=str(DEFAULT_CATALOG_PATH),
        help="Path to master catalog parquet file",
    )
    parser.add_argument(
        "--transactions",
        default=str(DEFAULT_TRANSACTIONS_PATH),
        help="Path to normalized transactions parquet file",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to save reconstructed daily stock parquet file",
    )
    parser.add_argument(
        "--start-date",
        default=DEFAULT_START_DATE,
        help="Start date for reconstruction (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--end-date",
        default=DEFAULT_END_DATE,
        help="Anchor end date for reconstruction (YYYY-MM-DD)",
    )

    args = parser.parse_args()

    logger.info("=== MILESTONE M3: RETROSPECTIVE DAILY STOCK RECONSTRUCTION ===")
    df = reconstruct_daily_stock(
        catalog_path=args.catalog,
        transactions_path=args.transactions,
        output_path=args.output,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    # Perform mass balance verification
    audit = verify_mass_balance(df, catalog_df=args.catalog)
    logger.info("=== MASS BALANCE AUDIT RESULTS ===")
    logger.info(f"Anchor date: {audit['anchor_date']}")
    logger.info(f"Articles audited: {audit['articles_checked']:,}")
    logger.info(f"Catalog snapshot total: {audit['total_catalog_snapshot_stock']:,.2f} UN")
    logger.info(f"Reconstructed snapshot total: {audit['total_reconstructed_snapshot_stock']:,.2f} UN")
    logger.info(f"Discrepancy: {audit['total_difference']:.8f} UN")
    logger.info(f"Max article error: {audit['max_article_error']:.12e}")
    logger.info(f"Continuity max error: {audit['continuity_max_error']:.12e}")
    logger.info(f"Component balance max error: {audit['component_balance_max_error']:.12e}")
    logger.info(f"Negative stock observations: {audit['negative_stock_days_count']:,} across {audit['negative_stock_articles_count']} articles")
    logger.info(f"Mass balance conserved: {audit['is_conserved']}")

    if not audit["is_conserved"]:
        raise RuntimeError("CRITICAL: Mass balance conservation failed!")


if __name__ == "__main__":
    main()
