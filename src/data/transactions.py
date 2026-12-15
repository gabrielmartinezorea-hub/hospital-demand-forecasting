"""Historical transactions and purchases ingestion pipeline (Milestone M2).

Ingests, normalizes, validates, and stores:
1. Historical inventory movements (Programacion/Historico_movimientos/) across 28 TSV files
   (974,988 records from 2022-01-01 to 2026-06-01).
   - Projects relevant columns from the Oracle ERP 102-column layout.
   - Classifies 28 distinct ERP transaction types into 7 canonical categories.
   - Enforces 100% referential integrity with catalogo_maestro.parquet.
   - Preserves ERP algebraic signs (positive receptions, negative dispensations, symmetrical transfers).
2. Historical purchases (Programacion/Historico_compras/) across 9 TSV files:
   - 5 Order Lines files (32 columns) deduplicated prioritizing updated 2022 exports.
   - 4 Order Headers files (22 columns).
   - Standardizes units (Caja, BX -> UN) via deterministic conversion factors.
   - Sanitizes typographical date errors (bounding to 2021-2026).
3. Supplier lead times and operational delays via relational linkage between movement receipts
   and purchase orders.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
import polars as pl

from src.data.catalog import convert_to_base_units, load_conversion_rules

# Default directory and file paths
DEFAULT_MOVEMENTS_DIR = Path("Programacion/Historico_movimientos")
DEFAULT_PURCHASES_DIR = Path("Programacion/Historico_compras")
DEFAULT_CATALOG_PATH = Path("data/processed/catalogo_maestro.parquet")
DEFAULT_TRANSACTIONS_OUTPUT_PATH = Path("data/processed/transacciones_normalizadas.parquet")
DEFAULT_COMPRAS_LINEAS_PATH = Path("data/processed/compras_lineas.parquet")
DEFAULT_COMPRAS_CABECERAS_PATH = Path("data/processed/compras_cabeceras.parquet")

# Canonical transaction typology mapping (28 ERP types -> 7 canonical categories)
CANONICAL_TRANSACTION_MAP: dict[str, str] = {
    # ENTRADA: Supply inflows (receptions, donations, loans received, manufacture)
    "Recepción de Pedido": "ENTRADA",
    "Alta por Donación": "ENTRADA",
    "Entrada por Prestamo": "ENTRADA",
    "Entrada Devolucion Prestamo": "ENTRADA",
    "Entrada Pistolas": "ENTRADA",
    "Alta por Fabricación": "ENTRADA",
    # SALIDA_ASISTENCIAL: Clinical dispensations and patient consumption
    "Baja por Consumo CA": "SALIDA_ASISTENCIAL",
    "Emisión por Orden Movimiento": "SALIDA_ASISTENCIAL",
    "Salida Consumo Estupefacientes": "SALIDA_ASISTENCIAL",
    "Baja por Consumo CA no Kardex": "SALIDA_ASISTENCIAL",
    "Salida Pistolas": "SALIDA_ASISTENCIAL",
    "Salida por Prestamo": "SALIDA_ASISTENCIAL",
    "Baja por Fabricación": "SALIDA_ASISTENCIAL",
    # DEVOLUCION_ASISTENCIAL: Clinical ward returns back to hospital pharmacy
    "Devolución de CA": "DEVOLUCION_ASISTENCIAL",
    "Devolución de CA no Kardex": "DEVOLUCION_ASISTENCIAL",
    "Devolución de Estupefacientes": "DEVOLUCION_ASISTENCIAL",
    "Devolución CA (ALMACÉN AUTOM.)": "DEVOLUCION_ASISTENCIAL",
    # CADUCIDAD_MERMA: Expired drugs, broken vials, waste
    "Baja por Caducidad": "CADUCIDAD_MERMA",
    "Devolución Estupefacientes por Caducidad": "CADUCIDAD_MERMA",
    "Reposición Estupefacientes por Caducidad en Planta": "CADUCIDAD_MERMA",
    # DEVOLUCION_PROVEEDOR: Goods returned to pharmaceutical suppliers
    "Devolver al Proveedor": "DEVOLUCION_PROVEEDOR",
    "OM Devolución a Proveedores": "DEVOLUCION_PROVEEDOR",
    "Salida Devolucion Prestamo": "DEVOLUCION_PROVEEDOR",
    # AJUSTE_INVENTARIO: Physical inventory recount corrections (+/-)
    "Alta por Recuento": "AJUSTE_INVENTARIO",
    "Baja por Recuento": "AJUSTE_INVENTARIO",
    # TRANSFERENCIA_INTERNA: Inter-subwarehouse double-entry transfers (net 0 hospital-wide)
    "Transferencia entre Almacenes": "TRANSFERENCIA_INTERNA",
    "Transferencia de Orden de Mov.": "TRANSFERENCIA_INTERNA",
    "Transferencia Subalmacenes": "TRANSFERENCIA_INTERNA",
}

# Column indices in Oracle ERP 102-column movement TSVs:
# 0: Artículo, 1: Subalmacén, 12: Fecha de Transacción, 13: Id Transacción,
# 16: Cantidad Principal, 17: UdM Principal, 21: Origen, 22: Tipo de Transacción, 38: Motivo
MOVEMENT_COL_INDICES = [0, 1, 12, 13, 16, 17, 21, 22, 38]


def get_movement_file_paths(movements_dir: str | Path = DEFAULT_MOVEMENTS_DIR) -> list[Path]:
    """Retrieve all 28 historical movement TSV files across all annual subdirectories.

    Parameters
    ----------
    movements_dir : str | Path
        Root directory containing the annual folders (2022/, 2023/, 2024/, 2025/, 2026/).

    Returns
    -------
    list[Path]
        Sorted list of 28 file paths.
    """
    root = Path(movements_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Movements directory not found: {root}")

    files = sorted(root.glob("**/*.tsv"))
    if len(files) != 28:
        warnings.warn(
            f"Expected exactly 28 movement TSV files, but found {len(files)} in {root}",
            UserWarning,
            stacklevel=2,
        )
    return files


def ingest_movements(
    movements_dir: str | Path = DEFAULT_MOVEMENTS_DIR,
    output_path: str | Path | None = DEFAULT_TRANSACTIONS_OUTPUT_PATH,
    catalog_path: str | Path | None = DEFAULT_CATALOG_PATH,
    as_pandas: bool = False,
) -> pl.DataFrame | pd.DataFrame:
    """Ingest and normalize all 28 movement TSV files (974,988 records).

    Parameters
    ----------
    movements_dir : str | Path
        Root directory of movement TSVs.
    output_path : str | Path | None
        Destination parquet file path. If provided, writes parquet with ZSTD compression.
    catalog_path : str | Path | None
        Path to catalogo_maestro.parquet for referential integrity validation.
    as_pandas : bool, default False
        Whether to return the result as a pandas DataFrame instead of polars.

    Returns
    -------
    pl.DataFrame | pd.DataFrame
        Normalized transactions DataFrame with 974,988 records.
    """
    files = get_movement_file_paths(movements_dir)
    if not files:
        raise ValueError(f"No TSV files found in movements directory: {movements_dir}")

    dfs: list[pl.DataFrame] = []
    for f in files:
        df_chunk = pl.read_csv(
            str(f),
            separator="\t",
            encoding="latin1",
            columns=MOVEMENT_COL_INDICES,
            infer_schema_length=0,
        )
        dfs.append(df_chunk)

    raw_df = pl.concat(dfs)

    # Rename projected columns
    raw_df.columns = [
        "articulo_raw",
        "subalmacen",
        "fecha_transaccion_str",
        "id_transaccion",
        "cantidad_principal_str",
        "udm_principal",
        "origen",
        "tipo_transaccion",
        "motivo",
    ]

    # Clean and transform
    df = raw_df.with_columns(
        [
            pl.col("articulo_raw").str.strip_chars(),
            pl.col("subalmacen").str.strip_chars(),
            pl.col("id_transaccion").str.strip_chars().cast(pl.Int64, strict=False),
            pl.col("tipo_transaccion").str.strip_chars(),
            pl.col("udm_principal").str.strip_chars(),
            pl.col("origen").str.strip_chars(),
            pl.col("motivo").str.strip_chars(),
            pl.col("cantidad_principal_str")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .alias("cantidad_principal"),
            pl.col("fecha_transaccion_str")
            .str.to_datetime("%d-%m-%Y %H:%M:%S", strict=False)
            .alias("fecha_transaccion"),
        ]
    ).with_columns(
        [
            pl.col("fecha_transaccion").dt.date().alias("fecha"),
        ]
    )

    # Replace empty strings with None in motivo and origen
    df = df.with_columns(
        [
            pl.when(pl.col("motivo") == "").then(None).otherwise(pl.col("motivo")).alias("motivo"),
            pl.when(pl.col("origen") == "").then(None).otherwise(pl.col("origen")).alias("origen"),
        ]
    )

    # Map canonical transaction categories
    canonical_expr = pl.col("tipo_transaccion").replace_strict(
        CANONICAL_TRANSACTION_MAP, default="OTRO"
    )
    df = df.with_columns(canonical_expr.alias("categoria_canonica"))

    # Reorder and project final schema
    cols_order = [
        "id_transaccion",
        "fecha_transaccion",
        "fecha",
        "articulo_raw",
        "tipo_transaccion",
        "categoria_canonica",
        "subalmacen",
        "cantidad_principal",
        "udm_principal",
        "origen",
        "motivo",
    ]
    df = df.select(cols_order)

    # Referential integrity validation against master catalog
    cat_file = Path(catalog_path) if catalog_path else None
    if cat_file and cat_file.is_file():
        cat_df = pl.read_parquet(str(cat_file), columns=["articulo_raw"])
        valid_articles = set(cat_df["articulo_raw"].to_list())
        movement_articles = set(df["articulo_raw"].unique().to_list())
        unmapped = movement_articles - valid_articles
        if unmapped:
            raise ValueError(
                f"Referential integrity failure: {len(unmapped)} article codes in movements "
                f"do not exist in catalogo_maestro.parquet: {sorted(list(unmapped))[:10]}"
            )

    # Save to parquet if requested
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(str(out), compression="zstd")

    if as_pandas:
        return df.to_pandas()
    return df


def ingest_purchases(
    purchases_dir: str | Path = DEFAULT_PURCHASES_DIR,
    lines_output_path: str | Path | None = DEFAULT_COMPRAS_LINEAS_PATH,
    headers_output_path: str | Path | None = DEFAULT_COMPRAS_CABECERAS_PATH,
    conversion_path: str | Path | None = None,
    filter_typo_rows: bool = False,
    as_pandas: bool = True,
) -> tuple[pd.DataFrame | pl.DataFrame, pd.DataFrame | pl.DataFrame]:
    """Ingest, discriminate, deduplicate, and normalize the 9 purchase files.

    Discrimination logic:
    - 5 files with 32 columns are order lines (fnd_gfm_77156987, 77157002, 77157005, 77157019, 77216256).
    - 4 files with 22 columns are order headers (fnd_gfm_77216372, 77216375, 77216392, 77216404).

    Deduplication:
    - Prioritizes updated 2022 export fnd_gfm_77216256.tsv over earlier fnd_gfm_77156987.tsv
      by taking unique records on ('numero', 'linea', 'envio').

    Unit Conversion:
    - Converts lines with packaging units ('Caja', 'BX') to clinical base units ('UN')
      using the conversion rules table.

    Date Sanitization:
    - Sanitizes dates bounding them to valid operational range [2021, 2026], setting typo
      years (e.g. 2260, 2033) to null/NaT.

    Parameters
    ----------
    purchases_dir : str | Path
        Directory containing purchase TSV exports.
    lines_output_path : str | Path | None
        Destination parquet path for order lines.
    headers_output_path : str | Path | None
        Destination parquet path for order headers.
    conversion_path : str | Path | None
        Path to conversion table TSV (defaults to standard path).
    filter_typo_rows : bool, default False
        If True, drops lines with typo dates outside 2021-2026 rather than setting date to NaT.
    as_pandas : bool, default True
        Whether to return results as pandas DataFrames instead of polars.

    Returns
    -------
    tuple[pd.DataFrame | pl.DataFrame, pd.DataFrame | pl.DataFrame]
        Tuple containing (df_lines, df_headers).
    """
    root = Path(purchases_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Purchases directory not found: {root}")

    all_tsv_files = sorted(root.glob("*.tsv"))
    if len(all_tsv_files) != 9:
        warnings.warn(
            f"Expected 9 purchase files in {root}, found {len(all_tsv_files)}",
            UserWarning,
            stacklevel=2,
        )

    # 1. Discriminate files by column count
    lines_files: list[Path] = []
    headers_files: list[Path] = []

    for f in all_tsv_files:
        with open(f, "r", encoding="latin1") as fp:
            first_line = fp.readline()
            col_count = len(first_line.split("\t"))
            if col_count >= 30:
                lines_files.append(f)
            elif col_count >= 20:
                headers_files.append(f)
            else:
                warnings.warn(f"Unrecognized file structure in {f}: {col_count} cols", UserWarning)

    # Order line files so that fnd_gfm_77216256.tsv (updated 2022) comes before fnd_gfm_77156987.tsv
    def line_file_sort_key(p: Path) -> int:
        if "77216256" in p.name:
            return 0
        if "77156987" in p.name:
            return 99
        return 1

    lines_files = sorted(lines_files, key=line_file_sort_key)

    # 2. Ingest Lines
    line_dfs: list[pl.DataFrame] = []
    for f in lines_files:
        ldf = pl.read_csv(str(f), separator="\t", encoding="latin1", infer_schema_length=0)
        line_dfs.append(ldf)

    raw_lines = pl.concat(line_dfs)

    # Deduplicate keeping the first occurrence (77216256 takes priority over 77156987)
    c_num = raw_lines.columns[0]
    c_lin = raw_lines.columns[4]
    c_env = raw_lines.columns[5]
    dedup_lines = raw_lines.unique(subset=[c_num, c_lin, c_env], keep="first", maintain_order=True)

    # Line columns mapping
    line_col_map = {
        dedup_lines.columns[0]: "numero",
        dedup_lines.columns[1]: "expediente",
        dedup_lines.columns[2]: "centro_actividad",
        dedup_lines.columns[3]: "pedido_parcial",
        dedup_lines.columns[4]: "linea",
        dedup_lines.columns[5]: "envio",
        dedup_lines.columns[6]: "articulo_raw",
        dedup_lines.columns[7]: "udm",
        dedup_lines.columns[8]: "organizacion_envio",
        dedup_lines.columns[9]: "importe_envio",
        dedup_lines.columns[10]: "fecha_en_vigor",
        dedup_lines.columns[11]: "fecha_vencimiento",
        dedup_lines.columns[12]: "cantidad",
        dedup_lines.columns[13]: "cantidad_pendiente",
        dedup_lines.columns[14]: "cantidad_recibida",
        dedup_lines.columns[15]: "cantidad_aceptada",
        dedup_lines.columns[16]: "cantidad_rechazada",
        dedup_lines.columns[17]: "cantidad_facturada",
        dedup_lines.columns[18]: "cantidad_cancelada",
        dedup_lines.columns[19]: "proveedor",
        dedup_lines.columns[20]: "direccion_proveedor",
        dedup_lines.columns[21]: "divisa",
        dedup_lines.columns[22]: "comprador",
        dedup_lines.columns[23]: "estado_autorizacion",
        dedup_lines.columns[24]: "fecha_requerida_str",
        dedup_lines.columns[25]: "opcion_confrontacion_facturas",
        dedup_lines.columns[26]: "pais_origen",
        dedup_lines.columns[27]: "estado_acuse_recibo",
        dedup_lines.columns[28]: "motivo_acuse_recibo",
        dedup_lines.columns[30]: "cantidad_financiada",
    }

    lines = dedup_lines.select(list(line_col_map.keys())).rename(line_col_map)

    # Conversion factor lookup
    raw_conv_map, clean_conv_map, _ = (
        load_conversion_rules(conversion_path)
        if conversion_path
        else load_conversion_rules()
    )

    art_list = lines["articulo_raw"].to_list()
    udm_list = lines["udm"].to_list()
    factors: list[float] = []
    for art, uom in zip(art_list, udm_list):
        art_str = str(art).strip()
        uom_clean = str(uom).strip().lower()
        if uom_clean in {"un", "unidad", "unidades", "ud", "uds", "1", ""}:
            factors.append(1.0)
        elif "caja" in uom_clean or uom_clean == "bx":
            clean_code = art_str[:-4] if art_str.endswith(".CNA") else art_str
            fac = raw_conv_map.get(art_str, clean_conv_map.get(clean_code, 1.0))
            factors.append(float(fac))
        else:
            factors.append(1.0)

    # Cast and clean lines
    lines = lines.with_columns(
        [
            pl.col("numero").str.strip_chars(),
            pl.col("articulo_raw").str.strip_chars(),
            pl.col("udm").str.strip_chars(),
            pl.col("proveedor").str.strip_chars(),
            pl.col("linea").str.strip_chars().cast(pl.Int64, strict=False),
            pl.col("envio").str.strip_chars().cast(pl.Int64, strict=False),
            pl.col("cantidad")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_pendiente")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_recibida")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_aceptada")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_rechazada")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_facturada")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("cantidad_cancelada")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0),
            pl.col("importe_envio")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False),
            pl.col("cantidad_financiada")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False),
            pl.Series("factor_conversion", factors),
            pl.lit("UN").alias("udm_base"),
            pl.col("fecha_requerida_str")
            .str.to_datetime("%d-%m-%Y %H:%M:%S", strict=False)
            .alias("fecha_requerida_raw"),
            pl.col("fecha_en_vigor")
            .str.to_datetime("%d-%m-%Y %H:%M:%S", strict=False)
            .alias("fecha_en_vigor"),
            pl.col("fecha_vencimiento")
            .str.to_datetime("%d-%m-%Y %H:%M:%S", strict=False)
            .alias("fecha_vencimiento"),
        ]
    )

    # Compute base quantities and sanitize dates
    lines = lines.with_columns(
        [
            (pl.col("cantidad") * pl.col("factor_conversion")).alias("cantidad_base"),
            (pl.col("cantidad_recibida") * pl.col("factor_conversion")).alias(
                "cantidad_recibida_base"
            ),
            pl.when(
                pl.col("fecha_requerida_raw").is_not_null()
                & (pl.col("fecha_requerida_raw").dt.year() >= 2021)
                & (pl.col("fecha_requerida_raw").dt.year() <= 2026)
            )
            .then(pl.col("fecha_requerida_raw"))
            .otherwise(None)
            .alias("fecha_requerida"),
            pl.when(
                pl.col("fecha_requerida_raw").is_not_null()
                & (pl.col("fecha_requerida_raw").dt.year() >= 2021)
                & (pl.col("fecha_requerida_raw").dt.year() <= 2026)
            )
            .then(True)
            .otherwise(False)
            .alias("es_fecha_requerida_valida"),
        ]
    ).drop(["fecha_requerida_str", "fecha_requerida_raw"])

    if filter_typo_rows:
        lines = lines.filter(pl.col("es_fecha_requerida_valida"))

    # 3. Ingest Headers
    head_dfs: list[pl.DataFrame] = []
    for f in headers_files:
        hdf = pl.read_csv(str(f), separator="\t", encoding="latin1", infer_schema_length=0)
        head_dfs.append(hdf)

    raw_heads = pl.concat(head_dfs)

    head_col_map = {
        raw_heads.columns[0]: "numero",
        raw_heads.columns[1]: "expediente",
        raw_heads.columns[2]: "sip",
        raw_heads.columns[3]: "pedido_parcial",
        raw_heads.columns[4]: "revision",
        raw_heads.columns[5]: "descripcion",
        raw_heads.columns[6]: "tipo",
        raw_heads.columns[7]: "es_global",
        raw_heads.columns[8]: "activar_todos_sitios",
        raw_heads.columns[9]: "estado_aprobacion",
        raw_heads.columns[10]: "cambiar_estado",
        raw_heads.columns[11]: "fecha_pedido_str",
        raw_heads.columns[12]: "proveedor",
        raw_heads.columns[13]: "direccion_proveedor",
        raw_heads.columns[14]: "divisa",
        raw_heads.columns[15]: "importe_str",
        raw_heads.columns[16]: "importe_confrontado_str",
        raw_heads.columns[17]: "comprador",
        raw_heads.columns[18]: "estado_cierre",
        raw_heads.columns[19]: "cancelado",
    }

    heads = raw_heads.select(list(head_col_map.keys())).rename(head_col_map)
    heads = heads.with_columns(
        [
            pl.col("numero").str.strip_chars(),
            pl.col("proveedor").str.strip_chars(),
            pl.col("fecha_pedido_str")
            .str.to_datetime("%d-%m-%Y %H:%M:%S", strict=False)
            .alias("fecha_pedido_raw"),
            pl.col("importe_str")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .alias("importe"),
            pl.col("importe_confrontado_str")
            .str.strip_chars()
            .str.replace(",", ".")
            .cast(pl.Float64, strict=False)
            .alias("importe_confrontado"),
        ]
    )

    # Sanitize header dates
    heads = heads.with_columns(
        [
            pl.when(
                pl.col("fecha_pedido_raw").is_not_null()
                & (pl.col("fecha_pedido_raw").dt.year() >= 2021)
                & (pl.col("fecha_pedido_raw").dt.year() <= 2026)
            )
            .then(pl.col("fecha_pedido_raw"))
            .otherwise(None)
            .alias("fecha_pedido"),
        ]
    ).drop(["fecha_pedido_str", "fecha_pedido_raw", "importe_str", "importe_confrontado_str"])

    # Deduplicate headers by numero if necessary
    heads = heads.unique(subset=["numero"], keep="first", maintain_order=True)

    # Save to parquet if paths provided
    if lines_output_path is not None:
        p_lines = Path(lines_output_path)
        p_lines.parent.mkdir(parents=True, exist_ok=True)
        lines.write_parquet(str(p_lines), compression="zstd")

    if headers_output_path is not None:
        p_heads = Path(headers_output_path)
        p_heads.parent.mkdir(parents=True, exist_ok=True)
        heads.write_parquet(str(p_heads), compression="zstd")

    if as_pandas:
        return lines.to_pandas(), heads.to_pandas()
    return lines, heads


def compute_supplier_lead_times(
    movements: pl.DataFrame | pd.DataFrame | str | Path | None = None,
    purchases_lines: pd.DataFrame | pl.DataFrame | str | Path | None = None,
    purchases_headers: pd.DataFrame | pl.DataFrame | str | Path | None = None,
    filter_outliers: bool = False,
    as_pandas: bool = True,
) -> pd.DataFrame | pl.DataFrame:
    """Compute supplier lead times and delivery delays.

    Joins movement receipts ('Recepción de Pedido', linking 'origen' to PO 'numero')
    with purchases lines and headers.

    Calculates:
    - lead_time_dias: (fecha_recepcion - fecha_pedido) in fractional days
    - retraso_entrega_dias: (fecha_recepcion - fecha_requerida) in fractional days
    - Flags for realistic operational bounds:
      - es_lead_time_valido: 0 <= lead_time_dias <= 180
      - es_retraso_valido: -30 <= retraso_entrega_dias <= 180

    Parameters
    ----------
    movements : pl.DataFrame | pd.DataFrame | str | Path | None
        Normalized movements table, path to parquet, or None to auto-load.
    purchases_lines : pd.DataFrame | pl.DataFrame | str | Path | None
        Normalized purchases lines table, path to parquet, or None to auto-load.
    purchases_headers : pd.DataFrame | pl.DataFrame | str | Path | None
        Normalized purchases headers table, path to parquet, or None to auto-load.
    filter_outliers : bool, default False
        If True, restricts the returned records to valid delays and lead times.
    as_pandas : bool, default True
        Whether to return a pandas DataFrame instead of polars.

    Returns
    -------
    pd.DataFrame | pl.DataFrame
        Joined receipt performance dataset.
    """
    # 1. Load or resolve movements
    if movements is None:
        if DEFAULT_TRANSACTIONS_OUTPUT_PATH.is_file():
            mov_pl = pl.read_parquet(str(DEFAULT_TRANSACTIONS_OUTPUT_PATH))
        else:
            mov_pl = ingest_movements(as_pandas=False)  # type: ignore[assignment]
    elif isinstance(movements, (str, Path)):
        mov_pl = pl.read_parquet(str(movements))
    elif isinstance(movements, pd.DataFrame):
        mov_pl = pl.from_pandas(movements)
    else:
        mov_pl = movements

    # Filter to receipts with non-empty PO numbers
    receptions = mov_pl.filter(
        (pl.col("tipo_transaccion") == "Recepción de Pedido")
        & pl.col("origen").is_not_null()
        & (pl.col("origen") != "")
    ).select(
        [
            pl.col("id_transaccion"),
            pl.col("fecha_transaccion").alias("fecha_recepcion"),
            pl.col("articulo_raw"),
            pl.col("subalmacen"),
            pl.col("cantidad_principal").alias("cantidad_recibida_mov"),
            pl.col("origen").alias("numero_po"),
        ]
    )

    # 2. Load or resolve purchases lines
    if purchases_lines is None:
        if DEFAULT_COMPRAS_LINEAS_PATH.is_file():
            lines_pl = pl.read_parquet(str(DEFAULT_COMPRAS_LINEAS_PATH))
        else:
            lines_pl, _ = ingest_purchases(as_pandas=False)  # type: ignore[assignment]
    elif isinstance(purchases_lines, (str, Path)):
        lines_pl = pl.read_parquet(str(purchases_lines))
    elif isinstance(purchases_lines, pd.DataFrame):
        lines_pl = pl.from_pandas(purchases_lines)
    else:
        lines_pl = purchases_lines

    lines_sel = lines_pl.select(
        [
            pl.col("numero").alias("numero_po"),
            pl.col("articulo_raw"),
            pl.col("linea"),
            pl.col("envio"),
            pl.col("cantidad").alias("cantidad_pedida"),
            pl.col("cantidad_base").alias("cantidad_pedida_base"),
            pl.col("cantidad_recibida").alias("cantidad_recibida_linea"),
            pl.col("cantidad_recibida_base").alias("cantidad_recibida_linea_base"),
            pl.col("proveedor"),
            pl.col("fecha_requerida"),
            pl.col("es_fecha_requerida_valida"),
        ]
    )

    # 3. Load or resolve purchases headers
    if purchases_headers is None:
        if DEFAULT_COMPRAS_CABECERAS_PATH.is_file():
            heads_pl = pl.read_parquet(str(DEFAULT_COMPRAS_CABECERAS_PATH))
        else:
            _, heads_pl = ingest_purchases(as_pandas=False)  # type: ignore[assignment]
    elif isinstance(purchases_headers, (str, Path)):
        heads_pl = pl.read_parquet(str(purchases_headers))
    elif isinstance(purchases_headers, pd.DataFrame):
        heads_pl = pl.from_pandas(purchases_headers)
    else:
        heads_pl = purchases_headers

    heads_sel = heads_pl.select(
        [
            pl.col("numero").alias("numero_po"),
            pl.col("fecha_pedido"),
        ]
    )

    # 4. Join lines and headers
    purchases = lines_sel.join(heads_sel, on="numero_po", how="left")

    # 5. Join movement receipts with purchases on (numero_po, articulo_raw)
    joined = receptions.join(purchases, on=["numero_po", "articulo_raw"], how="inner")

    # 6. Calculate lead times and delays
    result = joined.with_columns(
        [
            (
                (pl.col("fecha_recepcion") - pl.col("fecha_pedido")).dt.total_seconds() / 86400.0
            ).alias("lead_time_dias"),
            (
                (pl.col("fecha_recepcion") - pl.col("fecha_requerida")).dt.total_seconds() / 86400.0
            ).alias("retraso_entrega_dias"),
        ]
    ).with_columns(
        [
            pl.when(
                pl.col("lead_time_dias").is_not_null()
                & (pl.col("lead_time_dias") >= 0.0)
                & (pl.col("lead_time_dias") <= 180.0)
            )
            .then(True)
            .otherwise(False)
            .alias("es_lead_time_valido"),
            pl.when(
                pl.col("retraso_entrega_dias").is_not_null()
                & (pl.col("retraso_entrega_dias") >= -30.0)
                & (pl.col("retraso_entrega_dias") <= 180.0)
            )
            .then(True)
            .otherwise(False)
            .alias("es_retraso_valido"),
        ]
    )

    if filter_outliers:
        result = result.filter(pl.col("es_retraso_valido"))

    if as_pandas:
        return result.to_pandas()
    return result


def main() -> None:
    """Execute complete Milestone M2 ingestion pipeline and print statistics."""
    print("=" * 70)
    print("Executing Milestone M2: Transactions & Purchases Ingestion Pipeline")
    print("=" * 70)

    # 1. Ingest movements
    print("\n1. Ingesting 28 historical movement files...")
    mov_df = ingest_movements()
    print(f"   Successfully processed {len(mov_df):,} movement records.")
    print(f"   Date range: {mov_df['fecha'].min()} to {mov_df['fecha'].max()}")
    print("   Canonical typology breakdown:")
    type_counts = mov_df.group_by("categoria_canonica").len().sort("len", descending=True)
    for row in type_counts.iter_rows():
        print(f"     - {row[0]:25}: {row[1]:,}")

    # 2. Ingest purchases
    print("\n2. Ingesting 9 historical purchase files...")
    p_lines, p_heads = ingest_purchases(as_pandas=False)
    print(f"   Deduplicated order lines: {len(p_lines):,}")
    print(f"   Order headers: {len(p_heads):,}")
    print(f"   Total ordered base quantity (UN): {p_lines['cantidad_base'].sum():,.1f}")
    print(
        f"   Total received base quantity (UN): {p_lines['cantidad_recibida_base'].sum():,.1f}"
    )

    # 3. Compute supplier lead times
    print("\n3. Linking movement receipts to purchases for supplier lead times...")
    lt_df = compute_supplier_lead_times(mov_df, p_lines, p_heads, as_pandas=True)
    print(f"   Successfully matched {len(lt_df):,} delivery receipts.")
    val_lt = lt_df[lt_df["es_lead_time_valido"]]["lead_time_dias"]
    val_ret = lt_df[lt_df["es_retraso_valido"]]["retraso_entrega_dias"]
    print(f"   Median replenishment lead time: {val_lt.median():.2f} days")
    print(f"   Median delivery delay (retraso): {val_ret.median():.2f} days")
    print(f"   P75 delivery delay: {val_ret.quantile(0.75):.2f} days")

    print("\n" + "=" * 70)
    print("Milestone M2 Ingestion Pipeline completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
