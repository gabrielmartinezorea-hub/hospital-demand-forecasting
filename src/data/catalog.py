"""Master pharmaceutical catalog unification module (Milestone M1).

Consolidates the hospital master reference catalog (~4,000 references, exactly 4,115
references) by performing a full outer union across:
1. Programacion/Relacion_codigos/Relacion_codigos.tsv
2. Programacion/Relacion_codigos/Planificacion_stock_010626.xls
3. Programacion/Stock 01-06-26/XXORL_Exportación_a_Excel_de_e_010626.xls
4. Programacion/Conversion unidades-cajas/fnd_gfm_77213247.tsv
5. Active historical mover 012801.CNA from movement transactions.

Preserves exact verbatim string codes (articulo_raw) and leading zeros (516+ items),
extracts clean keys, calculates deterministic box-to-unit conversions, aggregates
hospital-level and GENERAL warehouse ERP planning parameters, and attaches audited
snapshot quantities and valuations at 01/06/2026.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import warnings

import numpy as np
import pandas as pd
import polars as pl

from src.utils.tsv_loader import load_tsv
from src.utils.xml_excel import read_xml_spreadsheet

# Default filepaths relative to project root
DEFAULT_RELACION_CODIGOS_PATH = Path("Programacion/Relacion_codigos/Relacion_codigos.tsv")
DEFAULT_PLANIFICACION_STOCK_PATH = Path(
    "Programacion/Relacion_codigos/Planificacion_stock_010626.xls"
)
DEFAULT_SNAPSHOT_STOCK_PATH = Path(
    "Programacion/Stock 01-06-26/XXORL_Exportación_a_Excel_de_e_010626.xls"
)
DEFAULT_CONVERSION_PATH = Path("Programacion/Conversion unidades-cajas/fnd_gfm_77213247.tsv")
DEFAULT_STOCK_VALORADO_PATH = Path("Programacion/Precio_medicamentos/Stock valorado logis.xlsx")
DEFAULT_OUTPUT_PARQUET_PATH = Path("data/processed/catalogo_maestro.parquet")

# Module-level cache for conversion tables to accelerate repeat lookups
_CACHED_CONVERSION_MAP: dict[str, float] | None = None
_CACHED_MULTI_UNIT_MAP: dict[tuple[str, str], float] | None = None


def normalize_article_code(code: str) -> tuple[str, str, str | None, bool]:
    """Normalize raw ERP article code into standard identifiers.

    Parameters
    ----------
    code : str
        Verbatim article code string from ERP export.

    Returns
    -------
    tuple[str, str, str | None, bool]
        - articulo_raw: Verbatim string stripped of surrounding whitespace.
        - articulo_clean: String stripped of trailing '.CNA' if present.
        - codigo_nacional_6: 6-digit zero-padded Spanish National Code (CN),
          or None if non-numeric/formula.
        - es_cna: True if raw code ends with '.CNA', False otherwise.
    """
    raw = str(code).strip()
    es_cna = raw.endswith(".CNA")
    clean = raw[:-4] if es_cna else raw

    if clean.isdigit():
        cn6 = clean.zfill(6)
    else:
        cn6 = None

    return raw, clean, cn6, es_cna


def load_conversion_rules(
    conversion_path: str | Path = DEFAULT_CONVERSION_PATH,
) -> tuple[dict[str, float], dict[str, float], dict[tuple[str, str], float]]:
    """Load and parse conversion rules from fnd_gfm_77213247.tsv.

    Parameters
    ----------
    conversion_path : str | Path
        Path to conversion table TSV.

    Returns
    -------
    tuple of three dictionaries:
        1. raw_caja_map: dict mapping articulo_raw -> conversion factor for 'Caja'.
        2. clean_caja_map: dict mapping articulo_clean -> conversion factor for 'Caja'.
        3. multi_unit_map: dict mapping (articulo_raw, unidad) -> conversion factor.
    """
    global _CACHED_CONVERSION_MAP, _CACHED_MULTI_UNIT_MAP

    conv_df = load_tsv(conversion_path)
    col_art = conv_df.columns[0]
    col_uom = conv_df.columns[1]
    col_factor = conv_df.columns[3]

    conv_df[col_art] = conv_df[col_art].dropna().astype(str).str.strip()
    conv_df[col_uom] = conv_df[col_uom].dropna().astype(str).str.strip()
    conv_df["factor_num"] = pd.to_numeric(
        conv_df[col_factor].astype(str).str.replace(",", "."), errors="coerce"
    ).fillna(1.0)

    # Multi-unit composite lookup: (articulo_raw, unidad) -> factor
    multi_unit_map: dict[tuple[str, str], float] = {}
    for _, row in conv_df.iterrows():
        art = row[col_art]
        uom = row[col_uom]
        fac = float(row["factor_num"])
        multi_unit_map[(art, uom)] = fac
        # Also map clean key for multi-unit
        if art.endswith(".CNA"):
            multi_unit_map[(art[:-4], uom)] = fac

    # Filter for 'Caja' units
    cajas = conv_df[conv_df[col_uom] == "Caja"]
    raw_caja_map: dict[str, float] = dict(zip(cajas[col_art], cajas["factor_num"].astype(float)))

    clean_caja_map: dict[str, float] = {}
    for art, fac in raw_caja_map.items():
        clean = art[:-4] if art.endswith(".CNA") else art
        clean_caja_map[clean] = fac

    _CACHED_CONVERSION_MAP = raw_caja_map
    _CACHED_MULTI_UNIT_MAP = multi_unit_map

    return raw_caja_map, clean_caja_map, multi_unit_map


def convert_to_base_units(
    articulo_raw: str,
    cantidad: float | int,
    unidad: str | None,
    conversion_map: dict[str, float] | None = None,
    multi_unit_map: dict[tuple[str, str], float] | None = None,
) -> float:
    """Deterministically convert a transactional or purchase quantity to base units ('UN').

    Parameters
    ----------
    articulo_raw : str
        Verbatim article code (e.g. '010003.CNA', '914070').
    cantidad : float | int
        Quantity in transactional packaging unit.
    unidad : str | None
        Packaging unit of the transaction (e.g. 'Caja', 'UN', 'Unidad').
    conversion_map : dict[str, float] | None
        Optional dictionary mapping article code to box conversion factor.
        If None, uses module-cached or loaded rules from fnd_gfm_77213247.tsv.
    multi_unit_map : dict[tuple[str, str], float] | None
        Optional dictionary mapping (article, unit) to conversion factor.

    Returns
    -------
    float
        Homogeneous quantity in base units ('UN').
    """
    if cantidad is None or pd.isna(cantidad):
        return 0.0

    qty = float(cantidad)
    if unidad is None or pd.isna(unidad):
        return qty

    u_clean = str(unidad).strip()
    u_lower = u_clean.lower()

    # Base clinical units require no conversion (factor 1.0)
    if u_lower in {"un", "unidad", "unidades", "ud", "uds", "1", ""}:
        return qty

    # Check cached rules if not provided
    global _CACHED_CONVERSION_MAP, _CACHED_MULTI_UNIT_MAP
    if conversion_map is None:
        if _CACHED_CONVERSION_MAP is None:
            load_conversion_rules()
        conversion_map = _CACHED_CONVERSION_MAP or {}

    if multi_unit_map is None:
        if _CACHED_MULTI_UNIT_MAP is None:
            load_conversion_rules()
        multi_unit_map = _CACHED_MULTI_UNIT_MAP or {}

    art_str = str(articulo_raw).strip()
    art_clean = art_str[:-4] if art_str.endswith(".CNA") else art_str

    # Direct multi-unit lookup
    if (art_str, u_clean) in multi_unit_map:
        return qty * multi_unit_map[(art_str, u_clean)]
    if (art_clean, u_clean) in multi_unit_map:
        return qty * multi_unit_map[(art_clean, u_clean)]

    # Packaging unit 'Caja' or 'BX' lookup
    if "caja" in u_lower or u_lower == "bx":
        if art_str in conversion_map:
            return qty * conversion_map[art_str]
        if art_clean in conversion_map:
            return qty * conversion_map[art_clean]
        # Unmapped box fallback: default factor 1.0
        return qty * 1.0

    # Fallback to 1.0 for unknown units
    return qty * 1.0


def build_master_catalog(
    relacion_codigos_path: str | Path = DEFAULT_RELACION_CODIGOS_PATH,
    planificacion_stock_path: str | Path = DEFAULT_PLANIFICACION_STOCK_PATH,
    snapshot_stock_path: str | Path = DEFAULT_SNAPSHOT_STOCK_PATH,
    conversion_path: str | Path = DEFAULT_CONVERSION_PATH,
    stock_valorado_path: str | Path | None = DEFAULT_STOCK_VALORADO_PATH,
    output_path: str | Path | None = DEFAULT_OUTPUT_PARQUET_PATH,
) -> pd.DataFrame:
    """Build the unified master catalog across all authoritative ERP sources.

    Parameters
    ----------
    relacion_codigos_path : str | Path
        Path to Relacion_codigos.tsv.
    planificacion_stock_path : str | Path
        Path to Planificacion_stock_010626.xls (XML SpreadsheetML 2003).
    snapshot_stock_path : str | Path
        Path to XXORL_Exportación_a_Excel_de_e_010626.xls (XML SpreadsheetML 2003).
    conversion_path : str | Path
        Path to fnd_gfm_77213247.tsv.
    stock_valorado_path : str | Path | None
        Optional path to Stock valorado logis.xlsx for secondary unit cost fallback.
    output_path : str | Path | None
        Path where the resulting Parquet file should be saved.
        If None, file is not saved to disk.

    Returns
    -------
    pd.DataFrame
        Consolidated master catalog DataFrame with exactly 4,115 rows.
    """
    # -------------------------------------------------------------------------
    # 1. Ingest Relacion_codigos.tsv
    # -------------------------------------------------------------------------
    rc_df = load_tsv(relacion_codigos_path)
    col_rc_art = rc_df.columns[0]
    col_rc_desc = rc_df.columns[1]
    col_rc_desc_larga = rc_df.columns[2]
    col_rc_estado = rc_df.columns[4]

    rc_df[col_rc_art] = rc_df[col_rc_art].dropna().astype(str).str.strip()
    rc_df = rc_df[rc_df[col_rc_art] != ""].drop_duplicates(subset=[col_rc_art])
    arts_rc = set(rc_df[col_rc_art])

    rc_map_desc = {
        art: str(d).strip()
        for art, d in zip(rc_df[col_rc_art], rc_df[col_rc_desc])
        if pd.notna(d) and str(d).strip() not in ("", "nan")
    }
    rc_map_desc_larga = {
        art: str(d).strip()
        for art, d in zip(rc_df[col_rc_art], rc_df[col_rc_desc_larga])
        if pd.notna(d) and str(d).strip() not in ("", "nan")
    }
    rc_map_estado = {
        art: str(e).strip()
        for art, e in zip(rc_df[col_rc_art], rc_df[col_rc_estado])
        if pd.notna(e) and str(e).strip() not in ("", "nan")
    }

    # -------------------------------------------------------------------------
    # 2. Ingest Planificacion_stock_010626.xls
    # -------------------------------------------------------------------------
    ps_df = read_xml_spreadsheet(planificacion_stock_path, header_row_idx=7)
    col_ps_grp = ps_df.columns[1]
    col_ps_subg = ps_df.columns[2]
    col_ps_fam = ps_df.columns[3]
    col_ps_subf = ps_df.columns[4]
    col_ps_art = ps_df.columns[5]
    col_ps_desc = ps_df.columns[6]
    col_ps_alm = ps_df.columns[10]
    col_ps_cmd = ps_df.columns[11]
    col_ps_planif = ps_df.columns[13]
    col_ps_tipo = ps_df.columns[14]
    col_ps_min = ps_df.columns[15]
    col_ps_max = ps_df.columns[16]
    col_ps_dias_seg = ps_df.columns[17]
    col_ps_dias_abast = ps_df.columns[18]

    ps_df[col_ps_art] = ps_df[col_ps_art].dropna().astype(str).str.strip()
    ps_df = ps_df[ps_df[col_ps_art] != ""]
    arts_ps = set(ps_df[col_ps_art])

    # Convert numeric planning columns
    ps_df["min_num"] = pd.to_numeric(
        ps_df[col_ps_min].astype(str).str.replace(",", "."), errors="coerce"
    )
    ps_df["max_num"] = pd.to_numeric(
        ps_df[col_ps_max].astype(str).str.replace(",", "."), errors="coerce"
    )
    ps_df["cmd_num"] = pd.to_numeric(
        ps_df[col_ps_cmd].astype(str).str.replace(",", "."), errors="coerce"
    )
    ps_df["dias_seg_num"] = pd.to_numeric(
        ps_df[col_ps_dias_seg].astype(str).str.replace(",", "."), errors="coerce"
    )
    ps_df["dias_abast_num"] = pd.to_numeric(
        ps_df[col_ps_dias_abast].astype(str).str.replace(",", "."), errors="coerce"
    )

    # General warehouse slice (each article appears at most once)
    ps_gen = (
        ps_df[ps_df[col_ps_alm] == "GENERAL"]
        .drop_duplicates(subset=[col_ps_art])
        .set_index(col_ps_art)
    )

    # First available row per article (fallback for articles not present in GENERAL)
    ps_first = ps_df.drop_duplicates(subset=[col_ps_art]).set_index(col_ps_art)

    # Hospital aggregate totals across all warehouses
    ps_hosp_min = ps_df.groupby(col_ps_art)["min_num"].sum(min_count=1)
    ps_hosp_max = ps_df.groupby(col_ps_art)["max_num"].sum(min_count=1)
    ps_hosp_cmd = ps_df.groupby(col_ps_art)["cmd_num"].sum(min_count=1)

    ps_map_desc = (
        ps_df.dropna(subset=[col_ps_desc])
        .drop_duplicates(subset=[col_ps_art])
        .set_index(col_ps_art)[col_ps_desc]
        .astype(str)
        .str.strip()
        .to_dict()
    )

    # -------------------------------------------------------------------------
    # 3. Ingest Stock Snapshot 01/06/2026
    # -------------------------------------------------------------------------
    sn_df = read_xml_spreadsheet(snapshot_stock_path, header_row_idx=4)
    col_sn_art = sn_df.columns[1]
    col_sn_desc = sn_df.columns[2]
    col_sn_cant = sn_df.columns[4]
    col_sn_coste = sn_df.columns[8]
    col_sn_total = sn_df.columns[9]

    sn_df[col_sn_art] = sn_df[col_sn_art].dropna().astype(str).str.strip()
    sn_df = sn_df[sn_df[col_sn_art] != ""]
    arts_sn = set(sn_df[col_sn_art])

    sn_df["cant_num"] = pd.to_numeric(
        sn_df[col_sn_cant].astype(str).str.replace(",", "."), errors="coerce"
    ).fillna(0.0)
    sn_df["total_num"] = pd.to_numeric(
        sn_df[col_sn_total].astype(str).str.replace(",", "."), errors="coerce"
    ).fillna(0.0)
    sn_df["coste_num"] = pd.to_numeric(
        sn_df[col_sn_coste].astype(str).str.replace(",", "."), errors="coerce"
    ).fillna(0.0)

    sn_agg = sn_df.groupby(col_sn_art).agg(
        {
            "cant_num": "sum",
            "total_num": "sum",
            "coste_num": "first",
        }
    )

    sn_map_desc = (
        sn_df.dropna(subset=[col_sn_desc])
        .drop_duplicates(subset=[col_sn_art])
        .set_index(col_sn_art)[col_sn_desc]
        .astype(str)
        .str.strip()
        .to_dict()
    )

    # -------------------------------------------------------------------------
    # 4. Ingest Conversion Table & Build Factor Engine
    # -------------------------------------------------------------------------
    raw_caja_map, clean_caja_map, _ = load_conversion_rules(conversion_path)

    # -------------------------------------------------------------------------
    # 5. Full Outer Union Scope Construction
    # -------------------------------------------------------------------------
    active_mover = "012801.CNA"
    master_articles_set = arts_rc | arts_ps | arts_sn | {active_mover}

    master_articles = sorted(list(master_articles_set))
    total_articles = len(master_articles)
    if total_articles != 4115:
        warnings.warn(
            f"Expected exactly 4,115 articles in consolidated catalog, found {total_articles}."
        )

    # -------------------------------------------------------------------------
    # 6. Build Master DataFrame
    # -------------------------------------------------------------------------
    records: list[dict[str, Any]] = []

    for art in master_articles:
        raw, clean, cn6, es_cna = normalize_article_code(art)

        # Descriptions
        if raw in rc_map_desc and rc_map_desc[raw]:
            desc = rc_map_desc[raw]
        elif raw in ps_map_desc and ps_map_desc[raw]:
            desc = ps_map_desc[raw]
        elif raw in sn_map_desc and sn_map_desc[raw]:
            desc = sn_map_desc[raw]
        else:
            desc = raw

        if raw in rc_map_desc_larga and rc_map_desc_larga[raw]:
            desc_larga = rc_map_desc_larga[raw]
        else:
            desc_larga = desc

        # Article status
        if raw in rc_map_estado and rc_map_estado[raw]:
            estado = rc_map_estado[raw]
        else:
            estado = "Activo"

        # Conversion factor for Caja
        if raw in raw_caja_map:
            factor_caja = float(raw_caja_map[raw])
        elif clean in clean_caja_map:
            factor_caja = float(clean_caja_map[clean])
        else:
            factor_caja = 1.0

        # ERP Planning Parameters (GENERAL warehouse primary, fallback first row)
        has_gen = raw in ps_gen.index
        has_ps = raw in ps_first.index

        if has_gen:
            row_gen = ps_gen.loc[raw]
            min_gen = float(row_gen["min_num"]) if pd.notna(row_gen["min_num"]) else np.nan
            max_gen = float(row_gen["max_num"]) if pd.notna(row_gen["max_num"]) else np.nan
            dias_seg = (
                float(row_gen["dias_seg_num"]) if pd.notna(row_gen["dias_seg_num"]) else np.nan
            )
            dias_abast = (
                float(row_gen["dias_abast_num"])
                if pd.notna(row_gen["dias_abast_num"])
                else np.nan
            )
            cmd = float(row_gen["cmd_num"]) if pd.notna(row_gen["cmd_num"]) else np.nan
            tipo_planif = str(row_gen[col_ps_tipo]).strip() if pd.notna(row_gen[col_ps_tipo]) else "Sin Registro"
            grp = str(row_gen[col_ps_grp]).strip() if pd.notna(row_gen[col_ps_grp]) else None
            subg = str(row_gen[col_ps_subg]).strip() if pd.notna(row_gen[col_ps_subg]) else None
            fam = str(row_gen[col_ps_fam]).strip() if pd.notna(row_gen[col_ps_fam]) else None
            subf = str(row_gen[col_ps_subf]).strip() if pd.notna(row_gen[col_ps_subf]) else None
            planif = (
                str(row_gen[col_ps_planif]).strip() if pd.notna(row_gen[col_ps_planif]) else None
            )
        elif has_ps:
            row_first = ps_first.loc[raw]
            min_gen = np.nan
            max_gen = np.nan
            dias_seg = (
                float(row_first["dias_seg_num"])
                if pd.notna(row_first["dias_seg_num"])
                else np.nan
            )
            dias_abast = (
                float(row_first["dias_abast_num"])
                if pd.notna(row_first["dias_abast_num"])
                else np.nan
            )
            cmd = float(row_first["cmd_num"]) if pd.notna(row_first["cmd_num"]) else np.nan
            tipo_planif = str(row_first[col_ps_tipo]).strip() if pd.notna(row_first[col_ps_tipo]) else "Sin Registro"
            grp = str(row_first[col_ps_grp]).strip() if pd.notna(row_first[col_ps_grp]) else None
            subg = str(row_first[col_ps_subg]).strip() if pd.notna(row_first[col_ps_subg]) else None
            fam = str(row_first[col_ps_fam]).strip() if pd.notna(row_first[col_ps_fam]) else None
            subf = str(row_first[col_ps_subf]).strip() if pd.notna(row_first[col_ps_subf]) else None
            planif = (
                str(row_first[col_ps_planif]).strip()
                if pd.notna(row_first[col_ps_planif])
                else None
            )
        else:
            min_gen = np.nan
            max_gen = np.nan
            dias_seg = np.nan
            dias_abast = np.nan
            cmd = np.nan
            tipo_planif = "Sin Registro"
            grp = None
            subg = None
            fam = None
            subf = None
            planif = None

        min_hosp = (
            float(ps_hosp_min.loc[raw])
            if (raw in ps_hosp_min.index and pd.notna(ps_hosp_min.loc[raw]))
            else np.nan
        )
        max_hosp = (
            float(ps_hosp_max.loc[raw])
            if (raw in ps_hosp_max.index and pd.notna(ps_hosp_max.loc[raw]))
            else np.nan
        )
        cmd_hosp = (
            float(ps_hosp_cmd.loc[raw])
            if (raw in ps_hosp_cmd.index and pd.notna(ps_hosp_cmd.loc[raw]))
            else np.nan
        )

        # Snapshot metrics at 01/06/2026
        in_snapshot = raw in sn_agg.index
        if in_snapshot:
            stock_sn = float(sn_agg.loc[raw, "cant_num"])
            valor_sn = float(sn_agg.loc[raw, "total_num"])
            coste_sn = float(sn_agg.loc[raw, "coste_num"])
        else:
            stock_sn = 0.0
            valor_sn = 0.0
            coste_sn = 0.0

        records.append(
            {
                "articulo_raw": raw,
                "articulo_clean": clean,
                "codigo_nacional_6": cn6,
                "es_cna": es_cna,
                "descripcion": desc,
                "descripcion_larga": desc_larga,
                "unidad_medida_base": "UN",
                "estado_articulo": estado,
                "factor_conversion_caja": factor_caja,
                "planif_tipo": tipo_planif,
                "stock_minimo_general": min_gen,
                "stock_maximo_general": max_gen,
                "stock_minimo_hospital": min_hosp,
                "stock_maximo_hospital": max_hosp,
                "stock_minimo_erp": min_hosp,
                "stock_maximo_erp": max_hosp,
                "dias_seguridad": dias_seg,
                "dias_abastecimiento": dias_abast,
                "consumo_medio_diario": cmd,
                "consumo_medio_hospital": cmd_hosp,
                "grupo_terapeutico": grp,
                "subgrupo_terapeutico": subg,
                "familia_terapeutica": fam,
                "subfamilia": subf,
                "planificador": planif,
                "tiene_stock_snapshot": in_snapshot,
                "stock_snapshot_010626": stock_sn,
                "valor_snapshot_010626": valor_sn,
                "coste_medio_unitario": coste_sn,
            }
        )

    df_catalog = pd.DataFrame(records)

    # Strict string type preservation for article codes
    df_catalog["articulo_raw"] = df_catalog["articulo_raw"].astype(str)
    df_catalog["articulo_clean"] = df_catalog["articulo_clean"].astype(str)
    df_catalog["codigo_nacional_6"] = df_catalog["codigo_nacional_6"].astype("string")

    # Save to Parquet if requested
    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        df_catalog.to_parquet(out_p, index=False, engine="pyarrow")

    return df_catalog


def load_master_catalog(
    filepath: str | Path = DEFAULT_OUTPUT_PARQUET_PATH,
) -> pd.DataFrame:
    """Load the consolidated master catalog Parquet table.

    Parameters
    ----------
    filepath : str | Path
        Path to the catalogo_maestro.parquet file.

    Returns
    -------
    pd.DataFrame
        Master catalog pandas DataFrame with string types strictly enforced.
    """
    path = Path(filepath)
    if not path.is_file():
        # If processed catalog doesn't exist yet, build it automatically
        return build_master_catalog(output_path=path)

    df = pd.read_parquet(path)
    df["articulo_raw"] = df["articulo_raw"].astype(str)
    df["articulo_clean"] = df["articulo_clean"].astype(str)
    df["codigo_nacional_6"] = df["codigo_nacional_6"].astype("string")
    return df


def load_master_catalog_polars(
    filepath: str | Path = DEFAULT_OUTPUT_PARQUET_PATH,
) -> pl.DataFrame:
    """Load the consolidated master catalog into a Polars DataFrame.

    Parameters
    ----------
    filepath : str | Path
        Path to the catalogo_maestro.parquet file.

    Returns
    -------
    pl.DataFrame
        Master catalog Polars DataFrame.
    """
    path = Path(filepath)
    if not path.is_file():
        build_master_catalog(output_path=path)

    return pl.read_parquet(str(path))
