"""Pareto ABC Economic Stratification and Hierarchical Clinical Categorization module.

Implements:
1. Cumulative 2022-2024 train expenditure calculation and deterministic Pareto ABC
   stratification (80/15/5 cutoffs) with strict temporal isolation (Train: 2022-2024).
2. CIMA / AEMPS REST API client for Level 5 ATC codes with local persistent caching
   in data/processed/cima_atc_cache.parquet and pharmacopoeial regex fallback.
3. Hierarchical 3-level MECE clinical categorization:
   - Priority 1: Onco-hematología (ATC Group L: antineoplastic and immunomodulating agents).
   - Priority 2: Medicación de Alto Impacto / UFPE (structural outpatient pharmacy set).
   - Priority 3: Almacén General (inpatient, surgical, emergency, and general inventory).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Optional, Set

# Ensure project root is on sys.path for standalone script execution
_project_root = Path(__file__).resolve().parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

import polars as pl

from src.utils.xml_excel import read_xml_spreadsheet


# Temporal boundary constants (strict anti-leakage partition)
MAX_TRAIN_CUTOFF: date = date(2024, 12, 31)
CANONICAL_START_DATE: date = date(2022, 1, 1)

# Pareto ABC standard cutoffs
DEFAULT_A_THRESHOLD: float = 80.0
DEFAULT_B_THRESHOLD: float = 95.0

# CIMA API configuration
CIMA_REST_URL: str = "https://cima.aemps.es/cima/rest/medicamento?cn={cn6}"

# Exhaustive pharmacopoeial regex patterns for Oncology / Group L detection
# Matches antineoplastic and immunomodulating active ingredients and commercial brands
# for foreign medicines (01XXXX.CNA) and non-CIMA references.
ONCO_PATTERNS = [
    # Classic chemotherapy agents
    r"\b(carmustina|carmubris|lomustina|ceenu|cecenu|melfalan|alkeran|busulfan|myleran)\b",
    r"\b(ciclofosfamida|ifosfamida|dacarbazina|temozolomida|temodal|tiotepa|fotemustina)\b",
    r"\b(metotrexato|methotrexate|pemetrexed|alimta|raltitrexed|cladribina|fludarabina)\b",
    r"\b(citarabina|fluorouracilo|5-fu|capecitabina|xeloda|gemcitabina|gemzar|azacitidina)\b",
    r"\b(vinblastina|vincristina|vinorelbina|vinflunina|etoposido|paclitaxel|docetaxel|cabazitaxel)\b",
    r"\b(doxorubicina|daunorubicina|epirubicina|idarubicina|mitoxantrona|bleomicina|mitomicina)\b",
    r"\b(cisplatino|carboplatino|oxaliplatino|eloxatin|trabectedina|yondelis|irinotecan)\b",
    # Monoclonal antibodies and antitumor immunotherapies
    r"\b(trastuzumab|herceptin|kadcyla|enhertu|rituximab|mabthera|bevacizumab|avastin)\b",
    r"\b(cetuximab|panitumumab|pembrolizumab|keytruda|nivolumab|opdivo|atezolizumab)\b",
    r"\b(durvalumab|avelumab|ipilimumab|pertuzumab|perjeta|daratumumab|darzalex)\b",
    r"\b(brentuximab|blinatumomab|polatuzumab|sacituzumab|amivantamab|cemiplimab)\b",
    # Targeted therapies / kinase inhibitors (-tinib, -ciclib, -lisib, -rafenib)
    r"\b(imatinib|glivec|dasatinib|nilotinib|bosutinib|ponatinib|erlotinib|gefitinib)\b",
    r"\b(afatinib|osimertinib|tagrisso|crizotinib|ceritinib|alectinib|brigatinib|lorlatinib)\b",
    r"\b(ruxolitinib|jakavi|sorafenib|sunitinib|pazopanib|regorafenib|lenvatinib|cabozantinib)\b",
    r"\b(axitinib|ibrutinib|imbruvica|acalabrutinib|zanubrutinib|palbociclib|ribociclib)\b",
    r"\b(abemaciclib|olaparib|lynparza|niraparib|zejula|rucaparib|venetoclax|venclyxto)\b",
    # Immunomodulators and other antineoplastics
    r"\b(talidomida|lenalidomida|revlimid|pomalidomida|bortezomib|velcade|carfilzomib)\b",
    r"\b(oncotice|onco-bcg|bcg.*desecado|mitotano|lysodren|procarbazina|hidroxicarbamida|hydrea)\b",
    r"\b(tamoxifeno|fulvestrant|anastrozol|letrozol|exemestano|bicalutamida|enzalutamida|abiraterona)\b",
    r"\b(antineoplasico|inmunomodulador|quimioterap|citostatico)\b",
]
ONCO_RE: re.Pattern = re.compile("|".join(ONCO_PATTERNS), re.IGNORECASE)


def compute_pareto_abc(
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    demand_metrics: Optional[pl.DataFrame] = None,
    a_threshold: float = DEFAULT_A_THRESHOLD,
    b_threshold: float = DEFAULT_B_THRESHOLD,
    transacciones_path: str = "data/processed/transacciones_normalizadas.parquet",
) -> pl.DataFrame:
    """Compute deterministic Pareto ABC economic stratification on the hospital catalog.

    Multiplies total training healthcare demand (2022-01-01 to 2024-12-31) by average unit
    cost ('coste_medio_unitario') from catalogo_maestro. Sorts references descending by spend
    and ascending by 'articulo_raw' for deterministic tie-breaking. Calculates cumulative
    expenditure percentage and assigns Pareto zones:
    - Zone A: Cumulative spend up to a_threshold (default: <= 80.0%).
    - Zone B: Cumulative spend between a_threshold and b_threshold (default: > 80.0% and <= 95.0%).
    - Zone C: Cumulative spend beyond b_threshold (> 95.0%) and all references with 0.0 € spend.

    Args:
        catalogo_path: Path to master catalog Parquet file.
        demand_metrics: Optional DataFrame containing precomputed ['articulo_raw', 'demanda_total_train']
            from Milestone 1 (compute_syntetos_boylan_metrics). If None, aggregates demand directly
            from transacciones_normalizadas.parquet.
        a_threshold: Upper cumulative percentage boundary for Zone A (default: 80.0).
        b_threshold: Upper cumulative percentage boundary for Zone B (default: 95.0).
        transacciones_path: Path to normalized transactions Parquet file (used if demand_metrics is None).

    Returns:
        pl.DataFrame with columns:
            ['articulo_raw', 'gasto_train_eur', 'porcentaje_gasto_acumulado', 'pareto_abc']
        preserves exactly all references from catalogo_maestro, with 0 nulls.
    """
    cat_file = Path(catalogo_path)
    if not cat_file.is_file():
        raise FileNotFoundError(f"Master catalog file not found: {cat_file}")

    cat = pl.read_parquet(cat_file)
    for col in ("articulo_raw", "coste_medio_unitario"):
        if col not in cat.columns:
            raise ValueError(f"Master catalog is missing required column: '{col}'")

    cat_sub = cat.select(["articulo_raw", "coste_medio_unitario"]).with_columns(
        pl.col("coste_medio_unitario").fill_null(0.0).cast(pl.Float64)
    )

    # 1. Obtain total training demand per reference
    if demand_metrics is not None:
        if isinstance(demand_metrics, pl.LazyFrame):
            demand_metrics = demand_metrics.collect()

        if "demanda_total_train" in demand_metrics.columns and "articulo_raw" in demand_metrics.columns:
            train_demand = demand_metrics.select(["articulo_raw", "demanda_total_train"])
        elif "demanda_semanal" in demand_metrics.columns and "articulo_raw" in demand_metrics.columns:
            train_demand = demand_metrics.group_by("articulo_raw").agg(
                pl.col("demanda_semanal").sum().cast(pl.Float64).alias("demanda_total_train")
            )
        else:
            raise ValueError(
                "demand_metrics must contain ['articulo_raw', 'demanda_total_train'] "
                "or ['articulo_raw', 'demanda_semanal']"
            )
    else:
        tx_file = Path(transacciones_path)
        if not tx_file.is_file():
            raise FileNotFoundError(f"Transactions file not found: {tx_file}")

        tx = pl.read_parquet(tx_file)
        for col in ("articulo_raw", "categoria_canonica", "fecha", "cantidad_principal"):
            if col not in tx.columns:
                raise ValueError(f"Transactions dataset is missing required column: '{col}'")

        filtered_tx = tx.filter(
            (pl.col("categoria_canonica") == "SALIDA_ASISTENCIAL")
            & (pl.col("fecha") >= CANONICAL_START_DATE)
            & (pl.col("fecha") <= MAX_TRAIN_CUTOFF)
        )

        # Anti-leakage verification: assert zero records post-2024-12-31
        if filtered_tx.height > 0:
            max_date = filtered_tx["fecha"].max()
            assert max_date <= MAX_TRAIN_CUTOFF, (
                f"Anti-leakage violation: transaction date ({max_date}) exceeds cutoff ({MAX_TRAIN_CUTOFF})"
            )

        train_demand = (
            filtered_tx.group_by("articulo_raw")
            .agg(pl.col("cantidad_principal").abs().cast(pl.Float64).sum().alias("demanda_total_train"))
        )

    # 2. Join demand with catalog unit cost and calculate total expenditure
    joined = (
        cat_sub.join(train_demand, on="articulo_raw", how="left")
        .with_columns(pl.col("demanda_total_train").fill_null(0.0).cast(pl.Float64))
        .with_columns(
            (pl.col("demanda_total_train") * pl.col("coste_medio_unitario"))
            .cast(pl.Float64)
            .alias("gasto_train_eur")
        )
    )

    # 3. Deterministic sorting: spend descending, article code ascending for tie-breaking
    sorted_df = joined.sort(["gasto_train_eur", "articulo_raw"], descending=[True, False])

    # 4. Cumulative expenditure and cumulative percentage
    total_gasto = sorted_df["gasto_train_eur"].sum()
    if total_gasto > 0:
        sorted_df = sorted_df.with_columns(
            (pl.col("gasto_train_eur").cum_sum() / pl.lit(total_gasto) * 100.0)
            .cast(pl.Float64)
            .alias("porcentaje_gasto_acumulado")
        )
    else:
        sorted_df = sorted_df.with_columns(
            pl.lit(0.0).cast(pl.Float64).alias("porcentaje_gasto_acumulado")
        )

    # 5. Pareto ABC Stratification
    sorted_df = sorted_df.with_columns(
        pl.when((pl.col("gasto_train_eur") > 0) & (pl.col("porcentaje_gasto_acumulado") <= a_threshold))
        .then(pl.lit("A"))
        .when((pl.col("gasto_train_eur") > 0) & (pl.col("porcentaje_gasto_acumulado") <= b_threshold))
        .then(pl.lit("B"))
        .otherwise(pl.lit("C"))
        .cast(pl.String)
        .alias("pareto_abc")
    )

    return sorted_df.select([
        "articulo_raw",
        "gasto_train_eur",
        "porcentaje_gasto_acumulado",
        "pareto_abc",
    ])


def _fetch_single_cima_cn(cn: str, max_retries: int = 2) -> tuple[str, int, Optional[str], Optional[str]]:
    """Query CIMA REST API for a single 6-digit National Code (CN6).

    Returns:
        tuple of (cn, status_code, atc_code, atc_name)
    """
    url = CIMA_REST_URL.format(cn6=cn)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Article1-Pipeline"}
    )
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                if resp.status == 200:
                    body = resp.read()
                    if body:
                        data = json.loads(body.decode("utf-8"))
                        atcs = data.get("atcs", [])
                        if atcs:
                            lvl5 = [a for a in atcs if a.get("nivel") == 5]
                            atc = lvl5[0] if lvl5 else atcs[-1]
                            return cn, 200, atc.get("codigo"), atc.get("nombre")
                return cn, resp.status, None, None
        except urllib.error.HTTPError as e:
            if e.code == 204:
                return cn, 204, None, None
            if attempt < max_retries:
                time.sleep(0.5)
                continue
            return cn, e.code, None, None
        except Exception:
            if attempt < max_retries:
                time.sleep(0.5)
                continue
            return cn, -1, None, None
    return cn, -1, None, None


def fetch_and_cache_cima_atc(
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    cache_path: str = "data/processed/cima_atc_cache.parquet",
    max_workers: int = 30,
) -> pl.DataFrame:
    """Fetch ATC codes from CIMA REST API with local persistent Parquet caching and fallback.

    If cache_path exists on disk, reads and returns it immediately for 100% offline
    reproducibility and sub-second execution. Otherwise, extracts all valid unique
    'codigo_nacional_6' from catalogo_maestro, queries CIMA API concurrently, handles HTTP 204
    (No Content), applies pharmacopoeial regex fallback for foreign medicines and uncataloged
    oncology items, saves the cache to cache_path as Parquet, and returns the DataFrame.

    Args:
        catalogo_path: Path to master catalog Parquet file.
        cache_path: Path to local persistent Parquet cache.
        max_workers: Thread pool concurrency for CIMA queries (default: 30).

    Returns:
        pl.DataFrame with columns:
            ['codigo_nacional_6', 'atc_codigo', 'atc_nombre', 'origen_atc']
    """
    cache_file = Path(cache_path)
    if cache_file.is_file():
        # Offline fast path: load existing cache
        df_cache = pl.read_parquet(cache_file)
        required_cols = {"codigo_nacional_6", "atc_codigo", "atc_nombre", "origen_atc"}
        if required_cols.issubset(set(df_cache.columns)):
            return df_cache.select(["codigo_nacional_6", "atc_codigo", "atc_nombre", "origen_atc"])

    # Online / compilation path
    cat_file = Path(catalogo_path)
    if not cat_file.is_file():
        raise FileNotFoundError(f"Master catalog file not found: {cat_file}")

    cat = pl.read_parquet(cat_file)
    valid_cns_df = (
        cat.filter(pl.col("codigo_nacional_6").is_not_null())
        .select(["codigo_nacional_6", "descripcion", "descripcion_larga"])
        .unique(subset=["codigo_nacional_6"])
    )

    cns = valid_cns_df["codigo_nacional_6"].to_list()

    # Description mapping for fallback on 204 / unmapped CNs
    desc_map = {}
    for r in valid_cns_df.iter_rows(named=True):
        cn = r["codigo_nacional_6"]
        desc = (r.get("descripcion") or "") + " " + (r.get("descripcion_larga") or "")
        desc_map[cn] = desc

    # Concurrent querying of CIMA REST API
    api_results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_cn = {executor.submit(_fetch_single_cima_cn, cn): cn for cn in cns}
        for future in as_completed(future_to_cn):
            cn, status, atc_code, atc_name = future.result()
            api_results[cn] = (status, atc_code, atc_name)

    # Build cache records
    rows = []
    for cn in cns:
        status, atc_code, atc_name = api_results.get(cn, (-1, None, None))
        if atc_code is not None and str(atc_code).strip():
            rows.append({
                "codigo_nacional_6": cn,
                "atc_codigo": str(atc_code).strip(),
                "atc_nombre": str(atc_name).strip() if atc_name else None,
                "origen_atc": "CIMA",
            })
        else:
            desc = desc_map.get(cn, "")
            if ONCO_RE.search(desc):
                rows.append({
                    "codigo_nacional_6": cn,
                    "atc_codigo": "L01_FALLBACK",
                    "atc_nombre": "Agente antineoplásico/inmunomodulador (Regla Heurística Tesis)",
                    "origen_atc": "FALLBACK_KEYWORD",
                })
            else:
                rows.append({
                    "codigo_nacional_6": cn,
                    "atc_codigo": None,
                    "atc_nombre": None,
                    "origen_atc": "NO_CIMA",
                })

    df_cache = pl.DataFrame(
        rows,
        schema={
            "codigo_nacional_6": pl.String,
            "atc_codigo": pl.String,
            "atc_nombre": pl.String,
            "origen_atc": pl.String,
        },
    ).sort("codigo_nacional_6")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    df_cache.write_parquet(cache_file)
    return df_cache


def _get_ufpe_structural_set(
    transacciones_path: str,
    planificacion_path: str,
    snapshot_path: str,
) -> Set[str]:
    """Extract the complete structural UFPE article set across hospital transactions and ERP files.

    Unions:
    1. 'subalmacen == UFPE' in transacciones_normalizadas.parquet
    2. 'Almacén == UFPE' in Planificacion_stock_010626.xls
    3. 'Almacén == UFPE' in XXORL_Exportación_a_Excel_de_e_010626.xls

    Returns:
        Set of article codes (str) belonging to the UFPE structural domain.
    """
    ufpe_set: Set[str] = set()

    # 1. Transactions UFPE
    tx_file = Path(transacciones_path)
    if tx_file.is_file():
        tx = pl.read_parquet(tx_file)
        if "subalmacen" in tx.columns and "articulo_raw" in tx.columns:
            ufpe_tx = tx.filter(pl.col("subalmacen") == "UFPE")["articulo_raw"].unique().to_list()
            ufpe_set.update(ufpe_tx)

    # 2. ERP Planning UFPE (Planificacion_stock_010626.xls)
    plan_file = Path(planificacion_path)
    if plan_file.is_file():
        df_plan = read_xml_spreadsheet(plan_file, header_row_idx=7)
        # Column 10 is Warehouse ('Almacén'), Column 5 is Article ('Artículo')
        col_wh = df_plan.columns[10] if len(df_plan.columns) > 10 else None
        col_art = df_plan.columns[5] if len(df_plan.columns) > 5 else None

        if col_wh is not None and col_art is not None:
            mask = df_plan[col_wh].astype(str).str.strip() == "UFPE"
            articles_plan = (
                df_plan.loc[mask, col_art].dropna().astype(str).str.strip().unique()
            )
            ufpe_set.update(articles_plan)

    # 3. Physical Inventory Snapshot (XXORL_Exportación_a_Excel_de_e_010626.xls)
    snap_file = Path(snapshot_path)
    if snap_file.is_file():
        df_snap = read_xml_spreadsheet(snap_file, header_row_idx=0)
        # Column 0 is Warehouse ('Almacén'), Column 1 is Article Code
        col_wh = df_snap.columns[0] if len(df_snap.columns) > 0 else None
        col_art = df_snap.columns[1] if len(df_snap.columns) > 1 else None

        if col_wh is not None and col_art is not None:
            mask = df_snap[col_wh].astype(str).str.strip() == "UFPE"
            articles_snap = (
                df_snap.loc[mask, col_art].dropna().astype(str).str.strip().unique()
            )
            ufpe_set.update(articles_snap)

    return ufpe_set


def classify_clinical_categories(
    catalogo_path: str = "data/processed/catalogo_maestro.parquet",
    transacciones_path: str = "data/processed/transacciones_normalizadas.parquet",
    cima_cache_path: str = "data/processed/cima_atc_cache.parquet",
    planificacion_path: str = "Programacion/Relacion_codigos/Planificacion_stock_010626.xls",
    snapshot_path: str = "Programacion/Stock 01-06-26/XXORL_Exportación_a_Excel_de_e_010626.xls",
) -> pl.DataFrame:
    """Classify hospital catalog references into 3 MECE clinical categories hierarchically.

    Clinical Hierarchy (3-Level MECE):
    - Priority 1 (Onco-hematología):
      Medicines whose WHO ATC code starts with 'L' (Antineoplastic and immunomodulating agents)
      obtained via CIMA REST API cache or pharmacopoeial regex fallback.
    - Priority 2 (Medicación de Alto Impacto / UFPE):
      Medicines not classified under Priority 1 that belong to the structural outpatient
      pharmacy set (union of transactions, ERP planning, and snapshot inventory).
    - Priority 3 (Almacén General):
      All remaining references in the master catalog.

    Args:
        catalogo_path: Path to master catalog Parquet file.
        transacciones_path: Path to normalized transactions Parquet file.
        cima_cache_path: Path to CIMA ATC cache Parquet file.
        planificacion_path: Path to ERP planning spreadsheet (.xls).
        snapshot_path: Path to physical inventory snapshot spreadsheet (.xls).

    Returns:
        pl.DataFrame with columns:
            ['articulo_raw', 'categoria_clinica', 'atc_codigo', 'atc_nombre']
        preserves exactly all 4,115 references from catalogo_maestro, 0 nulls in categoria_clinica.
    """
    cat_file = Path(catalogo_path)
    if not cat_file.is_file():
        raise FileNotFoundError(f"Master catalog file not found: {cat_file}")

    cat = pl.read_parquet(cat_file)
    for col in ("articulo_raw", "codigo_nacional_6", "descripcion", "descripcion_larga"):
        if col not in cat.columns:
            raise ValueError(f"Master catalog is missing required column: '{col}'")

    # 1. Load CIMA ATC cache (ensuring cache exists)
    cache_file = Path(cima_cache_path)
    if not cache_file.is_file():
        cima_cache = fetch_and_cache_cima_atc(catalogo_path=catalogo_path, cache_path=cima_cache_path)
    else:
        cima_cache = pl.read_parquet(cache_file)

    cima_sub = cima_cache.select(["codigo_nacional_6", "atc_codigo", "atc_nombre"])

    # 2. Join catalog with CIMA cache on codigo_nacional_6
    merged = cat.select([
        "articulo_raw", "codigo_nacional_6", "descripcion", "descripcion_larga"
    ]).join(cima_sub, on="codigo_nacional_6", how="left")

    # 3. Apply pharmacopoeial regex fallback for missing ATC codes (including 55 null CNs)
    desc_series = (
        merged["descripcion"].fill_null("").cast(pl.String)
        + " "
        + merged["descripcion_larga"].fill_null("").cast(pl.String)
    ).to_list()

    fallback_matches = [bool(ONCO_RE.search(d)) for d in desc_series]
    fallback_series = pl.Series("is_fallback_onco", fallback_matches, dtype=pl.Boolean)

    merged = merged.with_columns(fallback_series).with_columns(
        pl.when(pl.col("atc_codigo").is_null() & pl.col("is_fallback_onco"))
        .then(pl.lit("L01_FALLBACK"))
        .otherwise(pl.col("atc_codigo"))
        .alias("atc_codigo"),

        pl.when(pl.col("atc_nombre").is_null() & pl.col("is_fallback_onco"))
        .then(pl.lit("Agente antineoplásico/inmunomodulador (Regla Heurística Tesis)"))
        .otherwise(pl.col("atc_nombre"))
        .alias("atc_nombre"),
    )

    # 4. Extract structural UFPE article set
    ufpe_set = _get_ufpe_structural_set(
        transacciones_path=transacciones_path,
        planificacion_path=planificacion_path,
        snapshot_path=snapshot_path,
    )

    # 5. Hierarchical MECE Classification
    # Priority 1: Onco-hematología (ATC starts with 'L')
    # Priority 2: Medicación de Alto Impacto / UFPE (in ufpe_set)
    # Priority 3: Almacén General (remainder)
    classified = merged.with_columns(
        pl.when(pl.col("atc_codigo").is_not_null() & pl.col("atc_codigo").str.starts_with("L"))
        .then(pl.lit("Onco-hematología"))
        .when(pl.col("articulo_raw").is_in(list(ufpe_set)))
        .then(pl.lit("Medicación de Alto Impacto / UFPE"))
        .otherwise(pl.lit("Almacén General"))
        .cast(pl.String)
        .alias("categoria_clinica")
    )

    return classified.select([
        "articulo_raw",
        "categoria_clinica",
        "atc_codigo",
        "atc_nombre",
    ])


def main() -> None:
    """CLI runner for Pareto ABC and Hierarchical Clinical Categorization."""
    parser = argparse.ArgumentParser(
        description="Pareto ABC Economic Stratification and Hierarchical Clinical Categorization."
    )
    parser.add_argument(
        "--catalogo",
        default="data/processed/catalogo_maestro.parquet",
        help="Path to catalogo_maestro.parquet",
    )
    parser.add_argument(
        "--transacciones",
        default="data/processed/transacciones_normalizadas.parquet",
        help="Path to transacciones_normalizadas.parquet",
    )
    parser.add_argument(
        "--cima-cache",
        default="data/processed/cima_atc_cache.parquet",
        help="Path to cima_atc_cache.parquet",
    )
    parser.add_argument(
        "--planificacion",
        default="Programacion/Relacion_codigos/Planificacion_stock_010626.xls",
        help="Path to Planificacion_stock_010626.xls",
    )
    parser.add_argument(
        "--snapshot",
        default="Programacion/Stock 01-06-26/XXORL_Exportación_a_Excel_de_e_010626.xls",
        help="Path to XXORL_Exportación_a_Excel_de_e_010626.xls",
    )
    parser.add_argument("--a-threshold", type=float, default=80.0, help="Zone A percentage threshold")
    parser.add_argument("--b-threshold", type=float, default=95.0, help="Zone B percentage threshold")

    args = parser.parse_args()

    print("=== 1. Computing Pareto ABC Economic Stratification ===")
    df_pareto = compute_pareto_abc(
        catalogo_path=args.catalogo,
        transacciones_path=args.transacciones,
        a_threshold=args.a_threshold,
        b_threshold=args.b_threshold,
    )
    total_spend = df_pareto["gasto_train_eur"].sum()
    print(f"Total Hospital Clinical Spend: {total_spend:,.2f} EUR")
    for r in df_pareto["pareto_abc"].value_counts().iter_rows(named=True):
        print(f"  Zone {r['pareto_abc']}: {r['count']} references")

    print("\n=== 2. Ensuring CIMA ATC Cache ===")
    df_cache = fetch_and_cache_cima_atc(
        catalogo_path=args.catalogo,
        cache_path=args.cima_cache,
    )
    print(f"CIMA Cache entries: {df_cache.height}")

    print("\n=== 3. Classifying Hierarchical Clinical Categories ===")
    df_clinical = classify_clinical_categories(
        catalogo_path=args.catalogo,
        transacciones_path=args.transacciones,
        cima_cache_path=args.cima_cache,
        planificacion_path=args.planificacion,
        snapshot_path=args.snapshot,
    )
    print(f"Clinical classification references: {df_clinical.height}")
    for r in df_clinical["categoria_clinica"].value_counts().iter_rows(named=True):
        print(f"  {r['categoria_clinica']}: {r['count']} references")


if __name__ == "__main__":
    main()
