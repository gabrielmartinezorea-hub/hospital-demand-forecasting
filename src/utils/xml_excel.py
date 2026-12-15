"""XML Spreadsheet 2003 (SpreadsheetML) Parser.

Parses Microsoft Excel 2003 XML files (.xls) into pandas or polars DataFrames,
correctly handling ss:Index cell column skips, ss:MergeAcross, missing Data tags,
empty cells, and variable row lengths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import pandas as pd

SPREADSHEET_NAMESPACE = "urn:schemas-microsoft-com:office:spreadsheet"
NS = {"ss": SPREADSHEET_NAMESPACE}
INDEX_ATTR = f"{{{SPREADSHEET_NAMESPACE}}}Index"
MERGE_ACROSS_ATTR = f"{{{SPREADSHEET_NAMESPACE}}}MergeAcross"


def read_xml_spreadsheet(
    filepath: str | Path,
    header_row_idx: int = 0,
    sheet_name: str | None = None,
    sheet_idx: int = 0,
    dtype: Any = str,
) -> pd.DataFrame:
    """Parse a Microsoft Excel 2003 XML (SpreadsheetML) spreadsheet into a pandas DataFrame.

    Parameters
    ----------
    filepath : str | Path
        Path to the XML Spreadsheet 2003 (.xls) file.
    header_row_idx : int, default 0
        0-based index of the <Row> tag within the worksheet <Table> to treat as
        the header row.
    sheet_name : str | None, default None
        Specific worksheet name to parse. If None, uses sheet at `sheet_idx`.
    sheet_idx : int, default 0
        0-based index of the worksheet if `sheet_name` is not specified.
    dtype : Any, default str
        Data type specification for pandas DataFrame (defaults to str to preserve
        verbatim article codes and prevent stripping of leading zeros).

    Returns
    -------
    pd.DataFrame
        Parsed data with columns from the header row.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    tree = ET.parse(str(path))
    root = tree.getroot()

    # Locate worksheets
    worksheets = root.findall("ss:Worksheet", NS)
    if not worksheets:
        worksheets = root.findall(f"{{{SPREADSHEET_NAMESPACE}}}Worksheet")
    if not worksheets:
        raise ValueError(f"No <Worksheet> elements found in {path}")

    ws = None
    if sheet_name is not None:
        name_attr = f"{{{SPREADSHEET_NAMESPACE}}}Name"
        for candidate in worksheets:
            if candidate.attrib.get(name_attr) == sheet_name:
                ws = candidate
                break
        if ws is None:
            raise ValueError(f"Worksheet named '{sheet_name}' not found in {path}")
    else:
        if sheet_idx >= len(worksheets):
            raise IndexError(
                f"Worksheet index {sheet_idx} out of range (found {len(worksheets)} worksheets)"
            )
        ws = worksheets[sheet_idx]

    # Locate table
    table = ws.find("ss:Table", NS)
    if table is None:
        table = ws.find(f"{{{SPREADSHEET_NAMESPACE}}}Table")
    if table is None:
        raise ValueError(f"No <Table> element found in worksheet of {path}")

    rows = table.findall("ss:Row", NS)
    if not rows:
        rows = table.findall(f"{{{SPREADSHEET_NAMESPACE}}}Row")

    if not rows:
        return pd.DataFrame()

    if header_row_idx >= len(rows):
        raise ValueError(
            f"header_row_idx ({header_row_idx}) exceeds total rows in table ({len(rows)})"
        )

    parsed_rows: list[list[str | None]] = []

    for r in rows[header_row_idx:]:
        cells: list[str | None] = []
        cell_elements = r.findall("ss:Cell", NS) or r.findall(f"{{{SPREADSHEET_NAMESPACE}}}Cell")
        for cell in cell_elements:
            # Check for ss:Index attribute (1-based index in SpreadsheetML)
            idx_val = cell.attrib.get(INDEX_ATTR)
            if idx_val is not None:
                target_col = int(idx_val) - 1
                while len(cells) < target_col:
                    cells.append(None)

            data_elem = cell.find("ss:Data", NS)
            if data_elem is None:
                data_elem = cell.find(f"{{{SPREADSHEET_NAMESPACE}}}Data")

            val = data_elem.text if data_elem is not None and data_elem.text is not None else None
            cells.append(val)

            # Check for ss:MergeAcross attribute (spans additional columns)
            merge_across = cell.attrib.get(MERGE_ACROSS_ATTR)
            if merge_across is not None:
                try:
                    m = int(merge_across)
                    for _ in range(m):
                        cells.append(None)
                except ValueError:
                    pass

        parsed_rows.append(cells)

    if not parsed_rows:
        return pd.DataFrame()

    raw_header = parsed_rows[0]
    data_rows = parsed_rows[1:]

    # Clean and standardize header column names
    header: list[str] = []
    for i, c in enumerate(raw_header):
        if c is not None and str(c).strip():
            header.append(str(c).strip())
        else:
            header.append(f"col_{i}")

    max_len = len(header)

    # Normalize rows to match header length
    padded_data: list[list[str | None]] = []
    for row in data_rows:
        if len(row) < max_len:
            padded_data.append(row + [None] * (max_len - len(row)))
        else:
            padded_data.append(row[:max_len])

    return pd.DataFrame(padded_data, columns=header, dtype=dtype)


def read_xml_spreadsheet_polars(
    filepath: str | Path,
    header_row_idx: int = 0,
    sheet_name: str | None = None,
    sheet_idx: int = 0,
) -> Any:
    """Parse a Microsoft Excel 2003 XML spreadsheet directly into a polars DataFrame.

    Parameters
    ----------
    filepath : str | Path
        Path to the XML Spreadsheet 2003 (.xls) file.
    header_row_idx : int, default 0
        0-based index of the header row.
    sheet_name : str | None, default None
        Worksheet name.
    sheet_idx : int, default 0
        Worksheet index.

    Returns
    -------
    pl.DataFrame
        Polars DataFrame with parsed rows.
    """
    import polars as pl

    df_pd = read_xml_spreadsheet(
        filepath=filepath,
        header_row_idx=header_row_idx,
        sheet_name=sheet_name,
        sheet_idx=sheet_idx,
    )
    return pl.from_pandas(df_pd)
