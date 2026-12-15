"""Robust TSV file loader for hospital ERP exports.

Handles character encodings (latin-1 / cp1252), strict data typing to preserve
leading zeros on article codes, and provides both pandas and polars interfaces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pandas as pd
import polars as pl


def load_tsv(
    filepath: str | Path,
    encoding: str = "latin-1",
    sep: str = "\t",
    dtype: Any = str,
    strip_column_names: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Load a TSV file into a pandas DataFrame with latin-1/cp1252 encoding.

    Parameters
    ----------
    filepath : str | Path
        Path to the TSV file.
    encoding : str, default 'latin-1'
        Character encoding (default latin-1 safely reads Oracle ERP exports).
    sep : str, default '\\t'
        Field delimiter.
    dtype : Any, default str
        Data type specification (default str preserves leading zeros in codes).
    strip_column_names : bool, default True
        Whether to strip leading/trailing whitespace from column names.
    **kwargs : Any
        Additional keyword arguments forwarded to pandas.read_csv.

    Returns
    -------
    pd.DataFrame
        Loaded pandas DataFrame.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"TSV file not found: {path}")

    try:
        df = pd.read_csv(
            path,
            sep=sep,
            encoding=encoding,
            dtype=dtype,
            engine="c",
            **kwargs,
        )
    except UnicodeDecodeError:
        # Fallback to cp1252 if latin-1 variant is requested or vice versa
        fallback_enc = "cp1252" if encoding.lower() != "cp1252" else "latin-1"
        df = pd.read_csv(
            path,
            sep=sep,
            encoding=fallback_enc,
            dtype=dtype,
            engine="c",
            **kwargs,
        )

    if strip_column_names:
        df.columns = [
            str(c).strip() if str(c).strip() else f"col_{i}"
            for i, c in enumerate(df.columns)
        ]

    return df


def load_tsv_polars(
    filepath: str | Path,
    encoding: str = "latin1",
    separator: str = "\t",
    infer_schema_length: int = 0,
    **kwargs: Any,
) -> pl.DataFrame:
    """Load a TSV file into a polars DataFrame with latin1 encoding.

    Parameters
    ----------
    filepath : str | Path
        Path to the TSV file.
    encoding : str, default 'latin1'
        Character encoding ('latin1' or 'utf8').
    separator : str, default '\\t'
        Field separator.
    infer_schema_length : int, default 0
        Schema inference length. 0 reads all columns as Utf8/String to prevent
        data corruption of leading zeros.
    **kwargs : Any
        Additional keyword arguments forwarded to polars.read_csv.

    Returns
    -------
    pl.DataFrame
        Loaded Polars DataFrame.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"TSV file not found: {path}")

    return pl.read_csv(
        str(path),
        separator=separator,
        encoding=encoding,
        infer_schema_length=infer_schema_length,
        **kwargs,
    )
