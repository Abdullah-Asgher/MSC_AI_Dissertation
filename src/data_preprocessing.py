"""
Data Input & Preprocessing for SME Financial Risk Decision-Support System.

Loads Excel invoice/payment data, cleans column names, converts dtypes,
and creates derived features (days_to_pay, late_payment_flag, unpaid_flag, dispute_flag).
"""

import re
import pandas as pd
from pathlib import Path


def _clean_column_name(name: str) -> str:
    """Convert column name to lowercase, replace spaces/special chars with underscores."""
    if not isinstance(name, str):
        name = str(name)
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^\w]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unnamed"


# Expected Excel columns (before cleaning) -> target cleaned names
DATE_COLUMNS = [
    "invoice_date",
    "invoice_received_date",
    "invoice_creation_date",
    "due_date_last",
    "payment_date_last",
]
NUMERIC_COLUMNS = [
    "invoice_amount",
    "total_paid",
    "days_in_dispute",
    "notional_interest_due",
]


def load_excel(file_path) -> pd.DataFrame:
    """Load Excel file into a DataFrame. file_path can be a path (str/Path) or a file-like object (e.g. BytesIO)."""
    if hasattr(file_path, "read"):
        return pd.read_excel(file_path, engine="openpyxl")
    path = Path(file_path)
    if path.suffix.lower() not in (".xlsx", ".xls"):
        raise ValueError("File must be an Excel file (.xlsx or .xls)")
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_excel(path, engine="openpyxl")


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Clean column names: lowercase, spaces and special chars -> underscores."""
    df = df.copy()
    df.columns = [_clean_column_name(c) for c in df.columns]
    return df


def convert_datetime_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert date columns to datetime."""
    df = df.copy()
    for col in DATE_COLUMNS:
        if col not in df.columns:
            continue
        try:
            df[col] = pd.to_datetime(df[col], errors="coerce")
        except Exception:
            pass
    return df


def convert_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric columns; coerce errors to NaN."""
    df = df.copy()
    for col in NUMERIC_COLUMNS:
        if col not in df.columns:
            continue
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            pass
    # Fully paid: treat as boolean if present
    if "fully_paid" in df.columns:
        df["fully_paid"] = df["fully_paid"].map(
            lambda x: x if isinstance(x, bool) else str(x).strip().lower() in ("true", "1", "yes", "y")
        )
    return df


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features:
    - days_to_pay = payment_date_last - due_date_last (in days); NaN if either date missing
    - unpaid_flag = fully_paid == False (missing fully_paid → treat as unpaid for safety)
    - late_payment_eligible = has both due & payment dates AND invoice is paid (not unpaid)
    - late_payment_flag = eligible AND days_to_pay > 0 (paid after due date)
    - dispute_flag = days_in_dispute > 0

    Unpaid invoices and rows without a payment date are excluded from lateness (not counted
    late or on-time); late_payment_ratio per supplier uses only eligible rows as denominator.
    """
    df = df.copy()
    if "due_date_last" in df.columns and "payment_date_last" in df.columns:
        due = pd.to_datetime(df["due_date_last"], errors="coerce")
        pay = pd.to_datetime(df["payment_date_last"], errors="coerce")
        delta = pay - due
        df["days_to_pay"] = delta.dt.days.astype("float")
        has_due = due.notna()
        has_pay = pay.notna()
    else:
        df["days_to_pay"] = float("nan")
        has_due = pd.Series(False, index=df.index)
        has_pay = pd.Series(False, index=df.index)

    if "fully_paid" in df.columns:
        paid = df["fully_paid"].fillna(False)
        df["unpaid_flag"] = (~paid.astype(bool)).astype(bool)
    else:
        df["unpaid_flag"] = False

    # Only paid invoices with both dates can be classified as on-time vs late
    df["late_payment_eligible"] = (has_due & has_pay & ~df["unpaid_flag"]).astype(bool)
    df["late_payment_flag"] = (
        df["late_payment_eligible"] & (df["days_to_pay"] > 0) & df["days_to_pay"].notna()
    ).astype(bool)
    if "days_in_dispute" in df.columns:
        df["dispute_flag"] = (df["days_in_dispute"].fillna(0) > 0).astype(bool)
    else:
        df["dispute_flag"] = False
    return df


def load_and_preprocess(file_path) -> pd.DataFrame:
    """
    Full pipeline: load Excel, clean names, convert dtypes, create derived features.

    Parameters
    ----------
    file_path : str
        Path to .xlsx file.

    Returns
    -------
    pd.DataFrame
        Cleaned and enriched invoice dataset.
    """
    df = load_excel(file_path)
    df = clean_column_names(df)
    df = convert_datetime_columns(df)
    df = convert_numeric_columns(df)
    df = create_derived_features(df)
    return df
