"""
Min-max normalization of risk indicators to [0, 1].

Uses indicators.MODEL_INDICATOR_COLUMNS by default (the five-indicator risk model:
late_payment_ratio, revenue_volatility, client_concentration, payment_growth, unpaid_ratio).
"""

import pandas as pd
import numpy as np
from typing import List, Optional

from .indicators import MODEL_INDICATOR_COLUMNS


def normalize_indicators(
    df: pd.DataFrame,
    indicator_columns: Optional[List[str]] = None,
    feature_range: tuple = (0, 1),
) -> pd.DataFrame:
    """
    Apply min-max normalization to indicator columns. Output in [0, 1] by default.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain indicator columns (e.g. from compute_indicators).
    indicator_columns : list, optional
        Columns to normalize. Default: MODEL_INDICATOR_COLUMNS (only those present).
    feature_range : tuple
        (min, max) for scaled values. Default (0, 1).

    Returns
    -------
    pd.DataFrame
        Copy of df with normalized columns (suffix _normalized or in-place overwrite).
        We overwrite the indicator columns with normalized values to keep column set stable.
    """
    cols = indicator_columns if indicator_columns is not None else MODEL_INDICATOR_COLUMNS
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df.copy()

    df = df.copy()
    lo, hi = feature_range
    for c in cols:
        s = df[c].astype(float)
        min_val, max_val = s.min(), s.max()
        if max_val == min_val:
            df[c + "_normalized"] = float(lo)
        else:
            scaled = (s - min_val) / (max_val - min_val)
            df[c + "_normalized"] = scaled * (hi - lo) + lo
    # Also set a single set of "normalized" columns for downstream (risk score uses these)
    norm_cols = [c + "_normalized" for c in cols]
    return df


def get_normalized_indicator_columns(indicator_columns: Optional[List[str]] = None) -> List[str]:
    """Return list of normalized column names for risk scoring, anomaly detection, and SHAP."""
    cols = indicator_columns if indicator_columns is not None else MODEL_INDICATOR_COLUMNS
    return [c + "_normalized" for c in cols]
