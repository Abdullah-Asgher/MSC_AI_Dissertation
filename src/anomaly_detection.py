"""
Anomaly detection using Isolation Forest on normalized risk indicators.

Features: late_payment_ratio_normalized, revenue_volatility_normalized,
client_concentration_normalized, payment_growth_normalized, unpaid_ratio_normalized
(via get_normalized_indicator_columns(); dispute_ratio is not used).

Outputs anomaly_score and anomaly_flag (-1 = anomaly, 1 = normal).
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional, List

from sklearn.ensemble import IsolationForest

from .indicators import MODEL_INDICATOR_COLUMNS
from .normalization import get_normalized_indicator_columns


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.1,
    normalized_columns: Optional[List[str]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, IsolationForest]:
    """
    Fit Isolation Forest on normalized indicators and add anomaly_score and anomaly_flag.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain normalized indicator columns.
    contamination : float
        Expected proportion of anomalies. Default 0.1.
    normalized_columns : list, optional
        Feature columns. Default from get_normalized_indicator_columns().
    random_state : int
        For reproducibility.

    Returns
    -------
    df_out : pd.DataFrame
        Copy of df with columns anomaly_score (decision function, neg = more anomalous)
        and anomaly_flag (-1 anomaly, 1 normal).
    model : IsolationForest
        Fitted model.
    """
    norm_cols = normalized_columns if normalized_columns is not None else get_normalized_indicator_columns()
    available = [c for c in norm_cols if c in df.columns]
    if not available:
        df = df.copy()
        df["anomaly_score"] = 0.0
        df["anomaly_flag"] = 1
        n_feat = len(MODEL_INDICATOR_COLUMNS)
        return df, IsolationForest(contamination=contamination, random_state=random_state).fit(
            [[0.0] * n_feat]
        )

    X = df[available].fillna(0).values
    model = IsolationForest(contamination=contamination, random_state=random_state)
    model.fit(X)
    pred = model.predict(X)  # -1 or 1
    score = model.decision_function(X)  # negative = more anomalous
    df = df.copy()
    df["anomaly_flag"] = pred
    df["anomaly_score"] = score
    return df, model
