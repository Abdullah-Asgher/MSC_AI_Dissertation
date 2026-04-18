"""
Composite risk score as weighted average of normalized indicators.

Uses ``get_normalized_indicator_columns()`` by default — i.e. these five features
(0–1 min-max scaled): late_payment_ratio, revenue_volatility, client_concentration,
payment_growth, unpaid_ratio. ``dispute_ratio`` is not part of the pipeline.

Score in [0, 1]; equal weights by default. Adds categorical ``risk_level``.
"""

import pandas as pd
import numpy as np
from typing import List, Optional

from .normalization import get_normalized_indicator_columns

# risk_level buckets (aligned with product spec)
RISK_SCORE_LOW_MAX = 0.3  # score < 0.3 → Low Risk
RISK_SCORE_MEDIUM_MAX = 0.5  # 0.3 ≤ score ≤ 0.5 → Medium Risk; score > 0.5 → High Risk

RISK_LEVEL_LOW = "Low Risk"
RISK_LEVEL_MEDIUM = "Medium Risk"
RISK_LEVEL_HIGH = "High Risk"


def categorize_risk_level(risk_score: pd.Series) -> pd.Series:
    """
    Map numeric risk_score to labels:
    - Low Risk: score < 0.3
    - Medium Risk: 0.3 ≤ score ≤ 0.5
    - High Risk: score > 0.5
    """
    s = pd.to_numeric(risk_score, errors="coerce").fillna(0.0).clip(0.0, 1.0)
    # Default Medium for [0.3, 0.5]; overwrite Low / High tails
    out = np.full(len(s), RISK_LEVEL_MEDIUM, dtype=object)
    out[s < RISK_SCORE_LOW_MAX] = RISK_LEVEL_LOW
    out[s > RISK_SCORE_MEDIUM_MAX] = RISK_LEVEL_HIGH
    return pd.Series(out, index=risk_score.index, dtype=object)


def compute_risk_scores(
    df: pd.DataFrame,
    weights: Optional[dict] = None,
    normalized_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Compute composite risk score = weighted average of normalized indicators, clipped to [0, 1].

    Parameters
    ----------
    df : pd.DataFrame
        Must contain *_normalized columns (from normalize_indicators).
    weights : dict, optional
        Per-indicator weights (e.g. {"late_payment_ratio": 0.2, ...}). If None, equal weights.
    normalized_columns : list, optional
        Column names to use. Default: MODEL feature set via get_normalized_indicator_columns().

    Returns
    -------
    pd.DataFrame
        Copy of df with new columns ``risk_score`` and ``risk_level``.
    """
    norm_cols = normalized_columns if normalized_columns is not None else get_normalized_indicator_columns()
    available = [c for c in norm_cols if c in df.columns]
    if not available:
        df = df.copy()
        df["risk_score"] = 0.0
        df["risk_level"] = RISK_LEVEL_LOW
        return df

    n = len(available)
    if weights is None:
        w = {c: 1.0 / n for c in available}
    else:
        # Map indicator name -> weight; use normalized name if key not in weights
        w = {}
        for c in available:
            base = c.replace("_normalized", "")
            w[c] = weights.get(c, weights.get(base, 1.0 / n))
        total = sum(w.values())
        if total > 0:
            w = {k: v / total for k, v in w.items()}

    df = df.copy()
    score = pd.Series(0.0, index=df.index)
    for c in available:
        score = score + w[c] * df[c].fillna(0)
    df["risk_score"] = np.clip(score, 0.0, 1.0)
    df["risk_level"] = categorize_risk_level(df["risk_score"])
    return df
