"""
Rule-based baseline risk flags on normalized indicators (for comparison with risk_level).

Does not replace the composite score or Isolation Forest; used only for evaluation
and dashboard comparison.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from .risk_scoring import RISK_LEVEL_HIGH

# Thresholds on min–max normalized features [0, 1]
THRESH_LATE_PAYMENT = 0.7
THRESH_UNPAID = 0.5
THRESH_REVENUE_VOLATILITY = 0.7
THRESH_CLIENT_CONCENTRATION = 0.8

COL_LATE = "late_payment_ratio_normalized"
COL_UNPAID = "unpaid_ratio_normalized"
COL_VOL = "revenue_volatility_normalized"
COL_CONC = "client_concentration_normalized"


def compute_baseline_risk_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ``baseline_risk_flag`` (0/1): 1 if any rule fires on normalized indicators.

    Rules (OR):
    - late_payment_ratio_normalized > 0.7
    - unpaid_ratio_normalized > 0.5
    - revenue_volatility_normalized > 0.7
    - client_concentration_normalized > 0.8

    Missing columns are treated as not triggering that rule.
    """
    out = df.copy()
    n = len(out)
    idx = out.index

    def _series(col: str) -> pd.Series:
        if col not in out.columns:
            return pd.Series(False, index=idx)
        return pd.to_numeric(out[col], errors="coerce").fillna(0.0)

    high_late = _series(COL_LATE) > THRESH_LATE_PAYMENT
    high_unpaid = _series(COL_UNPAID) > THRESH_UNPAID
    high_vol = _series(COL_VOL) > THRESH_REVENUE_VOLATILITY
    high_conc = _series(COL_CONC) > THRESH_CLIENT_CONCENTRATION

    flag = (high_late | high_unpaid | high_vol | high_conc).astype(np.int8)
    out["baseline_risk_flag"] = flag
    return out


def summarize_baseline_vs_risk_level(df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """
    Compare baseline_risk_flag (1 = rule-based high) to risk_level == High Risk.

    Returns None if required columns are missing.
    """
    if "baseline_risk_flag" not in df.columns or "risk_level" not in df.columns:
        return None

    b = df["baseline_risk_flag"].fillna(0).astype(int).eq(1)
    m = df["risk_level"].astype(str).eq(RISK_LEVEL_HIGH)

    n_rows = int(len(df))
    baseline_high = int(b.sum())
    model_high = int(m.sum())
    overlap = int((b & m).sum())
    baseline_only = int((b & ~m).sum())
    model_only = int((~b & m).sum())
    neither = int((~b & ~m).sum())

    union = int((b | m).sum())
    jaccard = float(overlap / union) if union > 0 else 0.0

    return {
        "n_rows": n_rows,
        "baseline_high": baseline_high,
        "model_high": model_high,
        "overlap": overlap,
        "baseline_only": baseline_only,
        "model_only": model_only,
        "neither": neither,
        "union_high": union,
        "jaccard": jaccard,
    }
