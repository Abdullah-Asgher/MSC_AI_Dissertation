"""
SHAP-based explainability for Isolation Forest anomaly detection.

Computes per-record SHAP values on the same normalized features as the IF model
(five indicators; dispute_ratio excluded), ranks top drivers with tie-breaking,
and adds short human-readable explanation strings.

Recomputed whenever the pipeline runs (after indicators / model fit).
"""

import pandas as pd
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from .normalization import get_normalized_indicator_columns

# Human-readable labels for normalized indicator columns (suffix _normalized stripped)
FEATURE_LABELS: Dict[str, str] = {
    "late_payment_ratio": "Late payment exposure",
    "revenue_volatility": "Revenue / spend volatility",
    "client_concentration": "Invoice concentration (within supplier)",
    "payment_growth": "Payment volume growth (MoM)",
    "unpaid_ratio": "Unpaid invoice rate",
}


def _label_for_feature(base_name: str) -> str:
    return FEATURE_LABELS.get(base_name, base_name.replace("_", " ").title())


def _build_background_matrix(
    X: np.ndarray,
    anomaly_flags: Optional[np.ndarray],
    background_size: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    Use inlier records (anomaly_flag == 1) as SHAP background when possible;
    otherwise a random subset of all rows (SHAP sample).
    """
    rng = np.random.RandomState(random_state)
    n = len(X)
    if n == 0:
        return X
    bg_n = min(max(1, background_size), n)

    if anomaly_flags is not None and len(anomaly_flags) == n:
        inlier_idx = np.where(anomaly_flags == 1)[0]
        if len(inlier_idx) >= max(10, bg_n // 2):
            pick = min(bg_n, len(inlier_idx))
            chosen = rng.choice(inlier_idx, size=pick, replace=False)
            return X[chosen]

    if n <= bg_n:
        return X.copy()
    idx = rng.choice(n, size=bg_n, replace=False)
    return X[idx]


def _rank_top_features_row(
    shap_row: np.ndarray,
    x_row: np.ndarray,
    feature_medians: np.ndarray,
    top_n: int,
) -> np.ndarray:
    """
    Feature indices for this row: primary sort by |SHAP|, secondary by distance of
    feature value from cohort median (breaks ties so rows differ meaningfully).
    """
    primary = -np.abs(shap_row)
    secondary = -np.abs(x_row - feature_medians)
    order = np.lexsort((secondary, primary))
    return order[:top_n]


def _detail_line(
    base_name: str,
    shap_val: float,
    x_val: float,
    median_val: float,
) -> str:
    label = _label_for_feature(base_name)
    mag = abs(float(shap_val))
    if x_val > median_val + 1e-12:
        vs = "above cohort median"
    elif x_val < median_val - 1e-12:
        vs = "below cohort median"
    else:
        vs = "near cohort median"
    # For sklearn IF + TreeExplainer, sign of SHAP aligns with marginal effect on
    # tree ensemble output (decision_function); users care about magnitude + context.
    direction = "positive" if shap_val >= 0 else "negative"
    return f"{label}: |SHAP|={mag:.3f} ({direction} contribution), value {vs}"


def compute_shap_values(
    df: pd.DataFrame,
    model: Any,
    normalized_columns: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    background_size: int = 128,
    top_n: int = 3,
    batch_size: int = 512,
) -> pd.DataFrame:
    """
    Compute SHAP values for Isolation Forest and attach per-row explanations.

    Parameters
    ----------
    df : pd.DataFrame
        Rows with normalized indicator columns; should include ``anomaly_flag`` if
        available (improves background sampling for inliers).
    model : IsolationForest
        Fitted model (same features as ``available`` columns).
    normalized_columns : list, optional
        Feature columns; default from ``get_normalized_indicator_columns()``.
    max_samples : int, optional
        If set, only compute SHAP for the first ``max_samples`` rows (ordered).
        If None, compute for **all** rows (batched internally for memory).
    background_size : int
        Max background rows for TreeExplainer (inliers preferred).
    top_n : int
        Number of top features listed per row.
    batch_size : int
        Rows per SHAP batch when explaining the full matrix (large datasets).

    Adds columns
    ------------
    shap_<indicator> : SHAP value (marginal contribution to model output)
    top_risk_factors : comma-separated base feature names (ranked)
    top_risk_factors_detail : short human-readable lines for top drivers
    shap_method : ``tree`` or ``local_deviation`` if TreeExplainer fails
    """
    try:
        import shap
    except ImportError:
        df = df.copy()
        df["top_risk_factors"] = ""
        df["top_risk_factors_detail"] = ""
        df["shap_method"] = "unavailable"
        return df

    norm_cols = normalized_columns if normalized_columns is not None else get_normalized_indicator_columns()
    available = [c for c in norm_cols if c in df.columns]
    if not available:
        df = df.copy()
        df["top_risk_factors"] = ""
        df["top_risk_factors_detail"] = ""
        df["shap_method"] = "no_features"
        return df

    df = df.copy()
    X_full = df[available].fillna(0).to_numpy(dtype=np.float64, copy=True)
    n_total = len(X_full)
    if n_total == 0:
        df["top_risk_factors"] = ""
        df["top_risk_factors_detail"] = ""
        df["shap_method"] = "empty"
        return df

    flags = df["anomaly_flag"].to_numpy() if "anomaly_flag" in df.columns else None
    background = _build_background_matrix(X_full, flags, background_size=background_size)

    n_explain = n_total if max_samples is None else min(max_samples, n_total)
    X_explain = X_full[:n_explain]

    feature_medians = np.median(X_full, axis=0)
    feature_names = [c.replace("_normalized", "") for c in available]
    top_n = min(top_n, len(available))

    phi = np.zeros((n_explain, len(available)), dtype=np.float64)
    method = "tree"

    try:
        explainer = shap.TreeExplainer(model, background)
        if n_explain <= batch_size:
            out = explainer.shap_values(X_explain)
            if isinstance(out, list):
                out = out[0] if len(out) > 0 else np.zeros_like(phi)
            if isinstance(out, np.ndarray) and out.ndim == 3:
                out = out[0]
            phi = np.asarray(out, dtype=np.float64)
            if phi.ndim == 1:
                phi = phi.reshape(1, -1)
            if phi.shape != (n_explain, len(available)):
                phi = phi.reshape(n_explain, -1)[:, : len(available)]
        else:
            for start in range(0, n_explain, batch_size):
                end = min(start + batch_size, n_explain)
                chunk = explainer.shap_values(X_explain[start:end])
                if isinstance(chunk, list):
                    chunk = chunk[0] if len(chunk) > 0 else np.zeros((end - start, len(available)))
                if isinstance(chunk, np.ndarray) and chunk.ndim == 3:
                    chunk = chunk[0]
                ch = np.asarray(chunk, dtype=np.float64)
                if ch.ndim == 1:
                    ch = ch.reshape(1, -1)
                phi[start:end] = ch.reshape(end - start, -1)[:, : len(available)]
    except Exception:
        method = "local_deviation"
        mad = np.median(np.abs(X_full - np.median(X_full, axis=0)), axis=0) + 1e-9
        phi = (X_explain - np.median(X_full, axis=0)) / mad

    if np.allclose(phi, 0):
        method = "local_deviation"
        mad = np.median(np.abs(X_full - np.median(X_full, axis=0)), axis=0) + 1e-9
        phi = (X_explain - np.median(X_full, axis=0)) / mad

    # Write SHAP columns for explained rows; NaN for truncated tail if max_samples set
    for j, col in enumerate(available):
        name = "shap_" + col.replace("_normalized", "")
        arr = np.full(n_total, np.nan, dtype=float)
        arr[:n_explain] = phi[:, j]
        df[name] = arr

    factors: List[str] = []
    details: List[str] = []

    for r in range(n_explain):
        order = _rank_top_features_row(phi[r], X_explain[r], feature_medians, top_n)
        names_r = [feature_names[j] for j in order]
        factors.append(", ".join(names_r))
        lines = [
            _detail_line(feature_names[j], float(phi[r, j]), float(X_explain[r, j]), float(feature_medians[j]))
            for j in order
        ]
        details.append(" | ".join(lines))

    df["top_risk_factors"] = ""
    df["top_risk_factors_detail"] = ""
    # Positional assign so it is correct even with non-RangeIndex
    tcol = df.columns.get_loc("top_risk_factors")
    dcol = df.columns.get_loc("top_risk_factors_detail")
    for i in range(n_explain):
        df.iat[i, tcol] = factors[i]
        df.iat[i, dcol] = details[i]
    df["shap_method"] = method

    return df


def summarize_top_factor_diversity(df: pd.DataFrame, top_col: str = "top_risk_factors") -> Dict[str, Any]:
    """
    Quick QA: how many distinct top-factor strings vs rows (should be high if rows differ).
    """
    if top_col not in df.columns or df.empty:
        return {"n_rows": 0, "n_unique_tops": 0, "diversity_ratio": 0.0}
    s = df[top_col].astype(str)
    valid = s[s.str.len() > 0]
    n = len(valid)
    if n == 0:
        return {"n_rows": 0, "n_unique_tops": 0, "diversity_ratio": 0.0}
    nu = valid.nunique()
    return {
        "n_rows": int(n),
        "n_unique_tops": int(nu),
        "diversity_ratio": float(nu / n),
    }


def get_shap_columns(df: pd.DataFrame) -> List[str]:
    """Return list of shap_* columns present in df."""
    return [c for c in df.columns if c.startswith("shap_")]
