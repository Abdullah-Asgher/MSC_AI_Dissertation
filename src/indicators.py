"""
Financial Indicator Engineering for SME Risk Decision-Support.

Five risk indicators are computed **per supplier** (grouped by supplier_name when present,
else supplier_number), then merged back to each invoice row so different suppliers
have different indicator values.

**Final model features** (min-max normalized → ``*_normalized``; used for risk score,
Isolation Forest, and SHAP — **dispute_ratio is not used anywhere in the model**):

1. ``late_payment_ratio``
2. ``revenue_volatility``
3. ``client_concentration``
4. ``payment_growth``
5. ``unpaid_ratio``

Definitions:

1. Late Payment Ratio – among **paid** invoices with both due and payment dates:
   (# paid after due) / (# such eligible invoices) per supplier (unpaid / missing dates excluded)
2. Revenue Volatility – monthly invoice totals for that supplier → std / mean
3. Client Concentration – within-supplier: largest single invoice / supplier total spend
4. Payment Growth – month-over-month % change in **monthly invoice revenue** per supplier:
   (current_month − previous_month) / max(previous_month, ε), then clip to [-1, 1];
   non-finite values replaced with 0
5. Unpaid Invoice Ratio – % of that supplier’s invoices not fully paid
"""

import pandas as pd
import numpy as np
from typing import Tuple

# Column names used for indicator computation
INVOICE_AMOUNT_COL = "invoice_amount"
DATE_COL = "invoice_date"
LATE_FLAG = "late_payment_flag"
UNPAID_FLAG = "unpaid_flag"

# Payment growth: safe MoM % with explicit epsilon denominator, then clip
_PAYMENT_GROWTH_CLIP_LOW = -1.0
_PAYMENT_GROWTH_CLIP_HIGH = 1.0
# Denominator = max(previous_month_revenue, EPS); avoids div-by-zero / blow-ups from tiny priors
_PAYMENT_GROWTH_EPS = 1.0


def _safe_month_over_month_payment_growth(monthly_totals: pd.Series) -> pd.Series:
    """
    Per supplier, sorted by calendar month:

        g_t = (x_t - x_{t-1}) / max(x_{t-1}, EPS)

    where x are **monthly invoice totals** (revenue). First month with no prior → 0.
    Negative prior totals are treated as 0 for the denominator floor.

    Result is clipped to [-1, 1]; inf/NaN replaced with 0 before clipping.
    """
    s = monthly_totals.astype(float).sort_index()
    if s.empty:
        return s
    prev = s.shift(1)
    curr = s.to_numpy(dtype=float)
    prev_arr = prev.to_numpy(dtype=float)
    prev_arr = np.nan_to_num(prev_arr, nan=0.0, posinf=0.0, neginf=0.0)
    curr = np.nan_to_num(curr, nan=0.0, posinf=0.0, neginf=0.0)
    prev_arr = np.maximum(prev_arr, 0.0)
    denom = np.maximum(prev_arr, float(_PAYMENT_GROWTH_EPS))
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = (curr - prev_arr) / denom
    raw = np.where(np.isfinite(raw), raw, 0.0)
    if len(raw) > 0:
        raw[0] = 0.0
    clipped = np.clip(raw, _PAYMENT_GROWTH_CLIP_LOW, _PAYMENT_GROWTH_CLIP_HIGH)
    out = pd.Series(clipped, index=s.index)
    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def _ensure_supplier_key(df: pd.DataFrame) -> str:
    """
    Prefer supplier_name (per product spec); fall back to supplier_number.
    """
    if "supplier_name" in df.columns and df["supplier_name"].notna().any():
        return "supplier_name"
    if "supplier_number" in df.columns and df["supplier_number"].notna().any():
        return "supplier_number"
    raise ValueError(
        "Need at least one of supplier_name or supplier_number for per-supplier indicators."
    )


def _add_invoice_month(df: pd.DataFrame) -> pd.DataFrame:
    """Add _month period column from invoice_date."""
    out = df.copy()
    if DATE_COL not in out.columns:
        out["_month"] = pd.NaT
        return out
    out["_month"] = pd.to_datetime(out[DATE_COL], errors="coerce").dt.to_period("M")
    return out


def _supplier_monthly_amounts(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """
    Total invoice amount per (supplier, month).

    Returns
    -------
    pd.Series
        MultiIndex (supplier_key, Period[M]) → sum of invoice_amount.
    """
    if (
        supplier_key not in df.columns
        or DATE_COL not in df.columns
        or INVOICE_AMOUNT_COL not in df.columns
    ):
        return pd.Series(dtype=float)
    d = df[[supplier_key, DATE_COL, INVOICE_AMOUNT_COL]].dropna(
        subset=[supplier_key, DATE_COL, INVOICE_AMOUNT_COL]
    )
    if d.empty:
        return pd.Series(dtype=float)
    d = d.copy()
    d["_month"] = pd.to_datetime(d[DATE_COL], errors="coerce").dt.to_period("M")
    d = d.dropna(subset=["_month"])
    return d.groupby([supplier_key, "_month"], observed=True)[INVOICE_AMOUNT_COL].sum()


def late_payment_eligible_and_late_masks(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """
    Eligible row: has due_date_last and payment_date_last, and invoice is paid (not unpaid).

    Late row: eligible and payment strictly after due (days_to_pay > 0).

    Unpaid invoices and rows without both dates are excluded from both masks for the ratio
    (they are not counted as late or as on-time).
    """
    idx = df.index
    if "due_date_last" not in df.columns or "payment_date_last" not in df.columns:
        z = pd.Series(False, index=idx)
        return z, z
    due = pd.to_datetime(df["due_date_last"], errors="coerce")
    pay = pd.to_datetime(df["payment_date_last"], errors="coerce")
    has_both = due.notna() & pay.notna()
    if "unpaid_flag" in df.columns:
        paid = ~df["unpaid_flag"].fillna(False).astype(bool)
    elif "fully_paid" in df.columns:
        paid = df["fully_paid"].fillna(False).astype(bool)
    else:
        paid = pd.Series(True, index=idx)
    eligible = has_both & paid
    days = (pay - due).dt.days
    days_f = pd.to_numeric(days, errors="coerce")
    late = eligible & days_f.notna() & (days_f > 0)
    return eligible.astype(bool), late.astype(bool)


def compute_late_payment_ratio_by_supplier(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """
    Late payment ratio per supplier:

        (# late paid invoices) / (# eligible paid invoices with both dates)

    Eligible excludes unpaid rows and rows missing due or payment date.
    """
    if supplier_key not in df.columns:
        return pd.Series(dtype=float)
    eligible, late = late_payment_eligible_and_late_masks(df)
    tmp = df[[supplier_key]].copy()
    tmp["_eligible"] = eligible.astype(int)
    tmp["_late"] = late.astype(int)
    g = tmp.groupby(supplier_key, observed=True)
    elig_count = g["_eligible"].sum()
    late_count = g["_late"].sum()
    ratio = late_count / elig_count.replace(0, np.nan)
    return ratio.fillna(0.0)


def compute_revenue_volatility_by_supplier(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """
    Per supplier: revenue volatility = std(monthly invoice totals) / mean(monthly totals)
    for that supplier only. 0 if fewer than 2 months or mean is 0.
    """
    monthly = _supplier_monthly_amounts(df, supplier_key)
    if monthly.empty:
        return pd.Series(dtype=float)
    out = {}
    for sup in monthly.index.get_level_values(0).unique():
        s = monthly.xs(sup, level=0).sort_index()
        if len(s) < 2 or float(s.mean()) == 0:
            out[sup] = 0.0
        else:
            out[sup] = float(s.std() / s.mean())
    return pd.Series(out)


def compute_client_concentration_within_supplier(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """
    Within-supplier concentration: largest single invoice amount / supplier total spend.

    Higher values mean spend with this supplier is concentrated on one invoice
    (operational / dependency risk within the relationship). Values differ per supplier.
    """
    if INVOICE_AMOUNT_COL not in df.columns or supplier_key not in df.columns:
        return pd.Series(dtype=float)
    g = df.groupby(supplier_key, observed=True)[INVOICE_AMOUNT_COL]
    max_inv = g.max()
    total = g.sum()
    ratio = max_inv / total.replace(0, np.nan)
    return ratio.fillna(0).replace([np.inf, -np.inf], 0)


def compute_payment_growth_by_supplier_month(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """
    Month-over-month growth in **monthly invoice revenue** per supplier.

    Formula per supplier time series: (x_t - x_{t-1}) / max(x_{t-1}, EPS), clipped to [-1, 1].

    Returns
    -------
    pd.Series
        MultiIndex (supplier_key, Period[M]) → payment_growth for that supplier-month.
    """
    monthly = _supplier_monthly_amounts(df, supplier_key)
    if monthly.empty:
        return pd.Series(dtype=float)
    rows = []
    for sup in monthly.index.get_level_values(0).unique():
        s = monthly.xs(sup, level=0).sort_index()
        growth = _safe_month_over_month_payment_growth(s)
        for m, val in growth.items():
            rows.append((sup, m, float(val)))
    if not rows:
        return pd.Series(dtype=float)
    idx = pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=[supplier_key, "_month"])
    return pd.Series([r[2] for r in rows], index=idx)


def compute_unpaid_ratio_by_supplier(df: pd.DataFrame, supplier_key: str) -> pd.Series:
    """Unpaid invoice ratio per supplier: % of invoices with unpaid_flag True."""
    if UNPAID_FLAG not in df.columns:
        return pd.Series(dtype=float)
    total = df.groupby(supplier_key, observed=True).size()
    unpaid = df.groupby(supplier_key, observed=True)[UNPAID_FLAG].sum()
    ratio = unpaid / total.replace(0, np.nan)
    return ratio.fillna(0)


# Engineered indicators (also the exact feature set for the ML / scoring pipeline)
INDICATOR_COLUMNS = [
    "late_payment_ratio",
    "revenue_volatility",
    "client_concentration",
    "payment_growth",
    "unpaid_ratio",
]

# Alias: normalization, risk_score, Isolation Forest, SHAP all use this list only
MODEL_INDICATOR_COLUMNS = list(INDICATOR_COLUMNS)


def compute_indicators(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute all five risk indicators per supplier and merge back to each invoice row.

    Returns
    -------
    df_with_indicators : pd.DataFrame
        Original dataframe with INDICATOR_COLUMNS filled from supplier-level metrics.
    indicator_summary : pd.DataFrame
        One row per supplier with all five indicators.
    """
    df = df.copy()
    supplier_key = _ensure_supplier_key(df)

    # 1. Late payment ratio (per supplier)
    late_ratio = compute_late_payment_ratio_by_supplier(df, supplier_key)
    df["late_payment_ratio"] = df[supplier_key].map(late_ratio).fillna(0)

    # 2. Revenue volatility (monthly, per supplier)
    rev_vol = compute_revenue_volatility_by_supplier(df, supplier_key)
    df["revenue_volatility"] = df[supplier_key].map(rev_vol).fillna(0)

    # 3. Client concentration (within supplier: max invoice / supplier total)
    conc = compute_client_concentration_within_supplier(df, supplier_key)
    df["client_concentration"] = df[supplier_key].map(conc).fillna(0)

    # 4. Payment growth (monthly MoM, per supplier → map by supplier + invoice month)
    growth_series = compute_payment_growth_by_supplier_month(df, supplier_key)
    if not growth_series.empty:
        df = _add_invoice_month(df)
        keys = list(zip(df[supplier_key], df["_month"]))
        df["payment_growth"] = [
            float(growth_series.get((s, m), 0.0)) if pd.notna(m) else 0.0
            for s, m in keys
        ]
        df = df.drop(columns=["_month"])
        pg = pd.to_numeric(df["payment_growth"], errors="coerce")
        pg = pg.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        df["payment_growth"] = np.clip(pg, _PAYMENT_GROWTH_CLIP_LOW, _PAYMENT_GROWTH_CLIP_HIGH)
    else:
        df["payment_growth"] = 0.0

    # 5. Unpaid ratio (per supplier)
    unpaid_ratio = compute_unpaid_ratio_by_supplier(df, supplier_key)
    df["unpaid_ratio"] = df[supplier_key].map(unpaid_ratio).fillna(0)

    for col in INDICATOR_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
    df[INDICATOR_COLUMNS] = df[INDICATOR_COLUMNS].fillna(0)

    # Summary: one row per supplier (merge precomputed series for consistency)
    suppliers = df[supplier_key].dropna().unique()
    indicator_summary = pd.DataFrame({supplier_key: suppliers})
    indicator_summary["late_payment_ratio"] = indicator_summary[supplier_key].map(late_ratio).fillna(0)
    indicator_summary["revenue_volatility"] = indicator_summary[supplier_key].map(rev_vol).fillna(0)
    indicator_summary["client_concentration"] = indicator_summary[supplier_key].map(conc).fillna(0)
    # payment_growth in summary: use supplier-level mean of absolute MoM (descriptive) or leave as NaN
    # For a single scalar per supplier, use mean absolute monthly growth across that supplier’s months
    if not growth_series.empty:
        growth_series = growth_series.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        growth_series = growth_series.clip(_PAYMENT_GROWTH_CLIP_LOW, _PAYMENT_GROWTH_CLIP_HIGH)
        mag = growth_series.abs().groupby(level=0).mean()
        indicator_summary["payment_growth"] = indicator_summary[supplier_key].map(mag).fillna(0)
    else:
        indicator_summary["payment_growth"] = 0.0
    indicator_summary["unpaid_ratio"] = indicator_summary[supplier_key].map(unpaid_ratio).fillna(0)

    indicator_summary = indicator_summary[[supplier_key] + INDICATOR_COLUMNS]

    return df, indicator_summary
