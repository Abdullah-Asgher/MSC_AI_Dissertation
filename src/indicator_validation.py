"""
Validation checks for financial indicators.

Reports unique value counts, per-supplier samples, summary statistics,
and flags indicators that are constant across the dataset.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .indicators import INDICATOR_COLUMNS, late_payment_eligible_and_late_masks


def _resolve_supplier_key(df: pd.DataFrame) -> str:
    if "supplier_name" in df.columns and df["supplier_name"].notna().any():
        return "supplier_name"
    if "supplier_number" in df.columns and df["supplier_number"].notna().any():
        return "supplier_number"
    raise ValueError("DataFrame must contain supplier_name or supplier_number for per-supplier sampling.")


def validate_indicators(
    df: pd.DataFrame,
    indicator_columns: Optional[List[str]] = None,
    max_suppliers_in_sample: int = 15,
    float_tol: float = 1e-12,
    print_results: bool = True,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Validate indicator columns: uniqueness, non-constancy, summary stats, per-supplier sample.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe that already includes indicator columns (e.g. output of compute_indicators).
    indicator_columns : list, optional
        Defaults to INDICATOR_COLUMNS (only columns present in df are used).
    max_suppliers_in_sample : int
        Max suppliers to show in the per-supplier sample table.
    float_tol : float
        Treat numeric column as constant if std < this value and nunique <= 1.
    print_results : bool
        If True, print a human-readable report to stdout.
    strict : bool
        If True, raise ValueError if any indicator is constant across the full dataset.

    Returns
    -------
    dict
        Keys: unique_counts, constant_columns, all_vary, summary_stats (DataFrame),
        sample_per_supplier (DataFrame), supplier_key, report_text.
    """
    cols = indicator_columns if indicator_columns is not None else INDICATOR_COLUMNS
    cols = [c for c in cols if c in df.columns]
    if not cols:
        empty = {
            "unique_counts": {},
            "constant_columns": [],
            "all_vary": True,
            "summary_stats": pd.DataFrame(),
            "sample_per_supplier": pd.DataFrame(),
            "supplier_key": None,
            "report_text": "No indicator columns found in dataframe.",
        }
        if print_results:
            print(empty["report_text"])
        return empty

    supplier_key = _resolve_supplier_key(df)

    # Unique counts (dataset-level)
    unique_counts: Dict[str, int] = {}
    constant_columns: List[str] = []
    for c in cols:
        s = df[c]
        nu = s.nunique(dropna=True)
        unique_counts[c] = int(nu)
        is_constant = nu <= 1
        if not is_constant and pd.api.types.is_numeric_dtype(s):
            if float(s.std(skipna=True) or 0) < float_tol:
                is_constant = True
        if is_constant:
            constant_columns.append(c)

    all_vary = len(constant_columns) == 0

    # Summary statistics
    summary_stats = df[cols].describe(include="all").T
    summary_stats.insert(0, "nunique", [unique_counts[c] for c in summary_stats.index])

    # One row per supplier: first occurrence (indicators are constant within supplier except payment_growth)
    # For sampling we show groupby first() so user sees supplier-level values where applicable
    agg_sample = df.groupby(supplier_key, observed=True)[cols].first().reset_index()
    n_sup = len(agg_sample)
    sample_per_supplier = agg_sample.head(max_suppliers_in_sample)

    report_lines = _build_report_lines(
        unique_counts=unique_counts,
        constant_columns=constant_columns,
        all_vary=all_vary,
        summary_stats=summary_stats,
        sample_per_supplier=sample_per_supplier,
        supplier_key=supplier_key,
        n_suppliers_total=n_sup,
        n_rows=len(df),
        df=df,
    )
    report_text = "\n".join(report_lines)

    if print_results:
        print(report_text)

    if strict and constant_columns:
        raise ValueError(
            "Indicator validation failed: constant across dataset — "
            + ", ".join(constant_columns)
        )

    return {
        "unique_counts": unique_counts,
        "constant_columns": constant_columns,
        "all_vary": all_vary,
        "summary_stats": summary_stats,
        "sample_per_supplier": sample_per_supplier,
        "supplier_key": supplier_key,
        "n_suppliers": n_sup,
        "report_text": report_text,
    }


def _append_late_payment_ratio_distribution(
    df: pd.DataFrame, supplier_key: str, lines: List[str]
) -> None:
    """Per-supplier late_payment_ratio describe + histogram; row-level eligible/late counts."""
    if supplier_key not in df.columns or "late_payment_ratio" not in df.columns:
        return
    eligible, late = late_payment_eligible_and_late_masks(df)
    lines.append("--- late_payment_ratio (paid + both dates only; unpaid / missing dates excluded) ---")
    lines.append(
        f"  Invoice rows eligible for ratio: {int(eligible.sum())} | "
        f"late among them: {int(late.sum())}"
    )
    if int(eligible.sum()) > 0:
        lines.append(
            f"  Overall (row-level, eligible only): {late.sum() / eligible.sum():.4f} late fraction"
        )
    lines.append("")
    per_sup = df.groupby(supplier_key, observed=True)["late_payment_ratio"].first()
    lines.append("  Distribution — one value per supplier (describe):")
    for line in per_sup.describe().to_string().splitlines():
        lines.append("  " + line)
    lines.append("")
    try:
        binned = pd.cut(
            per_sup.clip(lower=0.0, upper=1.0),
            bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            include_lowest=True,
        )
        counts = binned.value_counts().sort_index()
        lines.append("  Supplier count by ratio band (0,0.2] (0.2,0.4] … (0.8,1.0]:")
        for line in counts.to_string().splitlines():
            lines.append("  " + line)
    except Exception:
        lines.append("  (could not bin supplier ratios)")
    lines.append("")


def _append_payment_growth_summary(df: pd.DataFrame, lines: List[str]) -> None:
    """Min / max / mean for payment_growth (clipped MoM); confirms reasonable range."""
    if "payment_growth" not in df.columns:
        return
    s = pd.to_numeric(df["payment_growth"], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    lines.append("--- payment_growth (MoM monthly revenue per supplier; clipped [-1, 1]) ---")
    lines.append(
        "  Formula: (current_month - previous_month) / max(previous_month, ε); "
        "non-finite → 0; first supplier-month → 0."
    )
    if s.empty:
        lines.append("  (no finite values)")
    else:
        lines.append(f"  min:  {float(s.min()):.6f}")
        lines.append(f"  max:  {float(s.max()):.6f}")
        lines.append(f"  mean: {float(s.mean()):.6f}")
        in_range = bool(s.min() >= -1.0 - 1e-9 and s.max() <= 1.0 + 1e-9)
        lines.append(f"  All values in [-1, 1]: {'YES' if in_range else 'NO'}")
    lines.append("")


def _build_report_lines(
    unique_counts: Dict[str, int],
    constant_columns: List[str],
    all_vary: bool,
    summary_stats: pd.DataFrame,
    sample_per_supplier: pd.DataFrame,
    supplier_key: str,
    n_suppliers_total: int,
    n_rows: int,
    df: Optional[pd.DataFrame] = None,
) -> List[str]:
    lines: List[str] = []
    sep = "=" * 72
    lines.append(sep)
    lines.append("FINANCIAL INDICATORS - VALIDATION REPORT")
    lines.append(sep)
    lines.append(f"Rows: {n_rows} | Suppliers ({supplier_key}): {n_suppliers_total}")
    lines.append("")

    lines.append("--- Unique value count per indicator (full dataset) ---")
    for col, n in unique_counts.items():
        flag = "  [CONSTANT]" if col in constant_columns else ""
        lines.append(f"  {col}: {n} unique{flag}")
    lines.append("")

    if all_vary:
        lines.append("--- Non-constancy check: PASS (each indicator has >1 distinct value) ---")
    else:
        lines.append("--- Non-constancy check: FAIL ---")
        lines.append(
            "  The following indicators are constant (or numerically flat) across all rows:"
        )
        for c in constant_columns:
            lines.append(f"    - {c}")
    lines.append("")

    lines.append(f"--- Sample per supplier (first {len(sample_per_supplier)} of {n_suppliers_total}) ---")
    lines.append(sample_per_supplier.to_string(index=False))
    lines.append("")

    if df is not None:
        _append_late_payment_ratio_distribution(df, supplier_key, lines)
        _append_payment_growth_summary(df, lines)

    lines.append("--- Summary statistics (all rows) ---")
    lines.append(summary_stats.to_string())
    lines.append(sep)

    return lines


def run_validation_from_excel(path: Union[str, Path, io.BytesIO]) -> Dict[str, Any]:
    """Load Excel, preprocess, compute indicators, run validation (prints by default)."""
    _project_root = Path(__file__).resolve().parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

    from .data_preprocessing import load_and_preprocess
    from .indicators import compute_indicators

    df = load_and_preprocess(path)
    df_ind, _ = compute_indicators(df)
    return validate_indicators(df_ind, print_results=True, strict=False)


def main() -> None:
    """CLI: python -m src.indicator_validation [path/to/file.xlsx]"""
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    if len(sys.argv) < 2:
        default = _root / "sample_invoices.xlsx"
        if default.exists():
            path = default
            print(f"No path given; using {path}\n")
        else:
            print("Usage: python -m src.indicator_validation <path_to_data.xlsx>")
            sys.exit(1)
    else:
        path = Path(sys.argv[1])
    run_validation_from_excel(path)


if __name__ == "__main__":
    main()
