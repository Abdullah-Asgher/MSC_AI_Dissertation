"""
Verification for composite risk scores: distribution, min/max/mean, variation check.

Optionally recomputes risk_score from normalized indicators before verifying.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .risk_scoring import (
    RISK_LEVEL_HIGH,
    RISK_LEVEL_LOW,
    RISK_LEVEL_MEDIUM,
    categorize_risk_level,
)

RISK_SCORE_COL = "risk_score"


def verify_risk_scores(
    df: pd.DataFrame,
    score_col: str = RISK_SCORE_COL,
    recalculate: bool = False,
    n_bins: int = 20,
    float_tol: float = 1e-9,
    print_results: bool = True,
    strict: bool = False,
) -> Dict[str, Any]:
    """
    Verify risk score distribution and that scores vary across rows.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain `score_col` (or normalized columns if recalculate=True).
    score_col : str
        Column name for the composite score.
    recalculate : bool
        If True, run compute_risk_scores on a copy of df first (needs *_normalized columns).
    n_bins : int
        Number of histogram bins for distribution summary.
    float_tol : float
        Treat scores as non-varying if (max - min) < tol or std < tol.
    print_results : bool
        Print report to stdout.
    strict : bool
        If True, raise ValueError when variation check fails.

    Returns
    -------
    dict
        Keys include: min, max, mean, std, median, nunique, range, has_variation,
        distribution (DataFrame of bin edges and counts), report_text, n_rows.
    """
    d = df.copy()
    if recalculate:
        from .risk_scoring import compute_risk_scores

        d = compute_risk_scores(d)

    if score_col not in d.columns:
        empty = {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "median": None,
            "nunique": 0,
            "range": None,
            "has_variation": False,
            "distribution": pd.DataFrame(),
            "risk_level_distribution": {},
            "report_text": f"Column '{score_col}' not found.",
            "n_rows": len(d),
        }
        if print_results:
            print(empty["report_text"])
        if strict:
            raise ValueError(empty["report_text"])
        return empty

    s = pd.to_numeric(d[score_col], errors="coerce").dropna()
    n_rows = len(s)
    if n_rows == 0:
        msg = "No valid risk_score values."
        out = {
            "min": None,
            "max": None,
            "mean": None,
            "std": None,
            "median": None,
            "nunique": 0,
            "range": None,
            "has_variation": False,
            "distribution": pd.DataFrame(),
            "risk_level_distribution": {},
            "report_text": msg,
            "n_rows": 0,
        }
        if print_results:
            print(msg)
        if strict:
            raise ValueError(msg)
        return out

    vmin = float(s.min())
    vmax = float(s.max())
    mean = float(s.mean())
    std = float(s.std(ddof=0)) if n_rows > 0 else 0.0
    median = float(s.median())
    nunique = int(s.nunique(dropna=True))
    rng = vmax - vmin
    has_variation = nunique > 1 and rng >= float_tol and std >= float_tol

    # Histogram (fixed bins on [0, 1] since score is clipped there)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    counts, edges = np.histogram(s.values, bins=bins)
    distribution = pd.DataFrame(
        {
            "bin_low": edges[:-1],
            "bin_high": edges[1:],
            "count": counts.astype(int),
        }
    )

    lines: List[str] = []
    sep = "=" * 72
    lines.append(sep)
    lines.append("RISK SCORE - VERIFICATION REPORT")
    lines.append(sep)
    lines.append(f"Rows (valid scores): {n_rows}")
    if recalculate:
        lines.append("Scores were recomputed via compute_risk_scores() before verification.")
    lines.append("")
    lines.append("--- Summary statistics ---")
    lines.append(f"  min:    {vmin:.6f}")
    lines.append(f"  max:    {vmax:.6f}")
    lines.append(f"  mean:   {mean:.6f}")
    lines.append(f"  median: {median:.6f}")
    lines.append(f"  std:    {std:.6f}")
    lines.append(f"  range (max - min): {rng:.6f}")
    lines.append(f"  nunique: {nunique}")
    lines.append("")
    # risk_level from same thresholds as compute_risk_scores (derived from score for consistency)
    risk_level_series = categorize_risk_level(d[score_col])
    n_rl = len(risk_level_series)
    rl_order = [RISK_LEVEL_LOW, RISK_LEVEL_MEDIUM, RISK_LEVEL_HIGH]
    vc = risk_level_series.value_counts()
    lines.append("--- risk_level distribution (from risk_score) ---")
    lines.append("  Bands: Low Risk < 0.3 | Medium Risk 0.3–0.5 | High Risk > 0.5")
    for label in rl_order:
        cnt = int(vc.get(label, 0))
        pct = 100.0 * cnt / n_rl if n_rl else 0.0
        lines.append(f"  {label}: {cnt} ({pct:.2f}%)")
    lines.append("")
    lines.append("--- Variation check ---")
    if has_variation:
        lines.append("  PASS: Risk scores vary across the dataset (nunique > 1, range and std above tolerance).")
    else:
        lines.append("  FAIL: Risk scores are constant or numerically flat across all rows.")
    lines.append("")
    lines.append(f"--- Distribution (histogram, {n_bins} bins on [0, 1]) ---")
    for _, row in distribution.iterrows():
        if row["count"] > 0:
            lines.append(
                f"  [{row['bin_low']:.3f}, {row['bin_high']:.3f}): {int(row['count'])}"
            )
    lines.append(sep)

    risk_level_distribution = {lbl: int(vc.get(lbl, 0)) for lbl in rl_order}

    report_text = "\n".join(lines)
    if print_results:
        print(report_text)

    if strict and not has_variation:
        raise ValueError("Risk score verification failed: no variation across dataset.")

    return {
        "min": vmin,
        "max": vmax,
        "mean": mean,
        "std": std,
        "median": median,
        "nunique": nunique,
        "range": rng,
        "has_variation": has_variation,
        "distribution": distribution,
        "risk_level_distribution": risk_level_distribution,
        "report_text": report_text,
        "n_rows": n_rows,
    }


def run_verification_from_excel(path: Union[str, Path]) -> Dict[str, Any]:
    """Load Excel, full pipeline through risk scoring, verify (prints by default)."""
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from .data_preprocessing import load_and_preprocess
    from .indicators import compute_indicators
    from .normalization import normalize_indicators
    from .risk_scoring import compute_risk_scores

    df = load_and_preprocess(path)
    df_ind, _ = compute_indicators(df)
    df_norm = normalize_indicators(df_ind)
    df_scored = compute_risk_scores(df_norm)
    # Verify with explicit recalculation to match pipeline definition
    return verify_risk_scores(df_scored, recalculate=True, print_results=True, strict=False)


def main() -> None:
    """CLI: python -m src.risk_score_validation [path/to/file.xlsx]"""
    _root = Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    if len(sys.argv) < 2:
        default = _root / "sample_invoices.xlsx"
        if default.exists():
            path = default
            print(f"No path given; using {path}\n")
        else:
            print("Usage: python -m src.risk_score_validation <path_to_data.xlsx>")
            sys.exit(1)
    else:
        path = Path(sys.argv[1])
    run_verification_from_excel(path)


if __name__ == "__main__":
    main()
