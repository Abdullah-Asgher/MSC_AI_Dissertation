"""
Evaluation of the risk pipeline using synthetic anomalies.

Creates synthetic anomalies (invoice delays, disputes, unpaid invoices),
runs the full pipeline, and verifies that the system flags them.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root for imports when run as script
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from src.data_preprocessing import load_and_preprocess
from src.indicators import compute_indicators
from src.indicator_validation import validate_indicators
from src.normalization import normalize_indicators
from src.risk_score_validation import verify_risk_scores
from src.risk_scoring import compute_risk_scores
from src.anomaly_detection import detect_anomalies


def create_synthetic_anomalies(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Create a copy of the dataframe with synthetic anomalies injected.

    - Increase invoice delays: add positive days_to_pay for a subset of rows.
    - Increase disputes: set days_in_dispute > 0 for a subset.
    - Simulate unpaid invoices: set fully_paid = False for a subset.

    Returns
    -------
    df_anomalous : pd.DataFrame
        Copy with synthetic anomalies; original rows are marked in column _synthetic_anomaly (True).
    """
    rng = np.random.RandomState(seed)
    df = df.copy()
    n = len(df)
    if n == 0:
        df["_synthetic_anomaly"] = []
        return df

    df["_synthetic_anomaly"] = False
    # 1) Delay anomaly: ~15% of rows get large positive days_to_pay
    delay_idx = rng.choice(n, size=max(1, n // 7), replace=False)
    if "days_to_pay" in df.columns:
        df.loc[df.index[delay_idx], "days_to_pay"] = df.loc[df.index[delay_idx], "days_to_pay"].fillna(0) + 60
    df.loc[df.index[delay_idx], "late_payment_flag"] = True
    df.loc[df.index[delay_idx], "_synthetic_anomaly"] = True

    # 2) Dispute anomaly: ~15% get days_in_dispute > 0
    dispute_idx = rng.choice(n, size=max(1, n // 7), replace=False)
    if "days_in_dispute" in df.columns:
        df.loc[df.index[dispute_idx], "days_in_dispute"] = df.loc[df.index[dispute_idx], "days_in_dispute"].fillna(0) + 30
    df.loc[df.index[dispute_idx], "dispute_flag"] = True
    df.loc[df.index[dispute_idx], "_synthetic_anomaly"] = True

    # 3) Unpaid anomaly: ~15% set fully_paid = False
    unpaid_idx = rng.choice(n, size=max(1, n // 7), replace=False)
    if "fully_paid" in df.columns:
        df.loc[df.index[unpaid_idx], "fully_paid"] = False
    df.loc[df.index[unpaid_idx], "unpaid_flag"] = True
    df.loc[df.index[unpaid_idx], "_synthetic_anomaly"] = True

    return df


def run_evaluation(file_path: str) -> dict:
    """
    Load data, inject synthetic anomalies, run full pipeline, compute detection metrics.

    Returns
    -------
    dict
        With keys: precision_anomaly, recall_anomaly, f1_anomaly, n_synthetic, n_detected, summary (str).
    """
    try:
        df = load_and_preprocess(file_path)
    except Exception as e:
        return {
            "error": str(e),
            "precision_anomaly": 0,
            "recall_anomaly": 0,
            "f1_anomaly": 0,
            "n_synthetic": 0,
            "n_detected": 0,
            "summary": f"Failed to load data: {e}",
        }

    if len(df) < 10:
        return {
            "precision_anomaly": 0,
            "recall_anomaly": 0,
            "f1_anomaly": 0,
            "n_synthetic": 0,
            "n_detected": 0,
            "summary": "Dataset too small for evaluation (need at least 10 rows).",
        }

    # Validate indicators on clean data (non-constancy, stats, per-supplier sample)
    df_clean_ind, _ = compute_indicators(df)
    print("\n")
    validate_indicators(df_clean_ind, print_results=True, strict=False)

    # Inject synthetic anomalies (on preprocessed df; then recompute indicators)
    df_anom = create_synthetic_anomalies(df)
    synthetic_mask = df_anom["_synthetic_anomaly"]
    n_synthetic = synthetic_mask.sum()

    # Recompute indicators from the anomalous data (so late_payment_ratio etc. reflect the injections)
    df_anom, _ = compute_indicators(df_anom)
    df_norm = normalize_indicators(df_anom)
    df_scored = compute_risk_scores(df_norm)
    print("\n")
    verify_risk_scores(df_scored, recalculate=True, print_results=True, strict=False)
    df_out, _ = detect_anomalies(df_scored, contamination=0.15)

    anomaly_flag = df_out["anomaly_flag"] if "anomaly_flag" in df_out.columns else pd.Series(1, index=df_out.index)
    predicted_anomaly = anomaly_flag == -1
    n_detected = predicted_anomaly.sum()

    # True positives: rows we marked synthetic AND model flagged as anomaly
    tp = (synthetic_mask & predicted_anomaly).sum()
    recall = tp / n_synthetic if n_synthetic > 0 else 0
    precision = tp / n_detected if n_detected > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    summary = (
        f"Evaluation summary:\n"
        f"  Rows: {len(df)}, Synthetic anomalies injected: {n_synthetic}\n"
        f"  Anomalies detected by model: {n_detected}\n"
        f"  Precision (anomaly): {precision:.2%}, Recall (anomaly): {recall:.2%}, F1: {f1:.2%}\n"
        f"  System {'detects' if recall > 0.1 else 'may not reliably detect'} synthetic anomalies."
    )

    return {
        "precision_anomaly": precision,
        "recall_anomaly": recall,
        "f1_anomaly": f1,
        "n_synthetic": int(n_synthetic),
        "n_detected": int(n_detected),
        "summary": summary,
    }


def main():
    """Run evaluation; expects path to Excel file as first argument or uses sample data."""
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        # Create minimal sample Excel if no file given
        path = _project_root / "sample_invoices.xlsx"
        if not path.exists():
            print("No Excel path provided and sample_invoices.xlsx not found.")
            print("Usage: python -m src.evaluation <path_to_data.xlsx>")
            sys.exit(1)
    result = run_evaluation(str(path))
    if "error" in result:
        print("Error:", result["error"])
        sys.exit(1)
    print(result["summary"])
    print("\nMetrics: Precision = {:.2%}, Recall = {:.2%}, F1 = {:.2%}".format(
        result["precision_anomaly"], result["recall_anomaly"], result["f1_anomaly"]))


if __name__ == "__main__":
    main()
