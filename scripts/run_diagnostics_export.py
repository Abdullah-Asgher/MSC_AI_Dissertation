"""
Run diagnostic summaries and write results to outputs/diagnostics_results.txt.

Usage:
  python scripts/run_diagnostics_export.py [path/to/data.xlsx]
  (defaults to sample_invoices.xlsx in project root if present)
"""

import io
import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import pandas as pd

from src.data_preprocessing import load_and_preprocess
from src.indicators import compute_indicators
from src.normalization import normalize_indicators
from src.risk_scoring import compute_risk_scores
from src.anomaly_detection import detect_anomalies
from src.explainability import compute_shap_values
from src.normalization import get_normalized_indicator_columns

# Raw indicators used in reporting (same set as model inputs after normalization)
INDICATOR_COLS = [
    "late_payment_ratio",
    "revenue_volatility",
    "client_concentration",
    "payment_growth",
    "unpaid_ratio",
]


def main():
    if len(sys.argv) > 1:
        data_path = Path(sys.argv[1])
    else:
        data_path = _project_root / "sample_invoices.xlsx"

    out_path = _project_root / "outputs" / "diagnostics_results.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    append = lines.append

    append("=" * 72)
    append("DIAGNOSTICS EXPORT")
    append(f"Data: {data_path}")
    append("Model features (normalized column names): " + ", ".join(get_normalized_indicator_columns()))
    append("=" * 72)

    if not data_path.exists():
        append(f"ERROR: File not found: {data_path}")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        print(f"Wrote {out_path}")
        sys.exit(1)

    df = load_and_preprocess(data_path)
    df, _ = compute_indicators(df)
    df = normalize_indicators(df)
    df = compute_risk_scores(df)
    df, model = detect_anomalies(df, contamination=0.1)
    df = compute_shap_values(df, model, max_samples=None)

    append("")
    append("--- 1) groupby('supplier_name')[indicators].mean().head(10) ---")
    append("")
    if "supplier_name" not in df.columns:
        append("(supplier_name missing; skipping groupby)")
    else:
        g = df.groupby("supplier_name", observed=True)[INDICATOR_COLS].mean().head(10)
        append(g.to_string())

    append("")
    append("--- 2) nunique() per indicator column ---")
    append("")
    for col in INDICATOR_COLS:
        if col in df.columns:
            append(f"{col}  {df[col].nunique()}")
        else:
            append(f"{col}  (column missing)")

    append("")
    append("--- 3) df['risk_score'].describe() ---")
    append("")
    if "risk_score" in df.columns:
        append(df["risk_score"].describe().to_string())
    else:
        append("(risk_score missing)")

    append("")
    append("--- 4) df['anomaly_flag'].value_counts() ---")
    append("")
    if "anomaly_flag" in df.columns:
        append(df["anomaly_flag"].value_counts().to_string())
    else:
        append("(anomaly_flag missing)")

    append("")
    append("--- 5) df[['top_risk_factors', 'risk_score']].head() ---")
    append("")
    if "top_risk_factors" in df.columns and "risk_score" in df.columns:
        append(df[["top_risk_factors", "risk_score"]].head().to_string())
    else:
        append("(columns missing)")

    append("")
    append("=" * 72)
    append(f"Rows in dataframe: {len(df)}")
    append("=" * 72)

    text = "\n".join(lines)
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
