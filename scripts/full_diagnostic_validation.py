"""
Full diagnostic validation after the complete pipeline:
indicators -> normalization -> risk scoring -> anomaly detection -> explainability.

Usage:
  python scripts/full_diagnostic_validation.py [path/to/data.xlsx]

Writes outputs/full_diagnostic_validation.txt and prints to stdout.
"""

from __future__ import annotations

import sys
from io import StringIO
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

from src.data_preprocessing import load_and_preprocess
from src.indicators import compute_indicators
from src.normalization import normalize_indicators
from src.risk_scoring import compute_risk_scores
from src.anomaly_detection import detect_anomalies
from src.explainability import compute_shap_values
from src.upload_export_report import append_full_diagnostic_sections


def main() -> None:
    if len(sys.argv) > 1:
        data_path = Path(sys.argv[1])
    else:
        data_path = _project_root / "sample_invoices.xlsx"

    out_path = _project_root / "outputs" / "full_diagnostic_validation.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    buf = StringIO()

    if not data_path.exists():
        msg = f"ERROR: File not found: {data_path}\n"
        print(msg)
        out_path.write_text(msg, encoding="utf-8")
        sys.exit(1)

    df = load_and_preprocess(data_path)
    df, _ = compute_indicators(df)
    df = normalize_indicators(df)
    df = compute_risk_scores(df)
    df, model = detect_anomalies(df, contamination=0.1)
    df = compute_shap_values(df, model, max_samples=None)

    buf.write("FULL DIAGNOSTIC VALIDATION\n")
    buf.write(f"Data source: {data_path}\n")
    buf.write("Pipeline: preprocess -> indicators -> normalize -> risk_score -> anomalies -> SHAP\n")

    append_full_diagnostic_sections(df, buf)

    text = buf.getvalue()
    out_path.write_text(text, encoding="utf-8")
    print(text)
    print(f"\nSaved to: {out_path}")


if __name__ == "__main__":
    main()
