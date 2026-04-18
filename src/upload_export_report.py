"""
Build and save a full text report after a dashboard upload (or any post-pipeline dataframe).

Used by Streamlit to write outputs/upload_report_<stem>_<timestamp>.txt
"""

from __future__ import annotations

import re
from datetime import datetime
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

from .normalization import get_normalized_indicator_columns

DIAG_INDICATORS = [
    "late_payment_ratio",
    "revenue_volatility",
    "client_concentration",
    "payment_growth",
    "unpaid_ratio",
]


def _supplier_col(df: pd.DataFrame) -> str:
    if "supplier_name" in df.columns and df["supplier_name"].notna().any():
        return "supplier_name"
    if "supplier_number" in df.columns and df["supplier_number"].notna().any():
        return "supplier_number"
    raise ValueError("Need supplier_name or supplier_number.")


def append_full_diagnostic_sections(df: pd.DataFrame, buf: StringIO) -> None:
    """Sections 1–7 (same as scripts/full_diagnostic_validation.py)."""
    p = buf.write

    def section(title: str) -> None:
        p("\n")
        p("=" * 76 + "\n")
        p(f" {title}\n")
        p("=" * 76 + "\n")

    sk = _supplier_col(df)

    section("1. SUPPLIER-LEVEL INDICATOR VALIDATION (mean per supplier)")
    g = df.groupby(sk, observed=True)[DIAG_INDICATORS].mean().head(10)
    p(g.to_string())
    p("\n")

    section("2. UNIQUENESS CHECK (full dataframe, raw indicator columns)")
    for col in DIAG_INDICATORS:
        if col in df.columns:
            p(f"  {col}:  nunique = {df[col].nunique()}\n")
        else:
            p(f"  {col}:  (missing)\n")

    section("3. RISK SCORE VALIDATION")
    if "risk_score" in df.columns:
        p(str(df["risk_score"].describe()))
        p("\n\n")
    else:
        p("(risk_score missing)\n\n")
    if "risk_level" in df.columns:
        p("risk_level value counts (bands: Low < 0.3 | Medium 0.3–0.5 | High > 0.5):\n")
        order = ["Low Risk", "Medium Risk", "High Risk"]
        vc = df["risk_level"].value_counts()
        for lab in order:
            if lab in vc.index:
                p(f"  {lab}: {int(vc[lab])}\n")
        for lab, c in vc.items():
            if lab not in order:
                p(f"  {lab}: {int(c)}\n")
        p("\n")
    else:
        p("(risk_level missing)\n")

    section("4. ANOMALY DETECTION VALIDATION")
    if "anomaly_flag" in df.columns:
        vc = df["anomaly_flag"].value_counts()
        p(str(vc))
        p("\n")
        n = len(df)
        n_anom = (df["anomaly_flag"] == -1).sum()
        pct = 100.0 * n_anom / n if n else 0.0
        p(f"  Anomaly count (-1): {int(n_anom)}\n")
        p(f"  Percentage of anomalies: {pct:.2f}%\n")
    else:
        p("(anomaly_flag missing)\n")

    section("5. EXPLAINABILITY SANITY CHECK (first 10 rows)")
    cols = [c for c in ["top_risk_factors", "risk_score", "risk_level"] if c in df.columns]
    if cols:
        p(str(df[cols].head(10).to_string()))
        p("\n")
    else:
        p("(columns missing)\n")

    section("6. PAYMENT GROWTH SANITY")
    if "payment_growth" in df.columns:
        pg = df["payment_growth"]
        p(f"  min:   {pg.min():.6f}\n")
        p(f"  max:   {pg.max():.6f}\n")
        p(f"  mean:  {pg.mean():.6f}\n")
        lo, hi = float(pg.min()), float(pg.max())
        ok = lo >= -1.0 - 1e-9 and hi <= 1.0 + 1e-9
        p(f"  Within [-1, +1] (clipped pipeline): {'YES' if ok else 'NO'}\n")
    else:
        p("(payment_growth missing)\n")

    section("7. FINAL SUMMARY")
    norm_feats = get_normalized_indicator_columns()
    p(f"  Total rows: {len(df)}\n\n")
    p("  Final model features (normalized columns used by IF / SHAP / risk score):\n")
    for f in norm_feats:
        p(f"    - {f}\n")
    p("\n")

    constant_norm = []
    for nc in norm_feats:
        if nc not in df.columns:
            continue
        nu = df[nc].nunique(dropna=True)
        if nu <= 1:
            constant_norm.append(nc)
    if constant_norm:
        p("  Constant columns among model features (FAIL):\n")
        for c in constant_norm:
            p(f"    - {c}\n")
        p("\n  Confirmation: constant columns EXIST in model inputs.\n")
    else:
        p("  Confirmation: no constant columns among model normalized features (PASS).\n")


def safe_upload_stem(original_filename: str, max_len: int = 50) -> str:
    stem = Path(original_filename).stem
    stem = re.sub(r"[^\w\-.]+", "_", stem, flags=re.UNICODE)
    stem = stem.strip("_") or "upload"
    return stem[:max_len]


def build_upload_session_report(
    df_final: pd.DataFrame,
    original_filename: str,
    insights_text: str,
    validation_report_text: Optional[str] = None,
    risk_verification_report_text: Optional[str] = None,
    shap_diversity: Optional[Dict[str, Any]] = None,
) -> str:
    """Assemble full copy-paste friendly report."""
    buf = StringIO()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    buf.write("UPLOAD SESSION REPORT — SME FINANCIAL RISK DECISION-SUPPORT\n")
    buf.write(f"Generated (local time): {ts}\n")
    buf.write(f"Source file: {original_filename}\n")
    buf.write(
        "Pipeline: preprocess → indicators → normalize → risk_score → anomalies → SHAP → insights\n"
    )
    _norm_feats = get_normalized_indicator_columns()
    buf.write("Final model features (normalized column names; dispute_ratio excluded): ")
    buf.write(", ".join(_norm_feats) + "\n")
    append_full_diagnostic_sections(df_final, buf)

    buf.write("\n")
    buf.write("=" * 76 + "\n")
    buf.write(" INDICATOR VALIDATION (full text)\n")
    buf.write("=" * 76 + "\n")
    buf.write((validation_report_text or "(not available)").strip() + "\n")

    buf.write("\n")
    buf.write("=" * 76 + "\n")
    buf.write(" RISK SCORE VERIFICATION (full text)\n")
    buf.write("=" * 76 + "\n")
    buf.write((risk_verification_report_text or "(not available)").strip() + "\n")

    if shap_diversity:
        buf.write("\n")
        buf.write("=" * 76 + "\n")
        buf.write(" SHAP TOP-FACTOR DIVERSITY\n")
        buf.write("=" * 76 + "\n")
        buf.write(
            f"  Rows with top_risk_factors: {shap_diversity.get('n_rows', 0)}\n"
            f"  Distinct top-factor patterns: {shap_diversity.get('n_unique_tops', 0)}\n"
            f"  Uniqueness ratio: {shap_diversity.get('diversity_ratio', 0):.2%}\n"
        )

    buf.write("\n")
    buf.write("=" * 76 + "\n")
    buf.write(" GENERATED INSIGHTS (natural language)\n")
    buf.write("=" * 76 + "\n")
    buf.write(insights_text.strip() + "\n")

    buf.write("\n" + "=" * 76 + "\n")
    buf.write(" END OF REPORT\n")
    buf.write("=" * 76 + "\n")
    return buf.getvalue()


def save_upload_session_report(
    df_final: pd.DataFrame,
    original_filename: str,
    insights_text: str,
    output_dir: Path,
    validation_report_text: Optional[str] = None,
    risk_verification_report_text: Optional[str] = None,
    shap_diversity: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Write report under output_dir with name upload_report_<stem>_<timestamp>.txt

    Returns path to the written file.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = safe_upload_stem(original_filename)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"upload_report_{stem}_{ts}.txt"
    text = build_upload_session_report(
        df_final,
        original_filename,
        insights_text,
        validation_report_text=validation_report_text,
        risk_verification_report_text=risk_verification_report_text,
        shap_diversity=shap_diversity,
    )
    out_path.write_text(text, encoding="utf-8")
    return out_path
