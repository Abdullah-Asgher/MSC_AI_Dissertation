"""
Streamlit dashboard for the SME Financial Risk Decision-Support System.

Provides: file upload, cleaned data view, indicators, risk score, anomalies,
SHAP explanations, and generated insights.
"""

import sys
from pathlib import Path

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import inspect

import streamlit as st
import pandas as pd
import numpy as np

# Streamlit: use width="stretch" when supported, else use_container_width=True
if "width" in inspect.signature(st.dataframe).parameters:
    _DATAFRAME_LAYOUT = {"width": "stretch"}
else:
    _DATAFRAME_LAYOUT = {"use_container_width": True}

from src.data_preprocessing import load_and_preprocess
from src.indicators import compute_indicators, INDICATOR_COLUMNS
from src.normalization import normalize_indicators, get_normalized_indicator_columns
from src.risk_scoring import compute_risk_scores
from src.baseline_risk import (
    THRESH_CLIENT_CONCENTRATION,
    THRESH_LATE_PAYMENT,
    THRESH_REVENUE_VOLATILITY,
    THRESH_UNPAID,
    compute_baseline_risk_flag,
    summarize_baseline_vs_risk_level,
)
from src.anomaly_detection import detect_anomalies
from src.explainability import compute_shap_values

try:
    from src.explainability import summarize_top_factor_diversity
except ImportError:
    # Older/cached explainability modules may lack this helper; keep dashboard runnable.
    def summarize_top_factor_diversity(df, top_col: str = "top_risk_factors"):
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
from src.insight_generator import generate_insights
from src.indicator_validation import validate_indicators
from src.risk_score_validation import verify_risk_scores
from src.upload_export_report import save_upload_session_report


OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(page_title="SME Financial Risk Decision-Support", layout="wide")
st.title("AI-Based SME Financial Risk Decision-Support System")
st.markdown("Upload an Excel file with invoice and payment records to compute risk indicators, scores, and insights.")

# File upload
uploaded = st.file_uploader("Upload Excel file (.xlsx)", type=["xlsx", "xls"])
if not uploaded:
    st.info("Please upload an Excel file to begin.")
    st.stop()

@st.cache_data(show_spinner="Loading and preprocessing data...")
def run_pipeline(uploaded_file):
    import io
    with st.spinner("Loading..."):
        df = load_and_preprocess(io.BytesIO(uploaded_file.read()))
    if df.empty:
        return None, None, None, None, None, "", None
    df_ind, summary = compute_indicators(df)
    df_norm = normalize_indicators(df_ind)
    df_scored = compute_risk_scores(df_norm)
    df_scored = compute_baseline_risk_flag(df_scored)
    df_anom, model = detect_anomalies(df_scored, contamination=0.1)
    # SHAP for all rows (batched internally); uses inlier background for TreeExplainer
    df_anom = compute_shap_values(df_anom, model, max_samples=None)
    insights = generate_insights(df_anom)
    return df, df_ind, df_norm, df_scored, df_anom, insights, summary

df_raw, df_ind, df_norm, df_scored, df_anom, insights, indicator_summary = run_pipeline(uploaded)
if df_raw is None:
    st.error("Could not load data or file is empty.")
    st.stop()

validation = validate_indicators(df_ind, print_results=False, strict=False)
# Recalculate risk_score from normalized indicators and verify distribution / variation
risk_verify = verify_risk_scores(df_scored, recalculate=True, print_results=False, strict=False)
shap_diversity = summarize_top_factor_diversity(df_anom, "top_risk_factors")

# Save full report to outputs/ once per distinct upload (name + size)
if "upload_export_key" not in st.session_state:
    st.session_state.upload_export_key = None
if "upload_export_path" not in st.session_state:
    st.session_state.upload_export_path = None

try:
    _upload_sig = f"{uploaded.name}_{uploaded.size}"
except Exception:
    _upload_sig = f"{uploaded.name}_{id(uploaded)}"

if st.session_state.upload_export_key != _upload_sig:
    try:
        _saved = save_upload_session_report(
            df_anom,
            uploaded.name,
            insights,
            OUTPUTS_DIR,
            validation_report_text=validation.get("report_text"),
            risk_verification_report_text=risk_verify.get("report_text"),
            shap_diversity=shap_diversity,
        )
        st.session_state.upload_export_key = _upload_sig
        st.session_state.upload_export_path = str(_saved.resolve())
    except Exception as e:
        st.session_state.upload_export_path = None
        st.warning(f"Could not save report to outputs folder: {e}")

if st.session_state.get("upload_export_path"):
    st.success(
        "**Results saved** for easy copy-paste. Open this file in your project folder:\n\n`"
        + st.session_state.upload_export_path
        + "`\n\nEach new upload creates a **new** file: `outputs/upload_report_<your_file_name>_<timestamp>.txt`"
    )

# Tabs
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "Cleaned data",
    "Indicators",
    "Validation",
    "Risk score & anomalies",
    "SHAP explainability",
    "Insights",
    "Summary",
])

with tab1:
    st.subheader("Cleaned dataset")
    st.caption("Preprocessed columns and derived features (days_to_pay, late_payment_flag, unpaid_flag, dispute_flag).")
    display_cols = [c for c in df_raw.columns if not c.startswith("_")]
    st.dataframe(df_raw[display_cols].head(500), **_DATAFRAME_LAYOUT)
    st.caption(f"Showing up to 500 of {len(df_raw)} rows.")

with tab2:
    st.subheader("Financial risk indicators")
    st.caption("Per-invoice indicator values (from supplier/month aggregates).")
    ind_cols = [c for c in INDICATOR_COLUMNS if c in df_ind.columns]
    if ind_cols:
        id_col = "supplier_name" if "supplier_name" in df_ind.columns else ("supplier_number" if "supplier_number" in df_ind.columns else None)
        show_df = df_ind[[id_col] + ind_cols].head(300) if id_col else df_ind[ind_cols].head(300)
        st.dataframe(show_df, **_DATAFRAME_LAYOUT)
    if indicator_summary is not None and not indicator_summary.empty:
        st.subheader("Indicator summary (per supplier)")
        st.dataframe(indicator_summary.head(50), **_DATAFRAME_LAYOUT)

with tab3:
    st.subheader("Indicator validation")
    st.caption(
        "Checks that indicators are not constant across the dataset; shows unique counts, "
        "a per-supplier sample, and summary statistics."
    )
    if validation.get("all_vary"):
        st.success("Non-constancy check: **PASS** — each indicator has more than one distinct value.")
    else:
        st.error(
            "**FAIL** — constant (or flat) indicators: "
            + ", ".join(validation.get("constant_columns", []))
        )
    st.markdown("**Unique value count (full dataset)**")
    uc = validation.get("unique_counts") or {}
    if uc:
        st.dataframe(
            pd.DataFrame([{"indicator": k, "n_unique": v} for k, v in uc.items()]),
            **_DATAFRAME_LAYOUT,
            hide_index=True,
        )
    st.markdown("**Sample per supplier** (one row per supplier; up to 15 shown)")
    sps = validation.get("sample_per_supplier")
    if sps is not None and not sps.empty:
        st.dataframe(sps, **_DATAFRAME_LAYOUT)
    st.markdown("**Summary statistics (all rows)**")
    ss = validation.get("summary_stats")
    if ss is not None and not ss.empty:
        st.dataframe(ss, **_DATAFRAME_LAYOUT)
    with st.expander("Full text report"):
        st.code(validation.get("report_text", ""), language=None)

with tab4:
    st.subheader("Risk score and anomaly flag")
    st.caption(
        "Risk scores are recomputed from normalized indicators on each run; verification checks "
        "min, max, mean, distribution, and that scores vary across rows."
    )
    if risk_verify.get("n_rows", 0) > 0:
        if risk_verify.get("has_variation"):
            st.success("Risk score variation check: **PASS** (scores are not constant).")
        else:
            st.error("Risk score variation check: **FAIL** (scores are constant or flat).")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Min", f"{risk_verify.get('min', 0):.4f}")
        with m2:
            st.metric("Max", f"{risk_verify.get('max', 0):.4f}")
        with m3:
            st.metric("Mean", f"{risk_verify.get('mean', 0):.4f}")
        with m4:
            st.metric("Std / nunique", f"{risk_verify.get('std', 0):.4f} / {risk_verify.get('nunique', 0)}")
        dist = risk_verify.get("distribution")
        if dist is not None and not dist.empty:
            st.markdown("**Distribution** (histogram bins on [0, 1])")
            chart = dist.copy()
            chart["bin"] = chart["bin_low"].round(2).astype(str) + "-" + chart["bin_high"].round(2).astype(str)
            st.bar_chart(chart.set_index("bin")["count"])
        rld = risk_verify.get("risk_level_distribution") or {}
        if rld:
            total_rl = sum(rld.values()) or 1
            st.markdown(
                "**risk_level distribution** "
                "(**Low Risk** &lt; 0.3 · **Medium Risk** 0.3–0.5 · **High Risk** &gt; 0.5)"
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "risk_level": k,
                            "count": v,
                            "pct": f"{100.0 * v / total_rl:.2f}%",
                        }
                        for k, v in rld.items()
                    ]
                ),
                **_DATAFRAME_LAYOUT,
                hide_index=True,
            )
        with st.expander("Risk score verification report (text)"):
            st.code(risk_verify.get("report_text", ""), language=None)

    st.subheader("Baseline rule-based vs model (High Risk)")
    st.caption(
        "Baseline flags rows where **any** normalized rule holds: "
        f"late payment &gt; {THRESH_LATE_PAYMENT}, unpaid &gt; {THRESH_UNPAID}, "
        f"revenue volatility &gt; {THRESH_REVENUE_VOLATILITY}, "
        f"client concentration &gt; {THRESH_CLIENT_CONCENTRATION}. "
        "Model **High Risk** uses composite `risk_score` &gt; 0.5 (see risk_level bands)."
    )
    _cmp = summarize_baseline_vs_risk_level(df_anom)
    if _cmp:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Baseline high (flag=1)", _cmp["baseline_high"])
        with c2:
            st.metric("Model High Risk", _cmp["model_high"])
        with c3:
            st.metric("Overlap (both)", _cmp["overlap"])
        with c4:
            st.metric("Jaccard (overlap / union)", f"{_cmp['jaccard']:.3f}")
        st.markdown("**Disagreement breakdown** (row counts)")
        st.dataframe(
            pd.DataFrame(
                [
                    {"segment": "Baseline only (not model High)", "count": _cmp["baseline_only"]},
                    {"segment": "Model only (not baseline)", "count": _cmp["model_only"]},
                    {"segment": "Neither flagged high", "count": _cmp["neither"]},
                    {"segment": "Union (either high)", "count": _cmp["union_high"]},
                ]
            ),
            **_DATAFRAME_LAYOUT,
            hide_index=True,
        )
    else:
        st.info("Comparison unavailable (missing `baseline_risk_flag` or `risk_level`).")

    if "risk_score" in df_anom.columns:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Mean risk score (full df)", f"{df_anom['risk_score'].mean():.3f}")
        with col2:
            n_anom = (df_anom["anomaly_flag"] == -1).sum() if "anomaly_flag" in df_anom.columns else 0
            st.metric("Anomalies detected", n_anom)
        with col3:
            st.metric("Total records", len(df_anom))
        cols_show = ["risk_score", "risk_level", "baseline_risk_flag", "anomaly_flag"] + [
            c for c in INDICATOR_COLUMNS if c in df_anom.columns
        ]
        cols_show = [c for c in cols_show if c in df_anom.columns]
        display_df = df_anom[cols_show].head(300).copy()
        if "supplier_name" in df_anom.columns:
            display_df.insert(0, "supplier_name", df_anom["supplier_name"].values[:300])
        elif "supplier_number" in df_anom.columns:
            display_df.insert(0, "supplier_number", df_anom["supplier_number"].values[:300])
        st.dataframe(display_df, **_DATAFRAME_LAYOUT)
    st.caption("anomaly_flag: -1 = anomaly, 1 = normal. High risk_score and anomaly_flag=-1 indicate higher risk.")

with tab5:
    st.subheader("SHAP – top risk factors per record")
    if "shap_method" in df_anom.columns:
        st.caption(
            f"Explanation method: **{df_anom['shap_method'].iloc[0]}** "
            f"(TreeExplainer on Isolation Forest when possible; otherwise deviation-from-cohort fallback). "
            f"Top-factor diversity: **{shap_diversity.get('n_unique_tops', 0)}** distinct patterns "
            f"in **{shap_diversity.get('n_rows', 0)}** rows "
            f"({shap_diversity.get('diversity_ratio', 0):.0%} unique)."
        )
    if "top_risk_factors" in df_anom.columns:
        cols_shap = ["top_risk_factors", "risk_score", "anomaly_flag"]
        if "top_risk_factors_detail" in df_anom.columns:
            cols_shap.insert(1, "top_risk_factors_detail")
        sample = df_anom[cols_shap].head(200)
        if "invoice_number" in df_anom.columns:
            sample.insert(0, "invoice_number", df_anom["invoice_number"].values[:200])
        st.dataframe(sample, **_DATAFRAME_LAYOUT)
    shap_cols = [c for c in df_anom.columns if c.startswith("shap_")]
    if shap_cols:
        st.subheader("SHAP value columns (contribution to anomaly score)")
        st.dataframe(df_anom[shap_cols].head(200), **_DATAFRAME_LAYOUT)

with tab6:
    st.subheader("Generated insights")
    st.markdown(insights)

with tab7:
    st.subheader("Pipeline summary")
    st.markdown(f"- **Rows loaded:** {len(df_raw)}")
    st.markdown(f"- **Indicators (raw):** {', '.join(INDICATOR_COLUMNS)}")
    st.markdown(
        "- **Model features (normalized → risk score / Isolation Forest / SHAP):** "
        f"{', '.join(get_normalized_indicator_columns())}"
    )
    st.caption("dispute_ratio is not computed or used in the model pipeline.")
    st.markdown(f"- **Anomalies flagged:** {(df_anom['anomaly_flag'] == -1).sum() if 'anomaly_flag' in df_anom.columns else 'N/A'}")
    st.markdown("- **Pipeline:** Load → Preprocess → Indicators → Normalize → Risk score → Isolation Forest → SHAP → Insights")
