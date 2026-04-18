# SME Financial Risk Decision-Support System — Technical Documentation

This document describes the **AI-Based SME Financial Risk Decision-Support** project in depth: purpose, architecture, data contracts, algorithms, UI, scripts, outputs, and how the pieces fit together. It complements `README.md` (quick start) with a full system view.

---

## 1. Purpose and scope

### 1.1 What the system does

The system ingests **Excel** files of **invoice and payment** activity (typically accounts-payable style data), then:

1. **Cleans and enriches** rows (standardized names, types, derived flags).
2. **Engineers five financial risk indicators** at **supplier** level and broadcasts them to every invoice row.
3. **Min–max normalizes** those five indicators to **[0, 1]** (global across the dataset for each feature).
4. **Computes a composite risk score** in **[0, 1]** (default: equal weights on the five normalized features).
5. **Assigns a categorical risk level** from score bands.
6. **Fits an Isolation Forest** on the five normalized features and labels each row **normal vs anomaly**.
7. **Explains** each row with **SHAP** (TreeExplainer when possible) over the **same five features**.
8. **Generates rule-based natural language insights** summarizing risk drivers.

### 1.2 What it is not

- Not a live ERP integration: **batch Excel upload** (or file path in scripts).
- Not a credit bureau or legal risk product: **prototype / dissertation-style** decision support.
- **`dispute_ratio` is not computed** and is **not** part of normalization, scoring, Isolation Forest, or SHAP. Raw **`dispute_flag`** may still exist in cleaned data from source columns but is **not** a model input.

---

## 2. High-level architecture

```mermaid
flowchart LR
  subgraph ingest [Ingest]
    XLSX[Excel .xlsx]
  end
  subgraph prep [Preprocess]
    DP[data_preprocessing]
  end
  subgraph features [Indicators]
    IND[indicators.py]
  end
  subgraph model [Model pipeline]
    NORM[normalization]
    RS[risk_scoring]
    IF[anomaly_detection]
    SHAP[explainability]
  end
  subgraph out [Outputs]
    INS[insight_generator]
    TXT[upload_export_report]
  end
  XLSX --> DP
  DP --> IND
  IND --> NORM
  NORM --> RS
  RS --> IF
  IF --> SHAP
  SHAP --> INS
  RS --> TXT
  IND --> TXT
```

**Single source of truth for “model features”:** `src/indicators.py` defines `INDICATOR_COLUMNS` and `MODEL_INDICATOR_COLUMNS` (identical lists of five names). `src/normalization.py` reads `MODEL_INDICATOR_COLUMNS` and produces `*_normalized` columns. Downstream modules use `get_normalized_indicator_columns()` so the **feature set stays aligned**.

---

## 3. Repository layout

| Path | Role |
|------|------|
| `app/dashboard.py` | Streamlit UI: upload, tabs, cached pipeline, auto-export to `outputs/`. |
| `src/data_preprocessing.py` | Load Excel, clean names, dtypes, derived columns (`days_to_pay`, flags). |
| `src/indicators.py` | Per-supplier indicators; `compute_indicators` returns wide df + per-supplier summary. |
| `src/normalization.py` | Min–max scale the five indicators; exposes normalized column names. |
| `src/risk_scoring.py` | Weighted average → `risk_score`; `categorize_risk_level` → `risk_level`. |
| `src/risk_score_validation.py` | Stats, histogram, variation check, **`risk_level` distribution**. |
| `src/anomaly_detection.py` | `IsolationForest` on normalized matrix; `anomaly_score`, `anomaly_flag`. |
| `src/explainability.py` | SHAP + `top_risk_factors` / detail columns; diversity helper for QA. |
| `src/insight_generator.py` | Markdown-style narrative from aggregates + `categorize_risk_level`. |
| `src/indicator_validation.py` | Constancy checks, stats, **late_payment** and **payment_growth** QA blocks. |
| `src/evaluation.py` | Synthetic anomalies + pipeline + simple detection metrics. |
| `src/upload_export_report.py` | Full text report builder + `save_upload_session_report`. |
| `scripts/generate_sample_data.py` | Creates `sample_invoices.xlsx`. |
| `scripts/full_diagnostic_validation.py` | CLI diagnostic → `outputs/full_diagnostic_validation.txt`. |
| `scripts/run_diagnostics_export.py` | Lightweight diagnostic export → `outputs/diagnostics_results.txt`. |
| `outputs/` | Generated reports (upload reports, diagnostics). |
| `requirements.txt` | Python dependencies (pinned ranges for numpy/pandas compatibility). |

---

## 4. End-to-end data pipeline

### 4.1 Order of operations (canonical)

1. `load_and_preprocess(file)` — Excel → cleaned `DataFrame`.
2. `compute_indicators(df)` — adds five indicator columns + `indicator_summary` (one row per supplier).
3. `normalize_indicators(df_ind)` — adds `late_payment_ratio_normalized`, … (five columns); **does not** drop raw indicators.
4. `compute_risk_scores(df_norm)` — adds `risk_score`, `risk_level`.
5. `detect_anomalies(df_scored, contamination=0.1)` — adds `anomaly_flag`, `anomaly_score`; returns fitted `IsolationForest`.
6. `compute_shap_values(df_anom, model, …)` — SHAP columns + `top_risk_factors`, etc.
7. `generate_insights(df_anom)` — single string (Markdown-friendly).

The **Streamlit** app wraps steps 1–7 in `run_pipeline` (`@st.cache_data` keyed by upload) and additionally runs `validate_indicators`, `verify_risk_scores`, `summarize_top_factor_diversity`, and `save_upload_session_report`.

### 4.2 Row vs supplier semantics

- **Grain:** One row ≈ one **invoice** (or line-level record as provided in Excel).
- **Indicators:** Almost all engineered metrics are computed **per supplier** (by `supplier_name` if present and non-null, else `supplier_number`), then **mapped back** to every row of that supplier. Exception: **`payment_growth`** varies by **invoice month** (`invoice_date` → month period) within supplier.

---

## 5. Data preprocessing (`src/data_preprocessing.py`)

### 5.1 Loading

- `load_excel`: `openpyxl` engine; accepts **path** or **file-like** (e.g. `BytesIO` from Streamlit).

### 5.2 Column cleaning

- `clean_column_names`: lower snake_case style (`_clean_column_name`).

### 5.3 Typed columns

- **Dates:** `invoice_date`, `invoice_received_date`, `invoice_creation_date`, `due_date_last`, `payment_date_last`.
- **Numeric:** `invoice_amount`, `total_paid`, `days_in_dispute`, `notional_interest_due`.
- **`fully_paid`:** coerced to boolean when present.

### 5.4 Derived features

| Column | Meaning |
|--------|---------|
| `days_to_pay` | `payment_date_last - due_date_last` in days; NaN if either date missing. |
| `unpaid_flag` | `True` when not fully paid (`fully_paid` falsey); if column missing, all `False`. |
| `late_payment_eligible` | Both due and payment dates present **and** not unpaid. |
| `late_payment_flag` | Eligible **and** `days_to_pay > 0` (paid after due). |
| `dispute_flag` | `days_in_dispute > 0` when column exists; else `False`. |

These flags support **late_payment_ratio** logic and transparency in the “Cleaned data” tab; **`dispute_flag` is not fed into the five-indicator model.**

---

## 6. Indicators (`src/indicators.py`)

### 6.1 Supplier key

`_ensure_supplier_key`: prefers **`supplier_name`** if any non-null; else **`supplier_number`**. Raises if neither usable.

### 6.2 The five indicators (raw, before normalization)

| Indicator | Definition (supplier-level unless noted) |
|-----------|-------------------------------------------|
| **late_payment_ratio** | Among **paid** rows with **both** `due_date_last` and `payment_date_last`: count where payment is **after** due (`days_to_pay > 0`) **divided by** count of **eligible** rows. Unpaid and incomplete date rows **excluded** from numerator and denominator. |
| **revenue_volatility** | Per supplier: monthly sum of `invoice_amount` by `invoice_date` month → **std / mean** of those monthly totals; 0 if &lt; 2 months or mean 0. |
| **client_concentration** | **Max** single-row `invoice_amount` for supplier **/** **sum** of `invoice_amount` for supplier (within-supplier concentration). |
| **payment_growth** | Per supplier-month: MoM change \((x_t - x_{t-1}) / \max(x_{t-1}, \varepsilon)\) with \(\varepsilon = 1.0\), clipped to **[-1, 1]**; first month 0; mapped to each invoice row by **supplier + invoice month**. |
| **unpaid_ratio** | Fraction of rows (per supplier) with **`unpaid_flag`** true. |

**Exports:** `INDICATOR_COLUMNS`, `MODEL_INDICATOR_COLUMNS` (same five names). `compute_indicators` returns `(df_with_indicators, indicator_summary)`.

---

## 7. Normalization (`src/normalization.py`)

- **Method:** Per-feature **min–max** to range **[0, 1]** (configurable `feature_range`).
- **Constant column:** If min == max for a feature, that feature’s normalized column is set to the lower bound (0).
- **API:** `normalize_indicators(df, indicator_columns=None)` defaults to **`MODEL_INDICATOR_COLUMNS`**.
- **`get_normalized_indicator_columns()`** returns  
  `[name + "_normalized" for name in MODEL_INDICATOR_COLUMNS]`.

---

## 8. Risk scoring (`src/risk_scoring.py`)

- **Score:** For each row, **weighted sum** of the five `*_normalized` columns (default **equal** weights renormalized if custom weights supplied). Result **clipped** to **[0, 1]**.
- **`risk_level`** via `categorize_risk_level(risk_score)`:

| Label | Condition |
|-------|-----------|
| **Low Risk** | `risk_score < 0.3` |
| **Medium Risk** | `0.3 ≤ risk_score ≤ 0.5` |
| **High Risk** | `risk_score > 0.5` |

---

## 9. Anomaly detection (`src/anomaly_detection.py`)

- **Algorithm:** `sklearn.ensemble.IsolationForest`.
- **Inputs:** Same five normalized columns as everywhere else (`get_normalized_indicator_columns()` filtered by presence in `df`).
- **Hyperparameter:** `contamination=0.1` by default (expected anomaly rate prior).
- **Outputs:**  
  - `anomaly_flag`: **1** normal, **-1** anomaly (sklearn convention).  
  - `anomaly_score`: `decision_function` (more negative → more anomalous).
- **Edge case:** If no feature columns exist, returns a dummy fit on zeros (avoid crash).

---

## 10. Explainability (`src/explainability.py`)

- **Goal:** Align explanations with the **Isolation Forest** input space (five dims).
- **Primary path:** `shap.TreeExplainer(model, background)` where **background** prefers **inliers** (`anomaly_flag == 1`) when enough rows exist.
- **Outputs (among others):**  
  - `shap_<indicator>` columns (aligned with normalized base names).  
  - `top_risk_factors`: comma-separated ranked feature names.  
  - `top_risk_factors_detail`: short human-readable lines.  
  - `shap_method`: e.g. `tree`, `local_deviation`, `unavailable` (if SHAP not installed).
- **Fallback:** Deviation-from-cohort (MAD-scaled) if TreeExplainer fails or all SHAP near zero.
- **`summarize_top_factor_diversity`:** QA metric: unique `top_risk_factors` strings vs rows explained.

**`FEATURE_LABELS`:** maps indicator keys to prose for detail lines (five keys; no dispute).

---

## 11. Insights (`src/insight_generator.py`)

- **Input:** Post-scoring `DataFrame` (expects normalized columns + `risk_score`; uses means for narrative).
- **Mechanism:** Aggregates indicator levels, applies **internal severity bands** on normalized dimensions, blends **mean risk score** with **peak stress** for tone, uses **`categorize_risk_level`** on **mean** `risk_score` for the **official** header line that matches the **`risk_level`** column semantics.
- **Output:** Single **Markdown-friendly** string (headers, italic lead, bullet-style paragraphs).
- **`per_supplier=True`:** Optional multi-paragraph output grouped by supplier (dashboard uses default portfolio block).

---

## 12. Validation and QA modules

### 12.1 `indicator_validation.py`

- Uniqueness, constancy, `describe`, per-supplier sample table.
- **Extra blocks:** `late_payment_ratio` supplier distribution + eligibility counts; **payment_growth** min/max/mean and in-[-1,1] check.

### 12.2 `risk_score_validation.py`

- Recompute option: `compute_risk_scores` then verify min/max/mean/median/std, histogram on [0,1], variation flag.
- **`risk_level` distribution:** counts and percentages for Low / Medium / High (same bands as scoring).
- Returns **`risk_level_distribution`** dict for UI.

---

## 13. Evaluation (`src/evaluation.py`)

- **`create_synthetic_anomalies`:** Injects delay-like `days_to_pay`, dispute-like `days_in_dispute`, unpaid `fully_paid`; marks `_synthetic_anomaly`.
- **`run_evaluation`:** Runs pipeline on corrupted data, compares `anomaly_flag` to synthetic mask, reports precision/recall/F1-style summaries (see module for exact fields).

*Note: synthetic dispute affects **raw** flags, not a `dispute_ratio` model feature.*

---

## 14. Reports and exports (`src/upload_export_report.py`)

- **`append_full_diagnostic_sections`:** Seven sections (supplier means on diagnostic subset, uniqueness, risk stats, anomaly stats, explainability sample, payment growth bounds, **final normalized feature list** + constant check).
- **`build_upload_session_report`:** Session header, model feature list line, diagnostics, pasted validation text, risk verification text, optional SHAP diversity block, insights footer.
- **`save_upload_session_report`:** Writes `outputs/upload_report_<sanitized_stem>_<YYYYMMDD_HHMMSS>.txt`.

---

## 15. Streamlit application (`app/dashboard.py`)

### 15.1 Flow

- **File uploader** required; without file, app stops after info message.
- **`run_pipeline`:** cached; reads upload bytes once per cache key.
- **Post-pipeline:** validation, risk verify, SHAP diversity; **session_state** key `uploaded.name` + `uploaded.size` ensures **one saved report per distinct upload** (avoids duplicate files on rerun).
- **Success banner:** absolute path to latest `upload_report_*.txt`.

### 15.2 Tabs (concise)

1. **Cleaned data** — preprocessed columns (no internal `_` prefix columns filtered for display).  
2. **Indicators** — per-row indicators + supplier summary table.  
3. **Validation** — PASS/FAIL constancy, tables, full text in expander.  
4. **Risk score & anomalies** — metrics, histogram, **`risk_level` distribution** table, verification expander, sample columns.  
5. **SHAP explainability** — top factors, optional SHAP value columns, diversity caption.  
6. **Insights** — rendered narrative.  
7. **Summary** — row counts, raw indicator list, **normalized model feature names**, pipeline bullet.

### 15.3 UI compatibility

- `st.dataframe` uses **`width="stretch"`** when supported, else **`use_container_width=True`**.

---

## 16. Command-line scripts

| Command | Output |
|---------|--------|
| `python scripts/generate_sample_data.py` | `sample_invoices.xlsx` at project root. |
| `python scripts/full_diagnostic_validation.py [path]` | `outputs/full_diagnostic_validation.txt` + stdout. |
| `python scripts/run_diagnostics_export.py [path]` | `outputs/diagnostics_results.txt` + stdout. |
| `python -m src.indicator_validation [path]` | Prints validation report. |
| `python -m src.risk_score_validation [path]` | Prints risk + `risk_level` distribution. |
| `python -m src.evaluation [path]` | Synthetic evaluation summary. |

---

## 17. Dependencies (`requirements.txt`)

- **Python:** 3.9+ typical (see README).
- **Core:** `numpy`, `pandas`, `openpyxl`, `scikit-learn`, `shap`, `matplotlib`, `seaborn`, `streamlit`.
- **Pinning rationale:** Avoid numpy/pandas C-extension ABI mismatches; keep SHAP-compatible numpy 2.x band.

**Run tip (Windows):** If `streamlit` is not on PATH, use  
`python -m streamlit run app/dashboard.py` from the project root (ideally inside a venv).

---

## 18. Design decisions and limitations

1. **Global min–max normalization** across all rows: simple and transparent; sensitive to **outliers** and to **train vs serve** leakage if used literally in production (here, exploratory / batch MVP).
2. **Equal weights** on five features: easy to explain; weights dict can extend behavior without code changes.
3. **Isolation Forest contamination** fixed at 0.1: may not match true anomaly rate in domain.
4. **SHAP on IF:** interpretability is **approximate**; TreeExplainer assumes tree model compatibility; fallback is not “true” SHAP.
5. **Supplier fallbacks:** Missing both supplier keys → failure in `compute_indicators`.
6. **No persistence:** No database; reports are files under `outputs/`.

---

## 19. Official model feature list (copy-paste)

**Raw indicator columns (engineered):**

1. `late_payment_ratio`  
2. `revenue_volatility`  
3. `client_concentration`  
4. `payment_growth`  
5. `unpaid_ratio`  

**Normalized columns (Isolation Forest + SHAP + risk score):**

1. `late_payment_ratio_normalized`  
2. `revenue_volatility_normalized`  
3. `client_concentration_normalized`  
4. `payment_growth_normalized`  
5. `unpaid_ratio_normalized`  

---

## 20. Glossary

| Term | Meaning |
|------|---------|
| **Eligible (late payment)** | Paid invoice with both due and payment dates (used for late ratio denominator). |
| **Contamination** | Isolation Forest prior fraction of outliers in training data. |
| **anomaly_flag** | sklearn prediction: `-1` anomaly, `1` inlier. |
| **indicator_summary** | One row per supplier with the five scalar indicators (payment_growth summarized as mean abs MoM across months). |

---

## 21. Document history

- **Authoring:** Generated as project-wide technical documentation to support dissertation / handover use.  
- **Companion:** Use `README.md` for installation and shortest path to run the dashboard.
