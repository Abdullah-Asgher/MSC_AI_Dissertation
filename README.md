# AI-Based SME Financial Risk Decision-Support System

MVP prototype for an AI-driven SME financial risk decision-support system. It loads invoice and payment data from Excel, computes financial risk indicators, normalizes them, produces a composite risk score, detects anomalies with Isolation Forest, explains results with SHAP, and generates natural language insights.

## Project Structure

```
Project/
├── src/
│   ├── data_preprocessing.py   # Load Excel, clean columns, create features
│   ├── indicators.py           # Financial risk indicator engineering
│   ├── normalization.py       # Min-max normalization
│   ├── risk_scoring.py        # Composite risk score
│   ├── risk_score_validation.py # Risk score distribution & variation checks
│   ├── anomaly_detection.py   # Isolation Forest
│   ├── explainability.py      # SHAP feature importance
│   ├── insight_generator.py   # Rule-based NL insights
│   ├── indicator_validation.py # Indicator QA: uniqueness, stats, non-constancy
│   ├── evaluation.py          # Synthetic anomaly evaluation
│   └── upload_export_report.py # Full text report after Streamlit upload
├── app/
│   └── dashboard.py           # Streamlit UI
├── requirements.txt
└── README.md
```

## Sample data

To generate a sample Excel file for testing:

```bash
python scripts/generate_sample_data.py
```

This creates `sample_invoices.xlsx` in the project root (200 rows, 12 suppliers).

## Dataset

Place your Excel file (`.xlsx`) with financial invoice and payment records. Expected columns:

- Supplier Name, Supplier Number, Supplier Type, Invoice Source, Invoice Number  
- Invoice Amount, Total Paid, Fully Paid  
- Invoice Date, Invoice Received Date, Invoice Creation Date  
- Due Date (Last), Payment Date (Last)  
- Due Date to Payment Date (Rcvd Date), Days in Dispute (on Holds)  
- Days that Interest is Due (Rcvd Date), Notional Interest Due (Rcvd Date)  
- Terms Name, Pay Band (from Received Date), Paid Within Terms (Due Date), Paid Within Terms (Rcvd Date)  
- Payment Status Flag, Check LE and BU, Business Unit  

## Setup

1. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## How to Run

### Streamlit dashboard (recommended)

From the project root:

```bash
streamlit run app/dashboard.py
```

Then open the URL shown in the terminal (usually http://localhost:8501), upload your Excel file, and use the dashboard to explore data, indicators, risk scores, anomalies, SHAP explanations, and insights.

**Auto-export:** On each new upload, the app writes a full copy-paste report to `outputs/upload_report_<your_file_stem>_<YYYYMMDD_HHMMSS>.txt` (diagnostics, validation, risk verification, SHAP diversity summary, and insights). The dashboard shows the saved file path.

### Run pipeline from Python

```python
from src.data_preprocessing import load_and_preprocess
from src.indicators import compute_indicators
from src.normalization import normalize_indicators
from src.risk_scoring import compute_risk_scores
from src.anomaly_detection import detect_anomalies
from src.explainability import compute_shap_values
from src.insight_generator import generate_insights

# Load and preprocess
df = load_and_preprocess("path/to/your_data.xlsx")

# Compute indicators (returns df with indicator columns + indicator_df summary)
df_with_indicators, indicator_df = compute_indicators(df)

# Normalize
df_norm = normalize_indicators(df_with_indicators)

# Risk score
df_scored = compute_risk_scores(df_norm)

# Anomalies
df_anomaly, model = detect_anomalies(df_scored)

# SHAP (optional, can be slow on large data)
df_explained = compute_shap_values(df_anomaly, model)

# Insights
insights = generate_insights(df_anomaly)
```

## Indicator validation

After computing indicators, you can print uniqueness, per-supplier sample, summary stats, and a non-constancy check:

```bash
python -m src.indicator_validation path/to/your_data.xlsx
```

Or call `validate_indicators(df_with_indicators, print_results=True)` from Python. Use `strict=True` to raise if any indicator is constant across all rows.

The evaluation script also runs this validation on clean data before synthetic anomalies.

### Full pipeline diagnostic (all transformations)

After indicators, normalization, risk scoring, anomalies, and SHAP:

```bash
python scripts/full_diagnostic_validation.py [path/to/your_data.xlsx]
```

Writes **`outputs/full_diagnostic_validation.txt`** and prints supplier means, uniqueness, risk/anomaly stats, explainability sample, payment-growth bounds, and model-feature constant check.

### Risk score verification

Recomputes the composite score from normalized indicators, then reports min, max, mean, median, std, histogram on [0,1], and whether scores vary across rows:

```bash
python -m src.risk_score_validation path/to/your_data.xlsx
```

Use `verify_risk_scores(df, recalculate=True, print_results=True)` in code. The Streamlit **Risk score & anomalies** tab shows the same checks. The evaluation script prints this report after scoring.

## Evaluation

To run the synthetic anomaly evaluation (creates synthetic anomalies and checks detection):

```bash
# Using your own file:
python -m src.evaluation path/to/your_data.xlsx

# Using the sample file (generate first with scripts/generate_sample_data.py):
python -m src.evaluation sample_invoices.xlsx
```

## Outputs

- **Cleaned dataset:** Standardized column names and types  
- **Indicators (per supplier, merged to each invoice):** Five metrics — late payment ratio, revenue volatility, client concentration, payment growth, unpaid ratio. These are the **only** features normalized and fed into **risk score, Isolation Forest, and SHAP** (``dispute_ratio`` is not computed or used in the model pipeline). Raw ``dispute_flag`` / days in dispute may still appear in cleaned data from the spreadsheet but are not model inputs.  
- **Risk score:** Composite 0–1 score (equal weights over the five normalized model features)  
- **Risk level:** `Low Risk` if score &lt; 0.3; `Medium Risk` if 0.3 ≤ score ≤ 0.5; `High Risk` if score &gt; 0.5 (column `risk_level`). The risk verification report prints the **distribution** of `risk_level` across all rows.  
- **Anomaly flag:** Per record from Isolation Forest on five normalized features (-1 = anomaly, 1 = normal)  
- **SHAP:** TreeExplainer on those five features (inlier background), all rows; `top_risk_factors_detail` for row-specific magnitudes. Falls back to cohort-deviation ranking if TreeExplainer fails.  
- **Insights:** Short natural language summary of risk drivers  

## Technical Stack

- Python 3.9+
- pandas, numpy, openpyxl (Excel)
- scikit-learn (Isolation Forest, preprocessing)
- SHAP (explainability)
- matplotlib, seaborn (plots)
- Streamlit (dashboard)
