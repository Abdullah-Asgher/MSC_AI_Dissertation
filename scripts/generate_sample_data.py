"""
Generate SME invoice Excel datasets with optional controlled high-risk suppliers.

Base: realistic mix of on-time / early / late / partial payments across suppliers.
High-risk (~10–15% of suppliers): elevated unpaid share, systematic late payment,
month-to-month amount volatility, and one dominant invoice per high-risk supplier.

Run from project root:
  python scripts/generate_sample_data.py

Writes:
  - balanced_high_risk_sme_dataset.xlsx (primary output)
  - sample_invoices.xlsx (same content; keeps README / scripts compatible)
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BALANCED = PROJECT_ROOT / "balanced_high_risk_sme_dataset.xlsx"
OUTPUT_LEGACY = PROJECT_ROOT / "sample_invoices.xlsx"

N_ROWS = 200
N_SUPPLIERS = 12


def _n_high_risk_suppliers(n_suppliers: int) -> int:
    """Target ~12.5% of suppliers, clamped to [1, n_suppliers - 1] when possible."""
    if n_suppliers <= 2:
        return 1
    raw = int(round(n_suppliers * 0.125))
    return max(1, min(n_suppliers - 1, raw))


def _build_base_rows(
    n_rows: int,
    supplier_names: list[str],
    supplier_numbers: list[str],
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> list[dict]:
    n_sup = len(supplier_names)
    rows: list[dict] = []
    for i in range(n_rows):
        sup_idx = int(rng.integers(0, n_sup))
        inv_date = pd.Timestamp(rng.choice(dates))
        due_days = int(rng.integers(15, 61))
        due_date = inv_date + pd.Timedelta(days=due_days)
        paid_late = rng.random() < 0.25
        pay_days_after_due = int(rng.integers(0, 46)) if paid_late else -int(rng.integers(0, 11))
        payment_date = due_date + pd.Timedelta(days=pay_days_after_due)
        amount = float(np.round(rng.uniform(500, 50000), 2))
        fully_paid = rng.random() < 0.85
        total_paid = (
            amount
            if fully_paid
            else float(np.round(amount * rng.uniform(0.3, 0.9), 2))
        )
        days_dispute = int(rng.integers(0, 21)) if rng.random() < 0.15 else 0
        dpd = (payment_date - due_date).days
        rows.append(
            {
                "Supplier Name": supplier_names[sup_idx],
                "Supplier Number": supplier_numbers[sup_idx],
                "Supplier Type": rng.choice(["Vendor", "Contractor", "Services"]),
                "Invoice Source": "ERP",
                "Invoice Number": f"INV-{2023000 + i}",
                "Invoice Amount": amount,
                "Total Paid": total_paid,
                "Fully Paid": fully_paid,
                "Invoice Date": inv_date,
                "Invoice Received Date": inv_date + pd.Timedelta(days=int(rng.integers(0, 6))),
                "Invoice Creation Date": inv_date - pd.Timedelta(days=int(rng.integers(0, 4))),
                "Due Date (Last)": due_date,
                "Payment Date (Last)": payment_date,
                "Due Date to Payment Date (Rcvd Date)": dpd,
                "Days in Dispute (on Holds)": days_dispute,
                "Days that Interest is Due (Rcvd Date)": max(0, dpd),
                "Notional Interest Due (Rcvd Date)": float(
                    np.round(max(0, dpd) * amount * 0.0001, 2)
                ),
                "Terms Name": "Net 30",
                "Pay Band (from Received Date)": "Late" if paid_late else "On time",
                "Paid Within Terms (Due Date)": not paid_late,
                "Paid Within Terms (Rcvd Date)": not paid_late,
                "Payment Status Flag": "Paid" if fully_paid else "Partial",
                "Check LE and BU": "OK",
                "Business Unit": rng.choice(["BU-A", "BU-B", "BU-C"]),
            }
        )
    return rows


def _sync_payment_derived(row: dict) -> None:
    """Keep payment vs due derived columns consistent (schema-safe)."""
    due = pd.to_datetime(row["Due Date (Last)"])
    pay = pd.to_datetime(row["Payment Date (Last)"])
    dpd = int((pay - due).days)
    row["Due Date to Payment Date (Rcvd Date)"] = dpd
    amt = float(row["Invoice Amount"])
    row["Days that Interest is Due (Rcvd Date)"] = max(0, dpd)
    row["Notional Interest Due (Rcvd Date)"] = float(
        np.round(max(0, dpd) * amt * 0.0001, 2)
    )
    late_vs_due = dpd > 0
    row["Pay Band (from Received Date)"] = "Late" if late_vs_due else "On time"
    row["Paid Within Terms (Due Date)"] = not late_vs_due
    row["Paid Within Terms (Rcvd Date)"] = not late_vs_due


def _apply_high_risk_supplier_block(
    df: pd.DataFrame,
    supplier_name: str,
    rng: np.random.Generator,
) -> None:
    """Apply all high-risk transformations to rows of one supplier (in-place)."""
    mask = df["Supplier Name"] == supplier_name
    idx = df.index[mask]
    if len(idx) == 0:
        return

    # --- 1) Unpaid: 40–70% of this supplier's invoices ---
    unpaid_frac = float(rng.uniform(0.40, 0.70))
    n_unpaid = max(1, int(math.ceil(len(idx) * unpaid_frac)))
    unpaid_pick = rng.choice(idx.to_numpy(), size=min(n_unpaid, len(idx)), replace=False)
    for r in unpaid_pick:
        amt = float(df.at[r, "Invoice Amount"])
        df.at[r, "Fully Paid"] = False
        df.at[r, "Total Paid"] = float(np.round(amt * rng.uniform(0.05, 0.45), 2))
        df.at[r, "Payment Status Flag"] = "Partial"

    # --- 2) Late payment: payment_date = due + [10, 30] days for all rows of supplier ---
    late_days = rng.integers(10, 31, size=len(idx))
    for j, r in enumerate(idx):
        due = pd.to_datetime(df.at[r, "Due Date (Last)"])
        df.at[r, "Payment Date (Last)"] = due + pd.Timedelta(days=int(late_days[j]))
        row = df.loc[r].to_dict()
        _sync_payment_derived(row)
        for k, v in row.items():
            df.at[r, k] = v

    # --- 3) Revenue instability: scale invoice_amount (and paid amounts) by random month multipliers ---
    sub = df.loc[idx].copy()
    sub["_ym"] = pd.to_datetime(sub["Invoice Date"]).dt.to_period("M")
    mults = {p: float(rng.uniform(0.55, 1.48)) for p in sub["_ym"].unique()}
    for r in idx:
        ym = pd.to_datetime(df.at[r, "Invoice Date"]).to_period("M")
        m = mults.get(ym, 1.0)
        old_amt = float(df.at[r, "Invoice Amount"])
        new_amt = float(np.round(max(100.0, old_amt * m), 2))
        df.at[r, "Invoice Amount"] = new_amt
        if bool(df.at[r, "Fully Paid"]):
            df.at[r, "Total Paid"] = new_amt
        else:
            tp = float(df.at[r, "Total Paid"])
            df.at[r, "Total Paid"] = float(np.round(min(tp, new_amt * 0.95), 2))
        row = df.loc[r].to_dict()
        _sync_payment_derived(row)
        for k, v in row.items():
            df.at[r, k] = v

    # --- 4) Extreme client concentration: one invoice dominates ---
    idx_arr = idx.to_numpy()
    spike_row = int(rng.choice(idx_arr))
    others = df.loc[idx, "Invoice Amount"].astype(float)
    median_rest = float(
        np.median(df.loc[[i for i in idx if i != spike_row], "Invoice Amount"].astype(float))
    )
    if median_rest <= 0:
        median_rest = 5000.0
    spike_mult = float(rng.uniform(8.0, 14.0))
    new_spike = float(np.round(median_rest * spike_mult, 2))
    df.at[spike_row, "Invoice Amount"] = new_spike
    if bool(df.at[spike_row, "Fully Paid"]):
        df.at[spike_row, "Total Paid"] = new_spike
    else:
        df.at[spike_row, "Total Paid"] = float(
            np.round(min(float(df.at[spike_row, "Total Paid"]), new_spike * 0.85), 2)
        )
    row = df.loc[spike_row].to_dict()
    _sync_payment_derived(row)
    for k, v in row.items():
        df.at[spike_row, k] = v


def generate_dataset(
    n_rows: int = N_ROWS,
    n_suppliers: int = N_SUPPLIERS,
    base_seed: int = 42,
    hr_seed: int = 2025,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Build full dataframe and return (df, high_risk_supplier_names).
    """
    rng_base = np.random.default_rng(base_seed)
    rng_hr = np.random.default_rng(hr_seed)

    dates = pd.date_range("2023-01-01", "2024-06-30", freq="D")
    supplier_names = [f"Supplier_{i}" for i in range(1, n_suppliers + 1)]
    supplier_numbers = [f"SUP{i:04d}" for i in range(1, n_suppliers + 1)]

    rows = _build_base_rows(n_rows, supplier_names, supplier_numbers, dates, rng_base)
    df = pd.DataFrame(rows)

    n_hr = _n_high_risk_suppliers(n_suppliers)
    hr_suppliers = list(
        rng_hr.choice(np.array(supplier_names), size=n_hr, replace=False)
    )

    for s in hr_suppliers:
        _apply_high_risk_supplier_block(df, s, rng_hr)

    # Ensure Excel-friendly dtypes (only real calendar columns — not flags like "Paid Within Terms (Due Date)")
    _date_cols = [
        "Invoice Date",
        "Invoice Received Date",
        "Invoice Creation Date",
        "Due Date (Last)",
        "Payment Date (Last)",
    ]
    for col in _date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")

    return df, hr_suppliers


def main() -> None:
    df, hr_list = generate_dataset()
    hr_pct = 100.0 * len(hr_list) / N_SUPPLIERS
    OUTPUT_BALANCED.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(OUTPUT_BALANCED, index=False, engine="openpyxl")
    df.to_excel(OUTPUT_LEGACY, index=False, engine="openpyxl")
    print(f"Wrote {OUTPUT_BALANCED} ({len(df)} rows).")
    print(f"Wrote {OUTPUT_LEGACY} (same content for compatibility).")
    print(
        f"High-risk suppliers ({len(hr_list)} of {N_SUPPLIERS}, ~{hr_pct:.1f}%): {', '.join(hr_list)}"
    )


if __name__ == "__main__":
    main()
