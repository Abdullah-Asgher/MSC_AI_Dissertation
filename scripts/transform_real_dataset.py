"""
Transform a real SME invoice Excel file into an evaluation dataset with controlled
supplier-level payment behaviours, without adding synthetic rows or renaming columns.

Usage (from project root):
  python scripts/transform_real_dataset.py path/to/your_real_data.xlsx

Output (project root):
  real_balanced_high_risk_dataset.xlsx

The original file is never modified.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_NAME = "real_balanced_high_risk_dataset.xlsx"


def _clean_column_name(name: str) -> str:
    """Match src/data_preprocessing.py logic for resolving headers."""
    if not isinstance(name, str):
        name = str(name)
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^\w]", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unnamed"


def _norm_map(df: pd.DataFrame) -> Dict[str, str]:
    return {_clean_column_name(c): c for c in df.columns}


def _pick(norm_map: Dict[str, str], *candidates: str) -> Optional[str]:
    for cand in candidates:
        k = _clean_column_name(cand)
        if k in norm_map:
            return norm_map[k]
    return None


def _pick_supplier_key(df: pd.DataFrame, norm_map: Dict[str, str]) -> str:
    """Prefer supplier_name if present and has any non-null; else supplier_number."""
    name_col = _pick(norm_map, "supplier_name", "Supplier Name")
    num_col = _pick(norm_map, "supplier_number", "Supplier Number")
    if name_col is not None and df[name_col].notna().any():
        return name_col
    if num_col is not None:
        return num_col
    raise ValueError(
        "Could not find supplier column. Expected something like 'Supplier Name' or 'supplier_name'."
    )


@dataclass
class ColumnMap:
    supplier: str
    due: str
    pay: str
    invoice_date: Optional[str]
    invoice_amount: str
    fully_paid: Optional[str]
    total_paid: Optional[str]
    payment_status: Optional[str]
    dpd: Optional[str]
    days_interest: Optional[str]
    notional_interest: Optional[str]
    pay_band: Optional[str]
    paid_within_due: Optional[str]
    paid_within_rcvd: Optional[str]


def _discover_optional(norm_map: Dict[str, str]) -> Dict[str, Optional[str]]:
    """Map logical keys to original column names when present."""
    out: Dict[str, Optional[str]] = {}

    def first_match(norm_substrings: Tuple[str, ...]) -> Optional[str]:
        for nk, orig in norm_map.items():
            if all(sub in nk for sub in norm_substrings):
                return orig
        return None

    # Typical cleaned names from README-style headers
    out["dpd"] = _pick(
        norm_map,
        "due_date_to_payment_date_rcvd_date",
        "Due Date to Payment Date (Rcvd Date)",
    ) or first_match(("due", "payment", "rcvd"))

    out["days_interest"] = _pick(
        norm_map,
        "days_that_interest_is_due_rcvd_date",
        "Days that Interest is Due (Rcvd Date)",
    ) or first_match(("interest", "due", "rcvd"))

    out["notional_interest"] = _pick(
        norm_map,
        "notional_interest_due_rcvd_date",
        "Notional Interest Due (Rcvd Date)",
    ) or first_match(("notional", "interest", "rcvd"))

    out["pay_band"] = _pick(
        norm_map,
        "pay_band_from_received_date",
        "Pay Band (from Received Date)",
    ) or first_match(("pay_band", "received"))

    out["paid_within_due"] = _pick(
        norm_map,
        "paid_within_terms_due_date",
        "Paid Within Terms (Due Date)",
    ) or first_match(("paid_within", "due_date"))

    out["paid_within_rcvd"] = _pick(
        norm_map,
        "paid_within_terms_rcvd_date",
        "Paid Within Terms (Rcvd Date)",
    ) or first_match(("paid_within", "rcvd"))

    return out


def build_column_map(df: pd.DataFrame) -> ColumnMap:
    nm = _norm_map(df)
    supplier = _pick_supplier_key(df, nm)
    due = _pick(nm, "due_date_last", "Due Date (Last)")
    pay = _pick(nm, "payment_date_last", "Payment Date (Last)")
    if due is None or pay is None:
        raise ValueError(
            "Could not find due date and/or payment date columns "
            "(expected e.g. 'Due Date (Last)' / 'due_date_last' and "
            "'Payment Date (Last)' / 'payment_date_last')."
        )
    amount = _pick(nm, "invoice_amount", "Invoice Amount")
    if amount is None:
        raise ValueError("Could not find invoice amount column (e.g. 'Invoice Amount').")

    inv_date = _pick(nm, "invoice_date", "Invoice Date")
    fully = _pick(nm, "fully_paid", "Fully Paid")
    total = _pick(nm, "total_paid", "Total Paid")
    pstat = _pick(nm, "payment_status_flag", "Payment Status Flag")
    opt = _discover_optional(nm)
    return ColumnMap(
        supplier=supplier,
        due=due,
        pay=pay,
        invoice_date=inv_date,
        invoice_amount=amount,
        fully_paid=fully,
        total_paid=total,
        payment_status=pstat,
        dpd=opt.get("dpd"),
        days_interest=opt.get("days_interest"),
        notional_interest=opt.get("notional_interest"),
        pay_band=opt.get("pay_band"),
        paid_within_due=opt.get("paid_within_due"),
        paid_within_rcvd=opt.get("paid_within_rcvd"),
    )


def _to_bool_series(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.map(
        lambda x: x
        if isinstance(x, bool)
        else (str(x).strip().lower() in ("true", "1", "yes", "y") if pd.notna(x) else False)
    )


def recompute_payment_dependents(df: pd.DataFrame, r: Any, cm: ColumnMap) -> None:
    """Align derived columns with due / payment / amount for one row (in-place)."""
    due = pd.to_datetime(df.at[r, cm.due], errors="coerce")
    pay = pd.to_datetime(df.at[r, cm.pay], errors="coerce")
    if pd.isna(due) or pd.isna(pay):
        return
    dpd = int((pay - due).days)
    amt = float(pd.to_numeric(df.at[r, cm.invoice_amount], errors="coerce") or 0.0)

    if cm.dpd and cm.dpd in df.columns:
        df.at[r, cm.dpd] = dpd
    if cm.days_interest and cm.days_interest in df.columns:
        df.at[r, cm.days_interest] = max(0, dpd)
    if cm.notional_interest and cm.notional_interest in df.columns:
        df.at[r, cm.notional_interest] = float(np.round(max(0, dpd) * amt * 0.0001, 2))

    late_vs_due = dpd > 0
    if cm.pay_band and cm.pay_band in df.columns:
        df.at[r, cm.pay_band] = "Late" if late_vs_due else "On time"
    if cm.paid_within_due and cm.paid_within_due in df.columns:
        df.at[r, cm.paid_within_due] = not late_vs_due
    if cm.paid_within_rcvd and cm.paid_within_rcvd in df.columns:
        df.at[r, cm.paid_within_rcvd] = not late_vs_due


def _reconcile_paid_amounts(df: pd.DataFrame, r: Any, cm: ColumnMap) -> None:
    """After amount/payment edits, keep total_paid / flags coherent when columns exist."""
    amt = float(pd.to_numeric(df.at[r, cm.invoice_amount], errors="coerce") or 0.0)
    if cm.fully_paid and cm.fully_paid in df.columns:
        fp = bool(_to_bool_series(pd.Series([df.at[r, cm.fully_paid]])).iloc[0])
    else:
        fp = True
    if cm.total_paid and cm.total_paid in df.columns:
        tp = float(pd.to_numeric(df.at[r, cm.total_paid], errors="coerce") or 0.0)
        if fp:
            df.at[r, cm.total_paid] = float(np.round(amt, 2))
        else:
            df.at[r, cm.total_paid] = float(np.round(min(tp, amt * 0.95), 2))
    if cm.payment_status and cm.payment_status in df.columns:
        df.at[r, cm.payment_status] = "Paid" if fp else "Partial"


def _payment_offset_mixed(rng: np.random.Generator) -> int:
    """pay - due in days for mixed suppliers (early, on-time, or late per draw)."""
    u = rng.random()
    if u < 0.33:
        return -int(rng.integers(1, 11))
    if u < 0.66:
        return 0
    return int(rng.integers(1, 16))


def _set_payment_from_due(df: pd.DataFrame, idx: List[Any], cm: ColumnMap, mode: str, rng: np.random.Generator) -> None:
    """Set payment dates from due for non-mixed, non-high_risk modes (supplier-homogeneous)."""
    for r in idx:
        due = pd.to_datetime(df.at[r, cm.due], errors="coerce")
        if pd.isna(due):
            continue
        if mode == "early":
            off = -int(rng.integers(1, 11))
        elif mode == "on_time":
            off = 0
        elif mode == "late":
            off = int(rng.integers(1, 16))
        elif mode == "mostly_late":
            off = int(rng.integers(1, 16)) if rng.random() < 0.85 else 0
        else:
            raise ValueError(f"_set_payment_from_due: unsupported mode {mode!r}")
        df.at[r, cm.pay] = due + pd.Timedelta(days=off)
        recompute_payment_dependents(df, r, cm)
        _reconcile_paid_amounts(df, r, cm)


def _apply_high_risk_supplier(
    df: pd.DataFrame,
    idx: List[Any],
    cm: ColumnMap,
    rng: np.random.Generator,
) -> None:
    """High-risk: unpaid share, late pay, monthly amount volatility, one dominant invoice."""
    if not idx:
        return

    # 1) Unpaid 40–70% if schema supports it
    if cm.fully_paid and cm.fully_paid in df.columns:
        unpaid_frac = float(rng.uniform(0.40, 0.70))
        n_unpaid = max(1, int(math.ceil(len(idx) * unpaid_frac)))
        pick = rng.choice(np.array(idx), size=min(n_unpaid, len(idx)), replace=False)
        for r in pick:
            amt = float(pd.to_numeric(df.at[r, cm.invoice_amount], errors="coerce") or 0.0)
            df.at[r, cm.fully_paid] = False
            if cm.total_paid and cm.total_paid in df.columns:
                df.at[r, cm.total_paid] = float(np.round(amt * rng.uniform(0.05, 0.45), 2))
            if cm.payment_status and cm.payment_status in df.columns:
                df.at[r, cm.payment_status] = "Partial"

    # 2) Payment 10–30 days after due (all rows)
    late_days = rng.integers(10, 31, size=len(idx))
    for j, r in enumerate(idx):
        due = pd.to_datetime(df.at[r, cm.due], errors="coerce")
        if pd.isna(due):
            continue
        df.at[r, cm.pay] = due + pd.Timedelta(days=int(late_days[j]))
        recompute_payment_dependents(df, r, cm)
        _reconcile_paid_amounts(df, r, cm)

    # 3) Invoice amount volatility by month (needs invoice_date)
    if cm.invoice_date and cm.invoice_date in df.columns:
        periods: Set[Any] = set()
        for r in idx:
            idt = pd.to_datetime(df.at[r, cm.invoice_date], errors="coerce")
            if pd.notna(idt):
                periods.add(idt.to_period("M"))
        mults = {p: float(rng.uniform(0.55, 1.48)) for p in periods}
        for r in idx:
            idt = pd.to_datetime(df.at[r, cm.invoice_date], errors="coerce")
            if pd.isna(idt):
                continue
            ym = idt.to_period("M")
            m = mults.get(ym, 1.0)
            old_amt = float(pd.to_numeric(df.at[r, cm.invoice_amount], errors="coerce") or 0.0)
            new_amt = float(np.round(max(100.0, old_amt * m), 2))
            df.at[r, cm.invoice_amount] = new_amt
            if cm.fully_paid and cm.fully_paid in df.columns and bool(
                _to_bool_series(pd.Series([df.at[r, cm.fully_paid]])).iloc[0]
            ):
                if cm.total_paid and cm.total_paid in df.columns:
                    df.at[r, cm.total_paid] = new_amt
            elif cm.total_paid and cm.total_paid in df.columns:
                tp = float(pd.to_numeric(df.at[r, cm.total_paid], errors="coerce") or 0.0)
                df.at[r, cm.total_paid] = float(np.round(min(tp, new_amt * 0.95), 2))
            recompute_payment_dependents(df, r, cm)

    # 4) Strong client concentration: spike one invoice
    idx_arr = np.array(idx)
    spike_r = int(rng.choice(idx_arr))
    others = [i for i in idx if i != spike_r]
    if not others:
        return
    med = float(
        np.median(pd.to_numeric(df.loc[others, cm.invoice_amount], errors="coerce").fillna(0))
    )
    if med <= 0:
        med = 5000.0
    new_spike = float(np.round(med * float(rng.uniform(8.0, 14.0)), 2))
    df.at[spike_r, cm.invoice_amount] = new_spike
    if cm.fully_paid and cm.fully_paid in df.columns and bool(
        _to_bool_series(pd.Series([df.at[spike_r, cm.fully_paid]])).iloc[0]
    ):
        if cm.total_paid and cm.total_paid in df.columns:
            df.at[spike_r, cm.total_paid] = new_spike
    elif cm.total_paid and cm.total_paid in df.columns:
        tp = float(pd.to_numeric(df.at[spike_r, cm.total_paid], errors="coerce") or 0.0)
        df.at[spike_r, cm.total_paid] = float(np.round(min(tp, new_spike * 0.85), 2))
    recompute_payment_dependents(df, spike_r, cm)


def _n_high_risk(n_suppliers: int) -> int:
    if n_suppliers <= 2:
        return 1
    return max(1, min(n_suppliers - 1, int(round(n_suppliers * 0.125))))


def assign_supplier_modes(
    suppliers: List[Any],
    rng: np.random.Generator,
) -> Tuple[Set[Any], Dict[Any, str]]:
    """
    Return (high_risk_supplier_set, supplier -> mode).
    Modes: high_risk, mostly_late, late, early, on_time, mixed (assigned in a fixed cycle
    to remaining suppliers after a random shuffle).
    """
    suppliers = list(suppliers)
    rng.shuffle(suppliers)
    n_hr = _n_high_risk(len(suppliers))
    hr = set(suppliers[:n_hr])
    rest = suppliers[n_hr:]
    cycle = ["mostly_late", "early", "on_time", "mixed", "late"]
    out: Dict[Any, str] = {}
    for s in hr:
        out[s] = "high_risk"
    for i, s in enumerate(rest):
        out[s] = cycle[i % len(cycle)]
    return hr, out


def transform_dataframe(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Return transformed copy and summary metadata."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    cm = build_column_map(out)

    suppliers = out[cm.supplier].dropna().unique().tolist()
    n_sup = len(suppliers)
    hr_set, mode_map = assign_supplier_modes(suppliers, rng)

    counts = {
        "early": 0,
        "on_time": 0,
        "mostly_late": 0,
        "late": 0,
        "mixed": 0,
        "high_risk": 0,
    }
    for s in suppliers:
        counts[mode_map[s]] += 1

    for s in suppliers:
        idx = out.index[out[cm.supplier] == s].tolist()
        mode = mode_map[s]
        if mode == "high_risk":
            _apply_high_risk_supplier(out, idx, cm, rng)
        elif mode == "mixed":
            for r in idx:
                due = pd.to_datetime(out.at[r, cm.due], errors="coerce")
                if pd.isna(due):
                    continue
                off = _payment_offset_mixed(rng)
                out.at[r, cm.pay] = due + pd.Timedelta(days=off)
                recompute_payment_dependents(out, r, cm)
                _reconcile_paid_amounts(out, r, cm)
        else:
            _set_payment_from_due(out, idx, cm, mode, rng)

    meta = {
        "n_suppliers": n_sup,
        "n_high_risk": len(hr_set),
        "counts": counts,
        "high_risk_suppliers": list(hr_set),
    }
    return out, meta


def main(argv: Optional[List[str]] = None) -> int:
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) < 1:
        print("Usage: python scripts/transform_real_dataset.py <path_to_real_dataset.xlsx>")
        return 1
    input_path = Path(argv[0])
    if not input_path.is_file():
        print(f"Error: file not found: {input_path}")
        return 1

    df = pd.read_excel(input_path, engine="openpyxl")
    transformed, meta = transform_dataframe(df, seed=42)

    out_path = PROJECT_ROOT / OUTPUT_NAME
    transformed.to_excel(out_path, index=False, engine="openpyxl")

    c = meta["counts"]
    print("--- transform_real_dataset.py summary ---")
    print(f"  Input file:           {input_path.resolve()}")
    print(f"  Output file:          {out_path.resolve()}")
    print(f"  Rows (unchanged):     {len(transformed)}")
    print(f"  Columns (unchanged):  {len(transformed.columns)}")
    print(f"  Number of suppliers: {meta['n_suppliers']}")
    print(f"  High-risk suppliers:  {meta['n_high_risk']}")
    print("  Supplier behaviour counts:")
    print(f"    mostly_late: {c['mostly_late']}")
    print(f"    late:        {c['late']}")
    print(f"    early:       {c['early']}")
    print(f"    on_time:     {c['on_time']}")
    print(f"    mixed:       {c['mixed']}")
    print(f"    high_risk:   {c['high_risk']}")
    print(f"  High-risk supplier ids: {meta['high_risk_suppliers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
