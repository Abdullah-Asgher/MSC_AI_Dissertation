"""
Rule-based natural language insights for SME financial risk.

States the official **risk level** (Low / Medium / High Risk) from mean risk score,
adds a lead line naming top contributing factors in plain English with severity-based
phrasing, then expands with detailed severity-tier sentences and a closing synthesis.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

from .risk_scoring import (
    RISK_LEVEL_HIGH,
    RISK_LEVEL_LOW,
    RISK_LEVEL_MEDIUM,
    categorize_risk_level,
)

# Normalized indicator scale (0–1): band edges for per-dimension severity
SEVERITY_LOW_MAX = 0.35
SEVERITY_MEDIUM_MAX = 0.65

# Minimum normalized level to mention a dimension in the narrative (avoid noise)
MENTION_THRESHOLD = 0.28

# Narrative "overall tone" still uses blended score bands (below)
RISK_LEVEL_LOW_MAX = 0.32
RISK_LEVEL_MEDIUM_MAX = 0.58

# Align with MODEL_INDICATOR_COLUMNS / normalized features used in risk score & SHAP
INDICATOR_KEYS = [
    "late_payment_ratio",
    "revenue_volatility",
    "client_concentration",
    "payment_growth",
    "unpaid_ratio",
]

NORM_SUFFIX = "_normalized"

# (internal_key, display name for prose)
FACTOR_META: Dict[str, Tuple[str, str]] = {
    "late_payment_ratio": ("late payments", "Late payment ratio"),
    "revenue_volatility": ("revenue volatility", "Spend / revenue volatility"),
    "client_concentration": ("invoice concentration", "Within-supplier invoice concentration"),
    "payment_growth": ("payment growth swings", "Month-over-month payment growth"),
    "unpaid_ratio": ("unpaid invoices", "Unpaid invoice ratio"),
}

# Short phrases for the lead sentence (vary by indicator severity; plain English)
FACTOR_LEAD_PHRASES: Dict[str, Dict[str, str]] = {
    "late_payment_ratio": {
        "low": "limited late-payment pressure",
        "medium": "notable payment delays",
        "high": "increasing payment delays",
    },
    "revenue_volatility": {
        "low": "stable month-to-month spend patterns",
        "medium": "uneven month-to-month spend",
        "high": "pronounced spend volatility",
    },
    "client_concentration": {
        "low": "supplier spend spread across many invoices",
        "medium": "meaningful concentration on a few large invoices",
        "high": "strong dependency on a few key supplier relationships",
    },
    "payment_growth": {
        "low": "steady payment-volume patterns",
        "medium": "noticeable swings in payment volumes",
        "high": "sharp month-to-month shifts in payment volumes",
    },
    "unpaid_ratio": {
        "low": "few unpaid balances",
        "medium": "a growing share of unpaid invoices",
        "high": "a heavy unpaid-invoice burden",
    },
}


def _norm_col(key: str) -> str:
    return key + NORM_SUFFIX


def _get_indicator_series(df: pd.DataFrame, key: str) -> Optional[pd.Series]:
    nc = _norm_col(key)
    if nc in df.columns:
        return pd.to_numeric(df[nc], errors="coerce")
    if key in df.columns:
        return pd.to_numeric(df[key], errors="coerce")
    return None


def _dimension_severity(val: float) -> str:
    """Per-dimension severity from a 0–1 normalized (or comparable) level."""
    if val < SEVERITY_LOW_MAX:
        return "low"
    if val < SEVERITY_MEDIUM_MAX:
        return "medium"
    return "high"


def _overall_risk_level(score: float) -> str:
    """Portfolio-level bucket from a 0–1 blended score (composite + indicator stress)."""
    if score < RISK_LEVEL_LOW_MAX:
        return "low"
    if score < RISK_LEVEL_MEDIUM_MAX:
        return "medium"
    return "high"


def _blended_risk_score(risk_score_mean: float, states: List[Tuple[str, float, str]]) -> float:
    """Combine mean composite score with peak indicator stress so narrative matches multi-factor risk."""
    peak = max((v for _k, v, _s in states), default=0.0)
    return 0.55 * risk_score_mean + 0.45 * peak


def _templates_for_factor(key: str) -> Dict[str, str]:
    """
    Short clause templates by severity (inserted into combined sentences).
    Keys: low, medium, high
    """
    short, _long = FACTOR_META.get(key, (key.replace("_", " "), key))

    # Language varies by severity: mild → moderate → strong
    return {
        "late_payment_ratio": {
            "low": f"{short.capitalize()} are relatively contained",
            "medium": f"{short.capitalize()} are moderately elevated, which can strain working capital",
            "high": f"{short.capitalize()} are substantially elevated, indicating acute cash-flow pressure",
        },
        "revenue_volatility": {
            "low": f"month-to-month variability in spend is modest",
            "medium": f"spend shows notable month-to-month variability, complicating forecasting",
            "high": f"spend volatility is pronounced, making liquidity planning difficult",
        },
        "client_concentration": {
            "low": f"large single invoices are a limited share of supplier spend",
            "medium": f"spend is moderately concentrated on a few large invoices within supplier relationships",
            "high": f"spend is heavily concentrated on a few large invoices, amplifying exposure to delays or disputes",
        },
        "payment_growth": {
            "low": f"month-over-month payment volume changes are mild",
            "medium": f"payment volumes swing noticeably month to month and merit monitoring",
            "high": f"payment volumes are shifting sharply month to month, signalling instability",
        },
        "unpaid_ratio": {
            "low": f"unpaid balances are limited",
            "medium": f"a notable portion of invoices remain unpaid, suggesting collection or liquidity drag",
            "high": f"unpaid invoices are widespread, raising serious collection and liquidity concerns",
        },
    }[key]


def _collect_factor_states(agg: Dict[str, float]) -> List[Tuple[str, float, str]]:
    """List of (key, value, severity) for indicators above mention threshold, sorted by value desc."""
    rows: List[Tuple[str, float, str]] = []
    for key in INDICATOR_KEYS:
        val = float(agg.get(key, 0.0))
        if val >= MENTION_THRESHOLD:
            rows.append((key, val, _dimension_severity(val)))
    rows.sort(key=lambda x: -x[1])
    return rows


def _mean_risk_score(df: pd.DataFrame) -> Optional[float]:
    if "risk_score" not in df.columns:
        return None
    s = pd.to_numeric(df["risk_score"], errors="coerce").dropna()
    if s.empty:
        return None
    return float(s.mean())


def _fallback_score_from_agg(agg: Dict[str, float]) -> float:
    """If risk_score missing, approximate level from mean of available normalized means."""
    vals = [float(agg.get(k, 0.0)) for k in INDICATOR_KEYS]
    return float(np.mean(vals)) if vals else 0.0


def _opening_severity_phrase(level: str) -> str:
    return {
        "low": "The current profile appears broadly stable",
        "medium": "Several risk dimensions merit attention",
        "high": "Multiple risk signals are elevated and should be prioritised",
    }[level]


def _synthesis_sentence(states: List[Tuple[str, float, str]], overall: str) -> str:
    """One closing sentence tying factors together."""
    highs = [k for k, _v, sev in states if sev == "high"]
    meds = [k for k, _v, sev in states if sev == "medium"]
    if overall == "high" and highs:
        return (
            "Taken together, the strongest pressures sit in "
            + _english_list([FACTOR_META[k][1] for k in highs[:3]])
            + "; addressing these areas first would most reduce financial exposure."
        )
    if overall in ("high", "medium") and (highs or meds):
        return (
            "In combination, these factors suggest tightening controls on payments "
            "and collections would materially improve resilience."
        )
    return (
        "On balance, the dataset does not show a concentrated crisis pattern, "
        "but routine monitoring of payment behaviour remains advisable."
    )


def _portfolio_risk_category(mean_risk_score: Optional[float]) -> str:
    """Official risk band from mean composite score (matches column ``risk_level``)."""
    if mean_risk_score is None:
        return RISK_LEVEL_MEDIUM
    return str(categorize_risk_level(pd.Series([mean_risk_score])).iloc[0])


def _lead_sentence(risk_category: str, states: List[Tuple[str, float, str]]) -> str:
    """
    One-line summary: risk band + top contributing factors (severity-aware phrasing).
    """
    if not states:
        if risk_category == RISK_LEVEL_HIGH:
            return (
                "High risk is indicated by the mean composite score; "
                "normalized indicator signals are comparatively muted in this slice."
            )
        if risk_category == RISK_LEVEL_MEDIUM:
            return (
                "Medium risk is indicated overall; detailed drivers are only mildly elevated "
                "when viewed indicator by indicator."
            )
        return "Low risk overall, with no single dimension standing out strongly."

    top = states[:3]
    phrases: List[str] = []
    for k, _v, sev in top:
        phrases.append(FACTOR_LEAD_PHRASES.get(k, {}).get(sev, FACTOR_META.get(k, (k, k))[0]))

    joined = _english_list(phrases)
    if risk_category == RISK_LEVEL_HIGH:
        return f"High risk detected due to {joined}."
    if risk_category == RISK_LEVEL_MEDIUM:
        return f"Medium risk is evident, driven chiefly by {joined}."
    return f"Low risk overall; the main factors to monitor are {joined}."


def _english_list(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _build_combined_body(states: List[Tuple[str, float, str]]) -> str:
    """
    Combine multiple factors into one or two flowing sentences (not a bullet list).
    Groups by severity tier for readability.
    """
    if not states:
        return ""

    high = [(k, v, s) for k, v, s in states if s == "high"]
    medium = [(k, v, s) for k, v, s in states if s == "medium"]
    low = [(k, v, s) for k, v, s in states if s == "low"]

    parts: List[str] = []

    if high:
        clauses = [_templates_for_factor(k)[s] for k, v, s in high]
        parts.append(_join_clauses(clauses, context="strongest"))

    if medium:
        clauses = [_templates_for_factor(k)[s] for k, v, s in medium]
        parts.append(_join_clauses(clauses, context="additional"))

    if low and not high and not medium:
        clauses = [_templates_for_factor(k)[s] for k, v, s in low[:4]]
        parts.append(_join_clauses(clauses, context="minor"))
    elif low and (high or medium):
        # Dimensions that stay comparatively subdued vs. the concerns above
        mild = [FACTOR_META[k][0] for k, _v, _s in low[:4]]
        if mild:
            parts.append(
                f"By contrast, {_english_list(mild)} remain relatively contained."
            )

    return " ".join(parts)


def _join_clauses(clauses: List[str], context: str) -> str:
    """Join independent clauses into one sentence with appropriate linker."""
    if not clauses:
        return ""
    joined = _semi_join(clauses)
    if len(clauses) == 1:
        if context == "strongest":
            return f"The most pressing signals show that {clauses[0]}."
        if context == "additional":
            return f"Additionally, {clauses[0]}."
        if context == "minor":
            return f"Mild signals only: {clauses[0]}."
        return f"{clauses[0][0].upper()}{clauses[0][1:]}."
    if context == "strongest":
        return f"The most pressing signals are that {joined}."
    if context == "additional":
        return f"Additionally, {joined}."
    if context == "minor":
        return f"Mild signals only: {joined}."
    return f"{joined[0].upper()}{joined[1:]}."


def _semi_join(clauses: List[str]) -> str:
    """Join independent clauses with semicolons to avoid comma splices."""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]}; and {clauses[1]}"
    return "; ".join(clauses[:-1]) + f"; and {clauses[-1]}"


def _get_aggregate_indicators(df: pd.DataFrame) -> dict:
    """Mean of each indicator (prefer normalized columns)."""
    out: Dict[str, float] = {}
    for key in INDICATOR_KEYS:
        ser = _get_indicator_series(df, key)
        out[key] = float(ser.mean()) if ser is not None and ser.notna().any() else 0.0
    return out


def generate_insights(
    df: pd.DataFrame,
    high_threshold: float = 0.6,
    per_supplier: bool = False,
) -> str:
    """
    Generate a narrative with **Risk level** (same bands as ``risk_level`` column),
    an italic lead sentence (e.g. "High risk detected due to …"), named **top contributing
    factors**, severity-varying detail, and a short synthesis.

    Parameters
    ----------
    df : pd.DataFrame
        Rows with normalized indicators and ``risk_score`` (post ``compute_risk_scores``).
    high_threshold : float
        Kept for API compatibility; severity bands use SEVERITY_* constants internally.
    per_supplier : bool
        If True, one paragraph block per supplier (supplier_name or supplier_number).

    Returns
    -------
    str
        Markdown-friendly text: risk band, lead summary, top factors, then body + synthesis.
    """
    del high_threshold  # use internal bands; parameter retained for callers

    if df.empty:
        return "No data available for insights."

    if per_supplier and "supplier_number" in df.columns:
        sk = "supplier_number"
    elif per_supplier and "supplier_name" in df.columns:
        sk = "supplier_name"
    else:
        sk = None

    if sk is None:
        return _generate_block_for_subset(df, prefix=None)

    paragraphs: List[str] = []
    for sup, sub in df.groupby(sk, observed=True):
        paragraphs.append(_generate_block_for_subset(sub, prefix=str(sup)))
    if not paragraphs:
        return (
            "Indicator levels are within normal ranges across suppliers. "
            "No substantive risk narrative was generated."
        )
    return "\n\n".join(paragraphs)


def _generate_block_for_subset(df: pd.DataFrame, prefix: Optional[str]) -> str:
    agg = _get_aggregate_indicators(df)
    states = _collect_factor_states(agg)

    rs = _mean_risk_score(df)
    base_score = rs if rs is not None else _fallback_score_from_agg(agg)
    blended = _blended_risk_score(base_score, states) if states else base_score
    overall = _overall_risk_level(blended)

    # Official risk band (same thresholds as ``risk_level`` column)
    risk_category = _portfolio_risk_category(rs)
    lines: List[str] = []

    header = f"**Risk level: {risk_category}**"
    if rs is not None:
        header += f" (mean composite risk score **{base_score:.2f}** on a 0-1 scale)."
    else:
        header += " (mean risk score unavailable; inferred from indicators)."
    if prefix:
        lines.append(f"**Supplier: {prefix}**")
    lines.append(header)
    lines.append("")

    # Top drivers in plain language (severity-varying)
    lead = _lead_sentence(risk_category, states)
    lines.append(f"*{lead}*")
    lines.append("")

    if not states:
        lines.append(
            "Normalized risk indicators are uniformly low; "
            "no material multi-factor risk story emerges from this slice."
        )
        return "\n".join(lines)

    lines.append(
        f"**Top contributing factors** (by mean normalized level): "
        f"{_english_list([FACTOR_META[k][1] for k, _v, _s in states[:3]])}."
    )
    lines.append("")
    lines.append(_opening_severity_phrase(overall) + ".")
    lines.append("")

    body = _build_combined_body(states)
    if body:
        lines.append(body)
        lines.append("")

    lines.append(_synthesis_sentence(states, overall))

    return "\n".join(lines)
