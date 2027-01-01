"""Score five-point survey items on a fixed scale, independent of the cohort."""

import math

import numpy as np
import pandas as pd


DEFAULT_WEIGHTS = {
    'sustainability_knowledge': 0.12,
    'innovation_capability': 0.15,
    'digital_maturity': 0.12,
    'resource_availability': 0.12,
    'access_to_funding': 0.15,
    'customer_demand': 0.10,
    'government_incentives': 0.12,
    'ce_integration': 0.12,
}


def compute_ce_index(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    """Return a copy with score, observed weight fraction and readiness band.

    Only answers on the 1–5 scale count toward the score. Missing items carry
    no weight. A row without usable answers remains unclassified.
    """
    weights = DEFAULT_WEIGHTS if weights is None else weights
    w = pd.Series(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Weights must be finite and nonnegative")
    total = w.sum()
    if not math.isfinite(total) or total <= 0:
        raise ValueError("Weights must have a positive finite sum")
    if not df.columns.is_unique:
        raise ValueError("Survey column names must be unique")

    items = df.reindex(columns=w.index).apply(pd.to_numeric, errors="coerce")
    items = items.where(items.isin([1, 2, 3, 4, 5]))
    observed = items.notna().mul(w, axis="columns").sum(axis=1)
    weighted = ((items - 1) / 4).mul(w, axis="columns").sum(axis=1)
    score = weighted.div(observed.where(observed > 0)).clip(0, 1).round(12)

    result = df.copy()
    result["CE_readiness_score"] = score
    result["CE_readiness_coverage"] = (observed / total).clip(0, 1)
    result["CE_readiness_class"] = pd.cut(
        score, [-np.inf, 0.4, 0.7, np.inf], right=False,
        labels=["Low Readiness", "Moderate Readiness", "High Readiness"],
    ).astype("string")
    return result


def compute_and_attach(df: pd.DataFrame, weights: dict | None = None) -> pd.DataFrame:
    return compute_ce_index(df, weights)
