"""Circular Economy Readiness Index construction

This module implements a literature-backed scoring function to combine survey
and derived indicators into a CE Readiness Score (0-1) and a 3-class label.

Assumptions / rationale:
- Use eight domains shown in CE literature as drivers of adoption: sustainability
  knowledge, innovation capability, digital readiness, resource availability,
  access to funding, customer demand, government support, and circular practices.
- Each domain is normalized to [0,1] using min-max across observed values.
- Weights reflect relative importance from entrepreneurship and CE literature
  (innovation and funding weighted slightly higher). These are documented here
  but can be adjusted.
- Score thresholds: <0.4 -> Low, 0.4-0.7 -> Moderate, >=0.7 -> High.
"""
from typing import List
import pandas as pd
import numpy as np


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


def _normalize_series(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors='coerce')
    if s.isna().all():
        return s
    mn = s.min()
    mx = s.max()
    if pd.isna(mn) or pd.isna(mx) or mx == mn:
        return s.fillna(0)
    return (s - mn) / (mx - mn)


def compute_ce_index(df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    df = df.copy()
    if weights is None:
        weights = DEFAULT_WEIGHTS

    domains = list(weights.keys())
    normed = {}
    for d in domains:
        if d in df.columns:
            normed[d] = _normalize_series(df[d]).fillna(0)
        else:
            # missing domain -> zero contribution
            normed[d] = pd.Series(0, index=df.index)

    # Build score
    score = pd.Series(0.0, index=df.index)
    total_w = sum(weights.values())
    for d, w in weights.items():
        score += normed[d] * (w / total_w)

    df['CE_readiness_score'] = score

    def map_class(v: float) -> str:
        if pd.isna(v):
            return 'Moderate Readiness'
        if v < 0.4:
            return 'Low Readiness'
        if v < 0.7:
            return 'Moderate Readiness'
        return 'High Readiness'

    df['CE_readiness_class'] = df['CE_readiness_score'].apply(map_class)
    return df


def compute_and_attach(df: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    return compute_ce_index(df, weights)
