import pandas as pd
import numpy as np
import re
from pathlib import Path


def load_survey(path):
    return pd.read_csv(path)


def likert_map():
    return {
        'Strongly Disagree': 1,
        'Disagree': 2,
        'Neutral': 3,
        'Agree': 4,
        'Strongly Agree': 5,
        'Never': 1,
        'Rarely': 2,
        'Sometimes': 3,
        'Often': 4,
        'Always': 5,
        'Not Important': 1,
        'Slightly Important': 2,
        'Moderately Important': 3,
        'Important': 4,
        'Extremely Important': 5,
        'No': 0,
        'Yes': 1,
        'Not Aware': 0,
        'Slightly Aware': 1,
        'Moderately Aware': 2,
        'Aware': 3,
        'Highly Aware': 4,
    }


def clean_survey(df):
    df = df.copy()
    df.columns = [c.strip().replace('\n', ' ').strip() for c in df.columns]
    # drop empty columns
    df = df.loc[:, ~df.columns.str.contains(r'^Column')]

    m = likert_map()
    # Map selected questions to numeric where possible
    out = pd.DataFrame()
    # Basic demographics
    for col in ['What is your occupation?', 'What best describes you?', 'What stage best describes your business?', 'Business Size', 'Industry Type', 'Years of Operation']:
        if col in df.columns:
            out[col.replace(' ', '_').lower()] = df[col]

    # Map selected Likert items
    mapping_cols = {
        'Our organization effectively uses digital technologies in operations?': 'digital_maturity',
        'I have sufficient knowledge regarding sustainability practices?': 'sustainability_knowledge',
        'Innovation is encouraged within our organization?': 'innovation_capability',
        'Our organization has enough resources to implement sustainable initiatives?': 'resource_availability',
        'Access to funding for sustainable projects is available?': 'access_to_funding',
        'Customers increasingly prefer environmentally friendly products/services?': 'customer_demand',
        'Competitors adopting sustainable practices influence our decisions?': 'competitive_pressure',
        'Suppliers support sustainable sourcing or material reuse?': 'supplier_support',
        'Government incentives encourage adoption of sustainable practices?': 'government_incentives',
        'Environmental regulations influence organizational decisions?': 'environmental_regulations',
        'Our organization actively recycles, reuses, repairs, or minimizes waste?': 'waste_practices',
        'Circular economy principles are integrated into our business activities or strategy?': 'ce_integration',
    }
    for src, dst in mapping_cols.items():
        if src in df.columns:
            out[dst] = df[src].map(m)

    # CE adoption: find column with 'Ready' labels
    adoption_col = None
    for c in df.columns:
        if df[c].astype(str).str.contains('Not Ready|Fully Ready|Not Ready', na=False).any():
            adoption_col = c
            break
    if adoption_col:
        raw = df[adoption_col].astype(str)
        def map_adopt(x):
            if 'Not Ready' in x:
                return 'Low Adoption'
            if 'Fully Ready' in x:
                return 'High Adoption'
            # fallback based on numeric 1-5
            if re.search(r'1\b', x):
                return 'Low Adoption'
            if re.search(r'5\b', x):
                return 'High Adoption'
            return 'Moderate Adoption'
        out['CE_adoption_class'] = raw.apply(map_adopt)

    # Compute CE Readiness Index when numeric domains are available
    try:
        from .ce_index import compute_and_attach
        # attach score and class (names: CE_readiness_score, CE_readiness_class)
        out2 = compute_and_attach(out)
        # keep existing columns and new index
        for k in ['CE_readiness_score', 'CE_readiness_class']:
            if k in out2.columns:
                out[k] = out2[k]
    except Exception:
        # if compute fails, continue without readiness
        pass

    return out


def save_outputs(df, out_dir):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    cleaned = p / 'cleaned_dataset.csv'
    fe = p / 'feature_engineered_dataset.csv'
    df.to_csv(cleaned, index=False)
    fe_df = df.copy()
    # simple encodings
    for c in ['business_size', 'industry_type', 'what_stage_best_describes_your_business']:
        if c in fe_df.columns:
            fe_df[c + '_code'] = fe_df[c].astype('category').cat.codes
    fe_df.to_csv(fe, index=False)
    return cleaned, fe


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--survey', required=True)
    parser.add_argument('--out', default='outputs')
    args = parser.parse_args()
    df = load_survey(args.survey)
    cleaned = clean_survey(df)
    c, f = save_outputs(cleaned, args.out)
    print('Saved', c, f)
