"""Convert survey answers to indicators and a separate adoption target."""
import re
from pathlib import Path

import pandas as pd

if __package__:
    from .ce_index import compute_and_attach
else:
    from ce_index import compute_and_attach


def load_survey(path):
    return pd.read_csv(path, encoding="utf-8-sig")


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


QUESTIONS = {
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

DEMOGRAPHICS = (
    "What is your occupation?", "What best describes you?",
    "What stage best describes your business?", "Business Size",
    "Industry Type", "Years of Operation",
)
TARGET = "CE_adoption_class"


def _normal(text):
    return " ".join(str(text).split()).casefold()


def _adoption(value):
    """Map only a known label or an anchored 1–5 rating. Never guess a blank."""
    text = _normal(value)
    aliases = {
        "not ready": "Low Adoption", "low adoption": "Low Adoption",
        "moderately ready": "Moderate Adoption", "moderate adoption": "Moderate Adoption",
        "fully ready": "High Adoption", "high adoption": "High Adoption",
    }
    if text in aliases:
        return aliases[text]
    match = re.fullmatch(r"([1-5])(?:\.0+)?(?:\s*[-–:]\s*[^0-9]+|\s*\([^0-9]+\))?", text)
    if not match:
        return pd.NA
    return {"1": "Low Adoption", "5": "High Adoption"}.get(match[1], "Moderate Adoption")


def _rating(value):
    text = _normal(value)
    if text in RATINGS:
        return RATINGS[text]
    if re.fullmatch(r"[1-5](?:\.0+)?", text):
        return int(float(text))
    return pd.NA


# Yes/no and awareness items use different scales. Do not mix them into a 1–5 index.
RATINGS = {
    _normal(key): val for key, val in likert_map().items()
    if key not in ("Yes", "No") and "Aware" not in key
}


def clean_survey(df, target_column=None):
    """Select known fields. Unrecognized answers and unlabelled rows stay missing."""
    source = df.copy()
    source.columns = [_normal(c) for c in source.columns]
    if not source.columns.is_unique:
        raise ValueError("Duplicate column names after whitespace and case normalization")

    target = _normal(target_column if target_column is not None else TARGET)
    if target_column is not None and target not in source:
        raise ValueError("Requested adoption column was not found")
    if target_column is None and target not in source:
        # Older exports sometimes used an unnamed readiness scale with explicit anchors.
        known = {_normal(c) for c in (*QUESTIONS, *DEMOGRAPHICS)}
        candidates = [
            col for col in source if col not in known and
            source[col].astype("string").str.contains(
                r"^\s*(?:[15]\s*[-–:(]\s*)?(?:not ready|fully ready)\)?\s*$", case=False, na=False
            ).any()
        ]
        if len(candidates) > 1:
            raise ValueError("Multiple candidate adoption columns. Specify --target-column.")
        target = candidates[0] if candidates else None

    out = pd.DataFrame(index=source.index)
    for name in DEMOGRAPHICS:
        key = _normal(name)
        if key in source and key != target:
            out[key.replace(" ", "_")] = source[key]
    for question, feature in QUESTIONS.items():
        key = _normal(question)
        if key in source and key != target:
            out[feature] = source[key].map(_rating).astype("Float64")
    if target is not None:
        out[TARGET] = source[target].map(_adoption).astype("string")
    return compute_and_attach(out)


def save_outputs(df, out_dir):
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    cleaned = directory / "cleaned_dataset.csv"
    engineered = directory / "feature_engineered_dataset.csv"
    df.to_csv(cleaned, index=False)
    features = df.copy()
    for col in ("business_size", "industry_type", "what_stage_best_describes_your_business?"):
        if col in features:
            features[col.rstrip("?") + "_code"] = features[col].astype("category").cat.codes
    features.to_csv(engineered, index=False)
    return cleaned, engineered


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--survey", required=True)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--target-column")
    args = parser.parse_args()
    data = clean_survey(load_survey(args.survey), args.target_column)
    print("Saved", *save_outputs(data, args.out))
