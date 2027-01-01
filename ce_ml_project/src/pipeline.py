"""Score a survey and optionally train three adoption classifiers."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .process_survey import QUESTIONS, TARGET, clean_survey, load_survey, save_outputs
from .train_models import train_baselines


def demo_survey(seed=42):
    """Generate fictional ratings and a separate, noisy adoption response."""
    rng = np.random.default_rng(seed)
    items = rng.integers(1, 6, size=(90, len(QUESTIONS)))
    frame = pd.DataFrame(items, columns=list(QUESTIONS))
    latent = items[:, 0] + items[:, 2] + rng.normal(0, 2, len(frame))
    frame[TARGET] = np.select(
        [latent < 4.5, latent >= 7.5], ["Low Adoption", "High Adoption"],
        default="Moderate Adoption",
    )
    return frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--survey", type=Path, help="Survey CSV")
    source.add_argument("--demo", action="store_true", help="Run 90 synthetic responses")
    parser.add_argument("--target-column", help="Column with an independent adoption response")
    parser.add_argument("--score-only", action="store_true", help="Skip classifier training")
    parser.add_argument("--out", type=Path, default=Path("outputs/baseline"))
    parser.add_argument("--fetch-wb", action="store_true", help="Fetch optional World Bank data")
    args = parser.parse_args(argv)
    if args.demo and args.target_column:
        parser.error("--target-column applies to --survey only")

    if args.demo:
        print("Synthetic demo with 90 fictional responses")
        frame = demo_survey()
    else:
        frame = load_survey(args.survey)
    cleaned = clean_survey(frame, args.target_column)
    if not args.score_only and TARGET not in cleaned:
        parser.error("Missing adoption labels. Use --target-column or run with --score-only.")
    clean_path, feature_path = save_outputs(cleaned, args.out)
    print(f"Scored {cleaned.CE_readiness_score.notna().sum()} of {len(cleaned)} rows")
    print(f"Cleaned responses saved to {clean_path}")

    if args.fetch_wb:
        from .fetch_public_data import fetch_world_bank_indicators_for_india

        indicators = ["NY.GDP.PCAP.CD", "EN.ATM.CO2E.PC", "SP.POP.TOTL"]
        fetch_world_bank_indicators_for_india(indicators, out_dir="data/raw")

    if not args.score_only:
        results = train_baselines(feature_path, args.out / "models")
        for name, result in results.items():
            print(f"{name} | {result['folds']} folds | out-of-fold macro F1 {result['oof_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
