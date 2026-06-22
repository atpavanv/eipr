import argparse
from pathlib import Path
from .process_survey import load_survey, clean_survey, save_outputs
from .fetch_public_data import fetch_world_bank_indicators_for_india
from .train_models import train_baselines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--survey', required=True)
    parser.add_argument('--out', default='ce_ml_project/outputs')
    parser.add_argument('--fetch-wb', action='store_true')
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_survey(args.survey)
    cleaned = clean_survey(df)
    cleaned_path, fe_path = save_outputs(cleaned, out)
    print('Saved cleaned:', cleaned_path)

    if args.fetch_wb:
        inds = ['NY.GDP.PCAP.CD', 'EN.ATM.CO2E.PC', 'SP.POP.TOTL']
        fetch_world_bank_indicators_for_india(inds, out_dir='data/raw')

    try:
        results = train_baselines(fe_path, out_dir=out / 'models')
        print('Training completed.')
    except Exception as e:
        print('Training failed:', e)


if __name__ == '__main__':
    main()
