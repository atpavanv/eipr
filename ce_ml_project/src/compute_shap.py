import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import shap

from ce_ml_project.src.train_full import prepare_features, load_data


def main(fe_path, model_path, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df = load_data(fe_path)
    X, y, feature_names, preproc = prepare_features(df)

    # load model
    model = joblib.load(model_path)
    # if model is dict-like (from joblib) try to extract
    if isinstance(model, dict) and 'model' in model:
        model = model['model']

    # choose TreeExplainer if possible
    try:
        explainer = shap.TreeExplainer(model)
    except Exception:
        explainer = shap.Explainer(model)

    sv = explainer.shap_values(X) if hasattr(explainer, 'shap_values') else explainer(X)
    # shap_values for multiclass may be list
    if isinstance(sv, list):
        # list of arrays (multiclass): compute mean abs across classes
        parts = []
        for s in sv:
            if hasattr(s, 'values'):
                part = np.abs(s.values).mean(axis=0)
            else:
                part = np.abs(s).mean(axis=0)
            parts.append(part)
        arr = np.mean(np.stack(parts, axis=0), axis=0)
    else:
        if hasattr(sv, 'values'):
            arr = np.abs(sv.values).mean(axis=0)
        else:
            arr = np.abs(sv).mean(axis=0)

    # ensure 1-D
    arr = np.asarray(arr)
    if arr.ndim > 1:
        arr = arr.mean(axis=0)

    # Align feature names and shap length; if mismatch, fallback to generic names
    arr = np.asarray(arr)
    if len(feature_names) != arr.shape[0]:
        feature_names = [f'f{i}' for i in range(arr.shape[0])]
    df_out = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': arr})
    df_out.sort_values('mean_abs_shap', ascending=False).to_csv(Path(out_dir) / 'shap_analysis.csv', index=False)
    print('Saved shap_analysis.csv')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', default='ce_ml_project/outputs/full_run/models')
    args = parser.parse_args()
    main(args.features, args.model, args.out)
