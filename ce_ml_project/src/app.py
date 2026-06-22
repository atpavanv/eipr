"""Simple Flask backend to serve predictions for the frontend demo.

Endpoints:
- POST /predict  -> JSON payload with required fields returns readiness prediction and top drivers
"""
from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

MODEL_PATH = Path('ce_ml_project/outputs/full_run/final_artifacts.pkl')

app = Flask(__name__)


def load_artifacts():
    if MODEL_PATH.exists():
        art = joblib.load(MODEL_PATH)
        preproc = art.get('preprocessor')
        best = art.get('best_model')
        return preproc, best
    # fallback to trained_model
    t = Path('ce_ml_project/outputs/trained_model.pkl')
    if t.exists():
        return None, joblib.load(t).get('model')
    return None, None


preprocessor, best_model = load_artifacts()


@app.route('/predict', methods=['POST'])
def predict():
    payload = request.json
    # expected keys
    keys = ['business_size', 'firm_age', 'industry', 'sustainability_knowledge', 'innovation_capability', 'access_to_funding', 'government_incentives', 'customer_demand', 'digital_maturity', 'resource_availability', 'ce_integration']
    data = {k: payload.get(k) for k in keys}
    df = pd.DataFrame([data])
    # if preprocessor available, transform
    try:
        if preprocessor is not None:
            X = preprocessor.transform(df)
        else:
            # try numeric coercion
            X = df.select_dtypes(include=[np.number]).fillna(0).values
    except Exception:
        X = df.select_dtypes(include=[np.number]).fillna(0).values

    model = best_model[1] if isinstance(best_model, tuple) else best_model
    if model is None:
        return jsonify({'error': 'model not available'}), 500

    preds = model.predict_proba(X) if hasattr(model, 'predict_proba') else None
    pred = model.predict(X)
    # map numeric to classes
    if hasattr(model, 'classes_'):
        classes = model.classes_
        pred_label = classes[pred[0]]
    else:
        pred_label = str(pred[0])

    out = {'readiness_level': str(pred_label)}
    if preds is not None:
        out['probabilities'] = preds[0].tolist()

    return jsonify(out)


if __name__ == '__main__':
    app.run(port=5001)
