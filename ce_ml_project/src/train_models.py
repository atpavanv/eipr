import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score


def load_features(path):
    return pd.read_csv(path)


def train_baselines(fe_path, out_dir='outputs/models'):
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    df = load_features(fe_path)
    if 'CE_adoption_class' not in df.columns:
        raise ValueError('CE_adoption_class not found')
    y = df['CE_adoption_class'].astype('category').cat.codes
    X = df.select_dtypes(include=[np.number]).fillna(0)
    models = {
        'logreg': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'dt': DecisionTreeClassifier(class_weight='balanced'),
        'rf': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
    }
    results = {}
    for name, m in models.items():
        try:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(m, X, y, cv=cv, scoring='accuracy')
            m.fit(X, y)
            preds = m.predict(X)
            report = classification_report(y, preds, output_dict=True)
            joblib.dump(m, p / f'{name}_model.pkl')
            results[name] = {'cv_mean': float(scores.mean()), 'cv_std': float(scores.std()), 'report': report}
        except Exception as e:
            results[name] = {'error': str(e)}
    # Save feature importance for rf if available
    if 'rf' in models:
        try:
            rf = models['rf']
            fi = pd.DataFrame({'feature': X.columns, 'importance': rf.feature_importances_}).sort_values('importance', ascending=False)
            fi.to_csv(Path(out_dir) / 'feature_importance.csv', index=False)
        except Exception:
            pass
    # Save results summary
    pd.DataFrame.from_dict(results, orient='index').to_csv(Path(out_dir) / 'model_results_summary.csv')
    return results


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', required=True)
    parser.add_argument('--out', default='outputs/models')
    args = parser.parse_args()
    r = train_baselines(args.features, args.out)
    print('Training results saved')
