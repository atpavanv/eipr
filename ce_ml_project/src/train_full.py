import numpy as np
import pandas as pd
from pathlib import Path
import joblib
from sklearn.model_selection import StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.inspection import permutation_importance
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
import shap
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def load_data(fe_path):
    return pd.read_csv(fe_path)


def prepare_features(df):
    df = df.copy()
    # Drop rows without target
    df = df[~df['CE_adoption_class'].isna()]
    y = df['CE_adoption_class'].astype('category')
    y_codes = y.cat.codes

    # Robustly identify numeric vs categorical columns:
    candidate_cols = [c for c in df.columns if c != 'CE_adoption_class']
    numeric = []
    categorical = []
    for c in candidate_cols:
        # try to coerce to numeric and measure proportion of valid numeric values
        coerced = pd.to_numeric(df[c], errors='coerce')
        non_na = coerced.notna().sum()
        total = len(df[c])
        # If majority values can be numeric and there's more than one unique numeric value -> numeric
        if total > 0 and (non_na / total) >= 0.6 and coerced.nunique(dropna=True) > 1:
            numeric.append(c)
            # replace column in df with numeric coercion for later pipelines
            df[c] = coerced
        else:
            categorical.append(c)

    # Simple imputers
    num_pipeline = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    cat_pipeline = Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))])

    transformers = []
    if len(numeric):
        transformers.append(('num', num_pipeline, numeric))
    if len(categorical):
        transformers.append(('cat', cat_pipeline, categorical))

    preproc = ColumnTransformer(transformers)
    X = preproc.fit_transform(df)

    # feature names
    cat_cols = []
    if len(categorical):
        # get onehot feature names safely
        cat_transformer = preproc.named_transformers_.get('cat')
        if cat_transformer is not None:
            try:
                cat_cols = cat_transformer['onehot'].get_feature_names_out(categorical)
            except Exception:
                cat_cols = []
    num_cols = numeric
    feature_names = list(num_cols) + list(cat_cols)
    return X, y_codes.values, feature_names, preproc


def weight_survey(df):
    # Weight occupations: Entrepreneurs, Startup Founder, Business Owner, Employee involved in business decisions higher
    w = pd.Series(1.0, index=df.index)
    occ = df.get('what_is_your_occupation?', df.get('what_is_your_occupation', None))
    if occ is None:
        return w
    high = ['Entrepreneur', 'Startup Founder', 'Business Owner', 'Employee involved in business decisions']
    low = ['Student']
    w[occ.isin(high)] = 2.0
    w[occ.isin(low)] = 0.5
    return w


def evaluate_model(model, X, y):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
    return float(acc.mean()), float(acc.std())


def train_and_evaluate(X, y, feature_names, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    models = {
        'logreg': LogisticRegression(max_iter=1000, class_weight='balanced'),
        'dt': DecisionTreeClassifier(class_weight='balanced'),
        'rf': RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42),
        'xgb': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=42),
        'lgbm': LGBMClassifier(random_state=42),
        'cat': CatBoostClassifier(verbose=0, random_state=42),
    }

    results = {}
    best_model = None
    best_score = -np.inf

    # Hyperparameter tuning for tree ensembles (short randomized search)
    param_spaces = {
        'rf': {'n_estimators': [100, 200], 'max_depth': [None, 6, 12], 'min_samples_split': [2, 5]},
        'xgb': {'n_estimators': [50, 100], 'max_depth': [3,6], 'learning_rate': [0.01, 0.1]},
        'lgbm': {'n_estimators': [50, 100], 'num_leaves': [31, 64]},
        'cat': {'iterations': [100, 200], 'depth': [4,6]},
    }

    for name, m in models.items():
        try:
            if name in param_spaces:
                rs = RandomizedSearchCV(m, param_spaces[name], n_iter=4, cv=StratifiedKFold(n_splits=3), scoring='accuracy', random_state=42, n_jobs=1)
                rs.fit(X, y)
                best = rs.best_estimator_
                mean_acc = rs.best_score_
                std_acc = 0.0
                m = best
            else:
                mean_acc, std_acc = evaluate_model(m, X, y)
                m.fit(X, y)

            results[name] = {'mean_accuracy': float(mean_acc), 'std': float(std_acc)}
            joblib.dump(m, Path(out_dir) / f'{name}_model.pkl')
            if float(mean_acc) > best_score:
                best_score = float(mean_acc)
                best_model = (name, m)
        except Exception as e:
            results[name] = {'error': str(e)}

    pd.DataFrame(results).T.to_csv(Path(out_dir) / 'model_cv_summary.csv')
    return best_model, results


def compute_permutation_importance(model, X, y, feature_names, out_dir):
    # permutation_importance expects array-like; convert sparse matrices if needed
    X_arr = X.toarray() if hasattr(X, 'toarray') else X
    r = permutation_importance(model, X_arr, y, n_repeats=10, random_state=42, n_jobs=1)
    fi = pd.DataFrame({'feature': feature_names, 'importance_mean': r.importances_mean})
    fi.sort_values('importance_mean', ascending=False).to_csv(Path(out_dir) / 'feature_importance.csv', index=False)
    return fi


def compute_shap(model, X, feature_names, out_dir):
    # Try TreeExplainer for faster exact SHAP on tree models
    try:
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
    except Exception:
        explainer = shap.Explainer(model)
        sv = explainer(X)
    # mean absolute shap per feature
    shap_vals = np.abs(sv.values).mean(axis=0)
    df = pd.DataFrame({'feature': feature_names, 'mean_abs_shap': shap_vals})
    df.sort_values('mean_abs_shap', ascending=False).to_csv(Path(out_dir) / 'shap_analysis.csv', index=False)
    return df


def clustering_analysis(X, feature_names, out_dir):
    # use PCA to reduce to 10 dims
    pca = PCA(n_components=min(10, X.shape[1]))
    Xr = pca.fit_transform(X)
    kmeans = KMeans(n_clusters=3, random_state=42).fit(Xr)
    agg = AgglomerativeClustering(n_clusters=3).fit_predict(Xr)
    df = pd.DataFrame({'kmeans': kmeans.labels_, 'agglomerative': agg})
    df.to_csv(Path(out_dir) / 'clustering_labels.csv', index=False)
    return df


def generate_report(out_dir, cleaned_path, fe_path, model_summary, fi_df, shap_df):
    out_pdf = Path(out_dir) / 'research_report.pdf'
    with PdfPages(out_pdf) as pdf:
        plt.figure(figsize=(8.5, 11))
        plt.axis('off')
        plt.text(0.1, 0.9, 'Machine Learning-Based Analysis of Circular Economy Entrepreneurship Adoption Drivers', fontsize=14, weight='bold')
        plt.text(0.1, 0.85, 'Region: India (primary) — public sources: World Bank, data.gov.in, others as available)', fontsize=10)
        plt.text(0.1, 0.8, f'Cleaned dataset: {cleaned_path}', fontsize=8)
        plt.text(0.1, 0.78, f'Feature engineered dataset: {fe_path}', fontsize=8)
        pdf.savefig(); plt.close()

        # Model summary
        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')
        txt = 'Model CV Summary:\n'
        for k, v in model_summary.items():
            txt += f"{k}: {v}\n"
        ax.text(0.01, 0.99, txt, fontsize=8, va='top')
        pdf.savefig(); plt.close()

        # Feature importance
        if not fi_df.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            top = fi_df.head(15)
            ax.barh(top['feature'][::-1], top['importance_mean'][::-1])
            ax.set_title('Top 15 Permutation Feature Importances')
            pdf.savefig(); plt.close()

        # SHAP top features
        if not shap_df.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            top = shap_df.head(15)
            ax.barh(top['feature'][::-1], top['mean_abs_shap'][::-1])
            ax.set_title('Top 15 SHAP Mean Absolute Impact')
            pdf.savefig(); plt.close()

    return out_pdf


def main(fe_path, out_dir='ce_ml_project/outputs/full_run', light=False):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    df = load_data(fe_path)
    # weighting and bias report
    weights = weight_survey(df)
    bias_report = pd.DataFrame({'occupation_distribution': df.get('what_is_your_occupation?', df.get('what_is_your_occupation')).value_counts()})
    bias_report.to_csv(Path(out_dir) / 'bias_report.csv')

    X, y, feature_names, preproc = prepare_features(df)
    # Prefer CE_readiness_class if present
    if 'CE_readiness_class' in df.columns:
        y_series = df['CE_readiness_class'].astype('category').cat.codes
        y = y_series.values
    # If light mode: reduce compute (fewer models, no randomized search, smaller CV)
    if light:
        # call train_and_evaluate with light settings by temporarily adjusting globals
        from sklearn.model_selection import StratifiedKFold
        # monkeypatch minimal models within this scope
        # create simple RF with small trees and logistic regression
        simple_models = {
            'logreg': LogisticRegression(max_iter=1000, class_weight='balanced'),
            'rf': RandomForestClassifier(n_estimators=50, max_depth=6, class_weight='balanced', random_state=42),
        }
        # run simple CV manually
        results = {}
        best_score = -np.inf
        best_model = None
        for name, m in simple_models.items():
            try:
                skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
                scores = cross_val_score(m, X, y, cv=skf, scoring='accuracy')
                mean_acc = float(scores.mean())
                results[name] = {'mean_accuracy': mean_acc, 'std': float(scores.std())}
                m.fit(X, y)
                joblib.dump(m, Path(out_dir) / 'models' / f'{name}_model.pkl')
                if mean_acc > best_score:
                    best_score = mean_acc
                    best_model = (name, m)
            except Exception as e:
                results[name] = {'error': str(e)}
        pd.DataFrame(results).T.to_csv(Path(out_dir) / 'models' / 'model_cv_summary.csv')
        model_summary = results
    else:
        best_model, model_summary = train_and_evaluate(X, y, feature_names, Path(out_dir) / 'models')

    # pick the best model and compute importance (skip heavy SHAP in light mode)
    if best_model is not None:
        name, model = best_model
        fi_df = compute_permutation_importance(model, X, y, feature_names, Path(out_dir) / 'models')
        shap_df = pd.DataFrame()
        if not light:
            shap_df = compute_shap(model, X, feature_names, Path(out_dir) / 'models')
    else:
        fi_df = pd.DataFrame()
        shap_df = pd.DataFrame()

    clusters = clustering_analysis(X, feature_names, Path(out_dir) / 'models')
    report = generate_report(out_dir, 'ce_ml_project/outputs/cleaned_dataset.csv', 'ce_ml_project/outputs/feature_engineered_dataset.csv', model_summary, fi_df, shap_df)

    # Save final artifacts
    # Save final preprocessor and best model
    joblib.dump({'preprocessor': preproc, 'best_model': best_model}, Path(out_dir) / 'final_artifacts.pkl')
    # Also save the best model as trained_model.pkl for the frontend
    if best_model is not None:
        name, model = best_model
        joblib.dump({'model': model, 'feature_names': feature_names, 'name': name}, Path(out_dir) / 'trained_model.pkl')
    if not fi_df.empty:
        fi_df.to_csv(Path(out_dir) / 'models' / 'feature_importance.csv', index=False)
    if not shap_df.empty:
        shap_df.to_csv(Path(out_dir) / 'models' / 'shap_analysis.csv', index=False)

    return {'report': report, 'feature_importance': fi_df, 'shap': shap_df}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--features', required=True)
    parser.add_argument('--out', default='ce_ml_project/outputs/full_run')
    parser.add_argument('--light', action='store_true', help='Run in light mode to reduce compute')
    args = parser.parse_args()
    r = main(args.features, args.out, light=args.light)
    print('Full run completed. Report at', r['report'])
