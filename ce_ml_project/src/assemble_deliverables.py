import shutil
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def assemble(outputs_root='ce_ml_project/outputs'):
    out = Path(outputs_root)
    out.mkdir(parents=True, exist_ok=True)

    # Paths
    cleaned = out / 'cleaned_dataset.csv'
    fe = out / 'feature_engineered_dataset.csv'
    # models and analyses
    possible_feature_imp = Path('ce_ml_project/outputs/models/feature_importance.csv')
    alt_feature_imp = Path('ce_ml_project/outputs/full_run/models/feature_importance.csv')
    if possible_feature_imp.exists():
        shutil.copy(possible_feature_imp, out / 'feature_importance.csv')
    elif alt_feature_imp.exists():
        shutil.copy(alt_feature_imp, out / 'feature_importance.csv')

    shap_src = Path('ce_ml_project/outputs/full_run/models/shap_analysis.csv')
    if shap_src.exists():
        shutil.copy(shap_src, out / 'shap_analysis.csv')

    # choose a trained model (CatBoost if available)
    model_src = Path('ce_ml_project/outputs/full_run/models/cat_model.pkl')
    if not model_src.exists():
        # fallback to any model
        model_files = list(Path('ce_ml_project/outputs/full_run/models').glob('*_model.pkl'))
        model_src = model_files[0] if model_files else None
    if model_src:
        shutil.copy(model_src, out / 'trained_model.pkl')

    # generate a short PDF report
    pdf_path = out / 'research_report.pdf'
    with PdfPages(pdf_path) as pdf:
        # Title
        plt.figure(figsize=(8.5, 11)); plt.axis('off')
        plt.text(0.1, 0.9, 'Machine Learning-Based Analysis of Circular Economy Entrepreneurship Adoption Drivers', fontsize=14, weight='bold')
        plt.text(0.1, 0.85, 'Region: India (primary)', fontsize=10)
        pdf.savefig(); plt.close()

        # Model CV summary
        cv_path = Path('ce_ml_project/outputs/full_run/models/model_cv_summary.csv')
        if cv_path.exists():
            df = pd.read_csv(cv_path, index_col=0)
            fig, ax = plt.subplots(figsize=(8.5, 6))
            ax.axis('off')
            tbl = ax.table(cellText=df.round(3).values, colLabels=df.columns, rowLabels=df.index, loc='center')
            tbl.auto_set_font_size(False); tbl.set_fontsize(8)
            ax.set_title('Model CV Summary')
            pdf.savefig(); plt.close()

        # Feature importance
        fi_path = out / 'feature_importance.csv'
        if fi_path.exists():
            fi = pd.read_csv(fi_path).head(15)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(fi['feature'][::-1], fi[fi.columns[1]][::-1])
            ax.set_title('Top 15 Feature Importances')
            pdf.savefig(); plt.close()

        # SHAP
        shap_path = out / 'shap_analysis.csv'
        if shap_path.exists():
            s = pd.read_csv(shap_path).head(15)
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.barh(s['feature'][::-1], s['mean_abs_shap'][::-1])
            ax.set_title('Top 15 SHAP Mean Abs')
            pdf.savefig(); plt.close()

    print('Assembled deliverables in', out)


if __name__ == '__main__':
    assemble()
