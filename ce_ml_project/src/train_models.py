"""Evaluate adoption models with out-of-fold predictions on labelled survey rows."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

if __package__:
    from .process_survey import QUESTIONS, TARGET
else:
    from process_survey import QUESTIONS, TARGET


def load_features(path):
    return pd.read_csv(path)


def prepare_baseline(df):
    """Use named survey indicators only, excluding scores, codes and identifiers."""
    if TARGET not in df:
        raise ValueError(f"{TARGET} is missing. Supply a separate adoption response.")
    labels = df[TARGET].astype("string").str.strip()
    valid = labels.notna() & labels.ne("")
    y = labels[valid].astype(str).reset_index(drop=True)
    if y.nunique() < 2 or y.value_counts().min() < 2:
        raise ValueError("Need at least two classes and two labelled rows in every class")
    columns = [column for column in QUESTIONS.values() if column in df]
    X = df.loc[valid, columns].apply(pd.to_numeric, errors="coerce")
    X = X.where(X.isin([1, 2, 3, 4, 5])).astype(float).reset_index(drop=True)
    if X.empty or X.isna().all().all():
        raise ValueError("No usable survey indicators")
    return X, y


def evaluate(estimator, X, y, folds):
    """Each observation receives one prediction from a model that never saw it."""
    predicted = np.empty(len(y), dtype=object)
    accuracy = []
    for train, test in folds:
        model = clone(estimator).fit(X.iloc[train], y.iloc[train])
        predicted[test] = model.predict(X.iloc[test])
        accuracy.append(accuracy_score(y.iloc[test], predicted[test]))
    return {
        "folds": len(folds),
        "rows": len(y),
        "cv_mean": float(np.mean(accuracy)),
        "cv_std": float(np.std(accuracy)),
        "oof_accuracy": float(accuracy_score(y, predicted)),
        "oof_macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "report": classification_report(y, predicted, output_dict=True, zero_division=0),
    }


def train_baselines(fe_path, out_dir="outputs/models"):
    X, y = prepare_baseline(load_features(fe_path))
    count = min(5, int(y.value_counts().min()))
    folds = list(StratifiedKFold(count, shuffle=True, random_state=42).split(X, y))
    classifiers = {
        "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "dt": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "rf": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42),
    }
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, classifier in classifiers.items():
        pipeline = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), classifier)
        results[name] = evaluate(pipeline, X, y, folds)
        pipeline.fit(X, y)
        joblib.dump(pipeline, output / f"{name}_model.pkl")
        if name == "rf":
            importance = pd.DataFrame({
                "feature": X.columns, "importance": pipeline[-1].feature_importances_,
            })
            importance.sort_values("importance", ascending=False).to_csv(
                output / "feature_importance.csv", index=False
            )

    summary = pd.DataFrame.from_dict(results, orient="index").drop(columns="report")
    summary.to_csv(output / "model_results_summary.csv", index_label="model")
    details = pd.concat({
        name: pd.DataFrame(result["report"]).T.drop(index="accuracy")
        for name, result in results.items()
    })
    details.to_csv(output / "out_of_fold_report.csv", index_label=["model", "class"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", default="outputs/models")
    args = parser.parse_args()
    train_baselines(args.features, args.out)
    print("Training results saved to", args.out)
