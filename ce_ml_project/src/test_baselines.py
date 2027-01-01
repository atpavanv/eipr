from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from ce_ml_project.src.train_models import TARGET, evaluate, prepare_baseline, train_baselines


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "digital_maturity": [1, 2, 3, 4, np.nan, 5, 4, 3],
            "innovation_capability": [3, 4, 2, 5, 4, 2, 4, 1],
            "CE_readiness_score": [0.9, 0.1] * 4,
            "id": range(8),
            TARGET: ["High", "Low", "High", "Low", "High", "Low", None, " "],
        })

    def test_unlabelled_rows_and_derived_columns_are_excluded(self):
        X, y = prepare_baseline(self.frame)
        self.assertEqual(len(y), 6)
        self.assertEqual(set(X.columns), {"digital_maturity", "innovation_capability"})
        self.assertTrue(pd.isna(X.loc[4, "digital_maturity"]))

    def test_no_silent_fallback_when_data_is_insufficient(self):
        for frame in (self.frame.iloc[:3], self.frame.drop(columns=TARGET),
                      self.frame[[TARGET]], self.frame.assign(digital_maturity=5).iloc[:1]):
            with self.assertRaises(ValueError):
                prepare_baseline(frame)

    def test_report_measures_held_out_rows_instead_of_memorization(self):
        X = pd.DataFrame({"sequence": np.arange(20)})
        y = pd.Series(["A", "B"] * 10)
        folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
        estimator = DecisionTreeClassifier(random_state=42)
        self.assertEqual(estimator.fit(X, y).score(X, y), 1)
        results = evaluate(estimator, X, y, folds)
        self.assertLess(results["report"]["accuracy"], 1)
        self.assertEqual(results["report"]["accuracy"], results["oof_accuracy"])

    def test_small_classes_reduce_fold_count_and_pipeline_can_predict(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "inputs.csv"
            self.frame.to_csv(source, index=False)
            out = Path(tmp) / "models"
            results = train_baselines(source, out)
            self.assertEqual(set(results), {"logreg", "dt", "rf"})
            X, _ = prepare_baseline(self.frame)
            for name, metrics in results.items():
                self.assertEqual(metrics["folds"], 3)
                self.assertEqual(metrics["rows"], 6)
                saved = joblib.load(out / f"{name}_model.pkl")
                self.assertEqual(len(saved.predict(X)), 6)
            self.assertEqual(len(pd.read_csv(out / "feature_importance.csv")), 2)
            self.assertIn("oof_macro_f1", pd.read_csv(out / "model_results_summary.csv"))
