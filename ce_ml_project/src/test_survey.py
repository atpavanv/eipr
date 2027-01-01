from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ce_ml_project.src.process_survey import QUESTIONS, TARGET, clean_survey, save_outputs


QUESTION = next(iter(QUESTIONS))


class SurveyTests(unittest.TestCase):
    def test_mixed_case_spacing_and_numbers(self):
        frame = pd.DataFrame({QUESTION.replace(" ", "\n "): ["  aGree ", "5", 3.0, "???"]})
        data = clean_survey(frame)
        self.assertEqual(data.digital_maturity.iloc[:3].tolist(), [4, 5, 3])
        self.assertTrue(pd.isna(data.CE_readiness_score.iloc[3]))
        self.assertNotIn(TARGET, data)

    def test_adoption_is_optional_and_never_imputed(self):
        frame = pd.DataFrame({"rating": ["Not Ready", "2", 5.0, "unknown", "15", None]})
        data = clean_survey(frame)
        self.assertEqual(data[TARGET].iloc[:3].tolist(),
                         ["Low Adoption", "Moderate Adoption", "High Adoption"])
        self.assertTrue(data[TARGET].iloc[3:].isna().all())

    def test_explicit_target_removed_from_features(self):
        frame = pd.DataFrame({QUESTION: [1, 5], "Email Address": ["a", "b"]})
        data = clean_survey(frame, target_column=QUESTION)
        self.assertNotIn("digital_maturity", data)
        self.assertNotIn("Email Address", data)
        self.assertEqual(data[TARGET].tolist(), ["Low Adoption", "High Adoption"])
        self.assertTrue(data.CE_readiness_class.isna().all())

    def test_ambiguous_target_is_an_error(self):
        frame = pd.DataFrame({"A": ["Fully Ready"], "B": ["Not Ready"]})
        with self.assertRaisesRegex(ValueError, "Multiple"):
            clean_survey(frame)
        with self.assertRaisesRegex(ValueError, "not found"):
            clean_survey(frame, "unknown")

    def test_explicit_numeric_target_and_two_csv_outputs(self):
        frame = pd.DataFrame({"Business Size": ["S", "M"], "answer": [1, 5], QUESTION: [3, 4]})
        data = clean_survey(frame, "answer")
        with TemporaryDirectory() as path:
            clean, features = save_outputs(data, path)
            self.assertNotIn("business_size_code", pd.read_csv(clean))
            self.assertIn("business_size_code", pd.read_csv(features))
            self.assertEqual(pd.read_csv(clean)[TARGET].tolist(), ["Low Adoption", "High Adoption"])
