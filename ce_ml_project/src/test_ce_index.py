import unittest

import numpy as np
import pandas as pd

from ce_ml_project.src.ce_index import DEFAULT_WEIGHTS, compute_ce_index


class ReadinessTests(unittest.TestCase):
    def test_constant_columns_and_index_are_preserved(self):
        for answer, score in [(1, 0), (3, 0.5), (5, 1)]:
            frame = pd.DataFrame({key: [answer] * 2 for key in DEFAULT_WEIGHTS}, index=[4, 7])
            result = compute_ce_index(frame)
            self.assertEqual(result.CE_readiness_score.tolist(), [score, score])
            self.assertEqual(result.index.tolist(), [4, 7])
            self.assertNotIn("CE_readiness_score", frame)

    def test_score_is_independent_of_the_other_rows(self):
        batch = pd.DataFrame({"a": [2, 3, 4], "b": [1, 5, 2]})
        weights = {"a": 3, "b": 1}
        solo = compute_ce_index(batch.iloc[[1]], weights)
        together = compute_ce_index(batch, weights)
        self.assertEqual(solo.CE_readiness_score[1], 0.625)
        self.assertEqual(together.CE_readiness_score[1], 0.625)

    def test_missing_or_invalid_answers_do_not_become_negative_answers(self):
        frame = pd.DataFrame({"a": ["5", None, 7, 1.5, "unknown"], "b": [None] * 5})
        result = compute_ce_index(frame, {"a": 1, "b": 3})
        self.assertEqual(result.CE_readiness_score[0], 1)
        self.assertEqual(result.CE_readiness_coverage.tolist(), [0.25, 0, 0, 0, 0])
        self.assertTrue(result.CE_readiness_class.iloc[1:].isna().all())
        self.assertTrue(result.CE_readiness_score.iloc[1:].isna().all())

    def test_readiness_cutoffs_include_lower_boundary(self):
        frame = pd.DataFrame({"a": [5, 5], "b": [1, 3]})
        result = compute_ce_index(frame, {"a": 2, "b": 3})
        self.assertEqual(result.CE_readiness_score.tolist(), [0.4, 0.7])
        self.assertEqual(result.CE_readiness_class.tolist(), ["Moderate Readiness", "High Readiness"])

    def test_invalid_weights(self):
        for value in [{}, {"x": -1}, {"x": 0}, {"x": np.nan}, {"x": np.inf}]:
            with self.subTest(weights=value), self.assertRaises(ValueError):
                compute_ce_index(pd.DataFrame({"x": [1]}), value)

    def test_empty_input_keeps_an_empty_schema(self):
        self.assertTrue(compute_ce_index(pd.DataFrame()).empty)
