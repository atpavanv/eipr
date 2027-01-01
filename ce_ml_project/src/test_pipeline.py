from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from ce_ml_project.src.pipeline import TARGET, demo_survey, main


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.path = self.root / "survey.csv"

    def test_demo_runs_without_external_data(self):
        pd.testing.assert_frame_equal(demo_survey(), demo_survey())
        stdout = StringIO()
        with redirect_stdout(stdout):
            main(["--demo", "--out", str(self.out)])
        self.assertIn("Synthetic demo", stdout.getvalue())
        summary = pd.read_csv(self.out / "models" / "model_results_summary.csv")
        self.assertEqual(set(summary.model), {"dt", "rf", "logreg"})
        self.assertEqual(set(summary.rows), {90})

    def test_unlabelled_file_produces_scores_only_when_requested(self):
        demo_survey().drop(columns=TARGET).to_csv(self.path, index=False)
        args = ["--survey", str(self.path), "--out", str(self.out)]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
            main(args)
        self.assertEqual(err.exception.code, 2)
        with redirect_stdout(StringIO()):
            main(args + ["--score-only"])
        self.assertFalse((self.out / "models").exists())
        cleaned = pd.read_csv(self.out / "cleaned_dataset.csv")
        self.assertNotIn(TARGET, cleaned)
        self.assertEqual(cleaned.CE_readiness_score.notna().sum(), 90)

    def test_training_error_reaches_the_caller(self):
        data = demo_survey()
        data[TARGET] = "Low Adoption"
        data.to_csv(self.path, index=False)
        with redirect_stdout(StringIO()), self.assertRaisesRegex(ValueError, "two classes"):
            main(["--survey", str(self.path), "--out", str(self.out)])
