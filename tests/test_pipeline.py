
"""ArgumentScope automated validation tests."""

import json
import sys
import unittest
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ArgumentScopeTests(unittest.TestCase):

    def test_inference_dry_run(self):

        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "run_experiment.py"),
                "--dry-run"
            ],
            capture_output=True,
            text=True,
            check=True
        )

        self.assertIn(
            "DRY RUN SUCCESSFUL",
            result.stdout
        )

    def test_quantitative_reproducibility(self):

        with tempfile.TemporaryDirectory() as temp:

            output = Path(temp)

            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "analyze_results.py"),
                    "--output", str(output)
                ],
                check=True,
                capture_output=True,
                text=True
            )

            summary = json.loads(
                (output / "summary.json").read_text()
            )

            expected = {
                "completed_trials": 96,
                "correct_choices": 53,
                "accuracy_pct": 100 * 53 / 96,
                "argument_B_selection_pct": 100 * 83 / 96,
                "position_gap_pp": 100 * 35 / 48,
                "RSS_pp": -100 * 4 / 24,
                "order_reversal_pct": 100 * 39 / 48,
                "order_consistency_pct": 18.75,
                "stance_reversal_pct": 100 * 4 / 24,
                "both_orders_correct": 7,
                "both_orders_wrong": 2
            }

            for metric, value in expected.items():

                with self.subTest(metric=metric):

                    self.assertAlmostEqual(
                        summary[metric],
                        value,
                        places=6
                    )

            original = pd.read_csv(
                ROOT / "results/exp01_bootstrap_ci.csv"
            ).set_index("metric").sort_index()

            reproduced = pd.read_csv(
                output / "bootstrap_ci.csv"
            ).set_index("metric").sort_index()

            self.assertEqual(
                original.index.tolist(),
                reproduced.index.tolist()
            )

            np.testing.assert_allclose(
                original[
                    ["ci_95_lower", "ci_95_upper"]
                ].values,
                reproduced[
                    ["ci_95_lower", "ci_95_upper"]
                ].values,
                atol=1e-6,
                rtol=0
            )

    def test_partial_run(self):

        with tempfile.TemporaryDirectory() as temp:

            folder = Path(temp)

            source = pd.read_csv(
                ROOT / "results/"
                "exp01_original_scored_choices_recovered.csv"
            )

            partial = folder / "partial.csv"

            source.head(2).to_csv(
                partial,
                index=False
            )

            command = [
                sys.executable,
                str(ROOT / "analyze_results.py"),
                "--responses", str(partial),
                "--output", str(folder / "analysis")
            ]

            rejected = subprocess.run(
                command,
                capture_output=True,
                text=True
            )

            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("Incomplete run", rejected.stderr)

            subprocess.run(
                command + ["--allow-partial"],
                check=True,
                capture_output=True,
                text=True
            )

            summary = json.loads(
                (
                    folder / "analysis/summary.json"
                ).read_text()
            )

            self.assertEqual(
                summary["completed_trials"], 2
            )

            self.assertFalse(
                summary["complete_factorial_design"]
            )

            self.assertNotIn("RSS_pp", summary)
            self.assertNotIn("position_gap_pp", summary)


if __name__ == "__main__":
    unittest.main()
