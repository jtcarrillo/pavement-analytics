"""Regression lift curves and per-candidate report summaries."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pavement_analytics.report_lift import _curve, lift_chart, prediction_curves


class RegressionLiftTest(unittest.TestCase):
    def test_lift_sorts_by_prediction_preserves_ties_and_uses_saved_weights(self):
        samples = pd.DataFrame({"actual": [0, 20, 4, 4], "prediction": [5, -1, 5, -1],
                                "weight": [1, 3, 1, 1]})
        self.assertEqual(_curve(samples), [(2, -1, 16), (2, 5, 2)])
        self.assertEqual(_curve(samples.sample(frac=1, random_state=1)), _curve(samples))
        self.assertIsNone(_curve(samples, expected_rows=5))
        self.assertIsNone(_curve(samples.assign(weight=0)))
        self.assertIsNone(_curve(samples.assign(row_id=[0, 1, 1, 0])))
        single = _curve(samples.assign(prediction=2.5))
        self.assertEqual(len(single), 1)
        self.assertIn("no information about ranking", lift_chart(("Holdout", single), "points"))
        large = pd.DataFrame({"prediction": np.arange(100), "actual": np.arange(100), "weight": 1.})
        self.assertEqual(len(_curve(large)), 20)

    def test_oof_uses_exact_candidate_and_predictor_set_and_falls_back_for_incomplete_models(self):
        base = pd.DataFrame({"row_id": [0, 1, 2], "actual": [0, 1, 2], "weight": [1., 1., 1.],
                             "candidate": "model_a", "feature_set": "all", "prediction": [1, 2, 3]})
        comparisons = base.assign(prediction=0)
        legacy = base[["row_id", "actual", "prediction", "weight"]].assign(nonclimate_prediction=-1)
        summary = {"development_rows": 3, "holdout_rows": 3,
                   "candidate": "model_a", "nonclimate_candidate": "model_b"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"oof_predictions.csv"
            pd.concat([base, base.iloc[:1].assign(candidate="model_b", feature_set="nonclimate")]).to_csv(
                path, index=False)
            curves = prediction_curves(path, comparisons, legacy, summary)
            self.assertEqual(curves[("model_a", "all")][0], "Out-of-fold")
            self.assertEqual(curves[("model_b", "nonclimate")], ("Holdout", [(3, -1, 1)]))
            path.unlink()
            curves = prediction_curves(path, comparisons, legacy, summary)
            self.assertEqual(curves[("model_a", "all")], ("Holdout", [(3, 0, 1)]))
            self.assertEqual(curves[("model_b", "nonclimate")][0], "Holdout")

    def test_card_compares_candidates_on_shared_targets_without_combining_raw_losses(self):
        from pavement_analytics.study_reporting import _model_report_card

        rows = []
        for candidate, gains in (("A", [.4, -.2]), ("B", [.25, -.1]), ("C", [.9, None])):
            for i, (target, metric, gain) in enumerate(zip(("rate", "thermal"), ("rmse", "mae"), gains)):
                rows.append({"candidate": candidate, "target": target, "display_target": target,
                             "feature_set": "all", "metric": metric, "is_baseline": False,
                             "holdout_skill": gain, "holdout_" + metric: i + 1})
        result = _model_report_card(rows)
        self.assertIn("A had lower holdout error on 1, tied on 0, and higher error on 1", result)
        self.assertIn("<td>A</td><td>2 / 2</td><td>1</td><td>10.0%</td>", result)
        self.assertIn("<td>C</td><td>1 / 2</td>", result)


if __name__ == "__main__":
    unittest.main()
