import unittest

import pandas as pd

from pavement_analytics.climate import FEATURES
from pavement_analytics.original.era5 import STAT_COLUMNS
from pavement_analytics.report_guide import climate_guide, feature_guide, score_guide


class ReportGuideTests(unittest.TestCase):
    def test_formulas_cover_worker_output_and_preserve_column_names(self):
        interval = [name + '_1980_present' for _, name in STAT_COLUMNS]
        interval_html = climate_guide(interval)
        self.assertNotIn('No calculation recorded', interval_html)
        for name in interval:
            self.assertIn('<td>' + name + '</td>', interval_html)
        self.assertIn('Defaults θ = 10, τ = 24', interval_html)
        self.assertIn('S°F(t+12 h)', interval_html)
        self.assertIn('20 years, minimum available span 10 years', interval_html)
        self.assertIn('6.26 × log₁₀(Hlow+25)', interval_html)
        self.assertIn('− 15.14 × log₁₀(Hhigh+25)', interval_html)
        self.assertNotIn('No calculation recorded', climate_guide(FEATURES, original=False))

    def test_existing_source_has_no_attributed_worker_formulas(self):
        html = climate_guide(['era5_air_mean_c', '<custom>'], original=False, existing=True)
        self.assertEqual(html.count('No calculation recorded'), 2)
        self.assertIn('&lt;custom&gt;', html)
        self.assertNotIn('mean(A)', html)
        self.assertIn('No admitted', climate_guide([]))

    def test_guide_uses_selected_material_predictions_and_interval_weights(self):
        row = dict(material='example', target='DetRatePerYear', target_kind='signed_pci_rate',
                   candidate='regression', holdout_rmse=2.01, baseline_rmse=2.68,
                   rmse_skill=.25, holdout_r2=.1)
        predictions = pd.DataFrame({
            'material': ['example', 'example', 'other', 'example'],
            'target': ['DetRatePerYear', 'DetRatePerYear', 'DetRatePerYear', 'family'],
            'actual': [-1., -3., 800., 100.], 'prediction': [0., 0., 800., 100.],
            'weight': [3., 1., 1., 10.]})
        html = score_guide([row], predictions)
        self.assertIn('25.0%', html)
        self.assertIn('<td>-1.500</td><td>0.866</td><td>75.0%</td><td>75.0%</td>', html)
        self.assertNotIn('Weighted SD of observed rate', score_guide([row]))
        self.assertNotIn('Annual PCI change on held-out sites', score_guide([]))

    def test_feature_admission_counts_only_active_material(self):
        guide = feature_guide({'task_mode': 'original_pipeline'}, ['field_a', 'field_b'], ['field_b', 'field_c'])
        self.assertIn('2 admitted predictors for this material, including 1 climate', guide)
        self.assertIn('per-material feature audit', guide)
        self.assertIn('730-day pair carries twice the weight', guide)
        self.assertIn('<code>IntervalYears</code>', guide)
        self.assertIn('<code>delta_days</code>', guide)
        study = feature_guide({}, ['field'], [])
        self.assertIn('covariate_audit.csv', study)
        self.assertNotIn('730-day pair', study)
