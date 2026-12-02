import unittest

from pavement_analytics.report_diagnostics import diagnostics_panels


class DiagnosticsPanelsTest(unittest.TestCase):
    def test_routes_stage_task_and_field_findings_once(self):
        audit = {
            'task_mode': 'original_pipeline',
            'input_rejections': {'invalid_pci': 4},
            'pipeline_warnings': [
                {'stage': '01_split', 'code': 'INPUT_EXCLUDED', 'count': 4},
                {'stage': '04_climate_AC_AAC_ACC', 'code': 'CLIMATE_MISSING', 'count': 7},
                {'stage': 'Pipeline', 'code': 'OTHER_WARNING', 'count': None},
            ],
            'stages': {'03_location_rate_PCC': 'failed'},
        }
        summary = {'material': 'PCC', 'target': 'level_thermal', 'original_target': 'family_thermal',
                   'display_target': '61 & 63 deduct', 'candidate_failure_count': 3}
        models = [{'material': 'PCC', 'target': 'family_thermal', 'candidate': 'one', 'feature_set': 'all',
                   'comparison_status': 'timed_out'}]
        findings = {'APC': [('Warning', 'APC · weather', 'Missing feature values', 2, 'rows', 'Blank field.')]}
        panels = diagnostics_panels(audit, [summary], models, findings)
        self.assertEqual(set(panels), {'', 'PCC', 'APC', 'AC_AAC_ACC'})
        self.assertIn('PCI missing, nonnumeric or outside', panels[''])
        self.assertIn('Other pipeline warning', panels[''])
        self.assertNotIn('Input inspections excluded', ''.join(panels.values()))
        self.assertIn('Climate coverage (1)', panels['AC_AAC_ACC'])
        self.assertIn('Missing climate observations', panels['AC_AAC_ACC'])
        self.assertIn('Stage failed', panels['PCC'])
        self.assertIn('61 &amp; 63 deduct', panels['PCC'])
        self.assertIn('<td>Model failure or timeout</td><td>2</td>', panels['PCC'])
        self.assertIn('Errors · 3 findings', panels['PCC'])
        self.assertIn('Missing values (1)', panels['APC'])
        for issue in ('Missing climate observations', 'Stage failed', 'Other pipeline warning', 'Blank field.'):
            self.assertEqual(''.join(panels.values()).count(issue), 1)

    def test_missing_coverage_and_unknown_material_are_explicit(self):
        audit = {
            'predictors': [{'column': '04_climate_PCC', 'disposition': 'KEEP', 'kind': 'numeric', 'invalid_rows': 8}],
            'observations': {'targets': [{'material': 'PCC', 'target': 'level_thermal',
                                          'reasons': {'family_not_exported': 4}}]},
        }
        panels = diagnostics_panels(audit, [], [], {})
        self.assertIn('Invalid covariate values', panels[''])
        self.assertNotIn('Invalid covariate values', panels['PCC'])
        self.assertIn('Row-level checks unavailable', panels['PCC'])
        self.assertIn('Deduct family missing', panels['PCC'])
        self.assertNotIn('Deduct family missing', panels[''])
        panels = diagnostics_panels({}, [], [], {'APC': []})
        self.assertIn('No errors or warnings', panels['APC'])
        self.assertNotIn('Row-level checks unavailable', panels['APC'])
