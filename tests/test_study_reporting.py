from pathlib import Path
import re
import unittest

import numpy as np
import pandas as pd

from temp_support import temporary_directory
from pavement_analytics.security import SafeError
from pavement_analytics.study_reporting import build_study_report


class StudyReportingTests(unittest.TestCase):
    def setUp(self):
        self.temp = temporary_directory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.target = 'family_example'
        self.task = self.out / 'materials/AC' / self.target
        self.task.mkdir(parents=True)
        self.predictions = pd.DataFrame({
            'row_id': [1, 2, 3], 'group_id': ['private_group_1', 'private_group_2', 'private_group_2'],
            'actual': [0., 6., 12.], 'prediction': [0., 4., 10.], 'baseline_prediction': [2., 2., 2.],
            'nonclimate_prediction': [2., 4., 4.], 'weight': [1., .5, .5]})
        self.predictions.to_csv(self.task / 'holdout_predictions.csv', index=False)
        pd.DataFrame({
            'feature': ['climate_temp', 'age', 'all_climate'],
            'kind': ['feature', 'feature', 'climate_block'], 'is_climate': [True, False, True],
            'importance_mean': [2., .5, 3.], 'importance_std': [.2, .1, .3],
            'repeats': [5, 5, 5], 'reliable': [True, True, True]
        }).to_csv(self.task / 'importance.csv', index=False)
        pd.DataFrame({'candidate': ['rf_2', 'median'], 'feature_set': ['all', 'all'],
                      'cv_mae': [1., 4.], 'cv_mae_std': [.1, .2], 'cv_rmse': [2., 5.],
                      'cv_wins_vs_baseline': [5, 0]}).to_csv(self.task / 'leaderboard.csv', index=False)
        self.summary = {'material': 'AC', 'target': self.target, 'status': 'modeled', 'candidate': 'rf_2',
                        'holdout_mae': 99., 'baseline_mae': 100., 'mae_skill': .01,
                        'valid_target_rows': 20, 'valid_target_groups': 7, 'nonzero_fraction': .8,
                        'importance_reliable': True}

    def test_recomputes_metrics_and_consolidates_without_exposing_groups_in_html(self):
        self.summary['holdout_rmse'] = 99.
        build_study_report(self.out, [self.summary], {})
        summary = pd.read_csv(self.out / 'target_summary.csv').iloc[0]
        self.assertAlmostEqual(summary.holdout_mae, 1.)
        self.assertAlmostEqual(summary.holdout_rmse, np.sqrt(2.))
        self.assertAlmostEqual(summary.baseline_rmse, np.sqrt(31.))
        self.assertAlmostEqual(summary.baseline_mae, 4.5)
        self.assertAlmostEqual(summary.holdout_target_mean, 4.5)
        self.assertAlmostEqual(summary.holdout_target_median, 0.)
        self.assertAlmostEqual(summary.mae_skill, 1 - 1 / 4.5)
        self.assertAlmostEqual(summary.nonclimate_mae, 3.5)
        self.assertAlmostEqual(summary.climate_added_skill, 1 - 1 / 3.5)
        self.assertEqual(summary.holdout_rows, 3)
        self.assertEqual(summary.holdout_groups, 2)
        importance = pd.read_csv(self.out / 'feature_importance.csv')
        self.assertAlmostEqual(importance.iloc[0].baseline_relative_importance, 2 / 4.5)
        self.assertEqual(len(pd.read_csv(self.out / 'model_leaderboard.csv')), 2)
        predictions = pd.read_csv(self.out / 'predictions.csv')
        self.assertEqual(len(predictions), 3)
        self.assertIn('private_group_1', set(predictions.group_id))
        html = (self.out / 'dashboard.html').read_text()
        self.assertNotIn('private_group_', html)
        self.assertIn('Observed deduct-family total', html)
        self.assertNotIn('points/year', html)
        self.assertIn('Permuting the whole climate block', html)
        self.assertIn('climate_temp [climate]', html)
        self.assertIn('repeat standard deviation, not confidence intervals', html)
        self.assertIn('not causal impact', html)
        self.assertIn('@media print', html)
        self.assertIn('table-layout:fixed', html)
        self.assertNotIn('https://', html)
        self.assertNotIn('<script', html)
        overview = html.split('Which deduct families are most predictable?</h2>', 1)[1].split('</section>', 1)[0]
        self.assertIn('Weighted holdout RMSE', overview)
        self.assertIn('<td>1.414</td>', overview)
        detail = html.split('<section class="target">', 1)[1]
        self.assertIn('Weighted holdout RMSE', detail)
        self.assertIn('<td>1.414</td>', detail)

    def test_exploration_uses_eligible_rows_once_and_renders_missing_values(self):
        data = pd.DataFrame({"x": [1, 2, 3, 4], "category": ["<tag>", "A", "A", None],
                             "level": [4, 3, 2, 1], "constant": [0, 0, 0, 0],
                             "near_constant": [7., 7., 7., np.nextafter(7., 8.)]})
        coords = pd.DataFrame({"latitude": [0, 0, 2, 100], "longitude": [3, 3, 4, 4]})
        build_study_report(self.out, [self.summary], {},
                           surfaces=[("AC", data, ["x", "category", "near_constant"], ["level", "constant"], coords)])
        html = (self.out / "dashboard.html").read_text()
        sections = ["associations", "distributions", "locations", "top-models", "top-impact", "other-models",
                    "insights", "errors-warnings"]
        positions = [html.index(f'<section id="{name}">') for name in sections]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('title="4 complete pairs">-1.00<', html)
        self.assertIn('title="4 complete pairs">—<', html)
        self.assertIn("3 of 4 modeling rows mapped to 2 distinct locations", html)
        self.assertIn("1 row lacks valid coordinates", html)
        self.assertIn("Histogram of constant", html)
        self.assertIn("&lt;tag&gt;", html)
        self.assertNotIn("<tag>", html)
        self.assertIn("3 observed · 1 missing", html)

    def test_errors_and_warnings_identify_data_issues_without_raw_values(self):
        data = pd.DataFrame({
            "weather": [1., np.nan, np.inf, 7., np.nan],
            "family_total": [2., 3., "private_invalid_target", "", 1.],
            "flat": [3.] * 5,
            "group_id": ["private_group_x"] * 5,
        })
        coords = pd.DataFrame({"latitude": [0., 0., 0., 95., None], "longitude": [1.] * 5})
        surfaces = iter([("AC", data, ["weather", "flat"], ["family_total"], coords)])
        build_study_report(self.out, [self.summary], {}, surfaces=surfaces)
        html = (self.out / "dashboard.html").read_text()
        diagnostics = html.split('<section id="errors-warnings"><h2>Errors and warnings</h2>')[1]
        self.assertIn('href="#errors-warnings"', html)
        self.assertNotIn('<section id="', diagnostics)
        issue_rows = re.findall(r"<tr>(.*?)</tr>", diagnostics)
        for scope, finding, count in [
            ("AC · weather", "Missing feature values", 2),
            ("AC · weather", "Invalid numeric values", 1),
            ("AC · family_total", "Missing target values", 1),
            ("AC · family_total", "Invalid numeric values", 1),
            ("AC · flat", "Constant feature", None),
            ("AC", "Missing coordinates", 1),
            ("AC", "Invalid coordinates", 1),
        ]:
            with self.subTest(scope=scope, finding=finding):
                matching = [row for row in issue_rows if f"<td>{scope}</td>" in row
                            and f"<td>{finding}</td>" in row]
                self.assertEqual(len(matching), 1)
                if count is not None:
                    self.assertIn(f"<td>{count}</td>", matching[0])
        self.assertNotIn("private_group_x", diagnostics)
        self.assertNotIn("private_invalid_target", diagnostics)

    def test_clean_data_and_older_runs_distinguish_check_coverage(self):
        frame = pd.DataFrame({"x": [1, 2, 3], "y": [2, 3, 4]})
        coords = pd.DataFrame({"latitude": [0.] * 3, "longitude": [1.] * 3})
        build_study_report(self.out, [self.summary], {}, surfaces=[("AC", frame, ["x"], ["y"], coords)])
        clean = (self.out / "dashboard.html").read_text().split('<section id="errors-warnings">')[1]
        self.assertIn("No errors or warnings", clean)
        self.assertNotIn("Row-level checks unavailable", clean)

        build_study_report(self.out, [self.summary], {})
        historical = (self.out / "dashboard.html").read_text().split('<section id="errors-warnings">')[1]
        self.assertIn("Row-level checks unavailable", historical)

    def test_top_five_use_cv_skill_and_exact_model_impact_across_predictor_sets(self):
        rows = [{"candidate": f"model{i}", "family": "elastic_net", "feature_set": "all",
                 "comparison_status": "completed", "cv_mae_skill": i / 10,
                 "holdout_rmse": i + 1, "holdout_mae": i} for i in range(6)]
        rows.append({**rows[-1], "feature_set": "nonclimate", "cv_mae_skill": -.1})
        pd.DataFrame(rows).to_csv(self.task / "candidate_comparisons.csv", index=False)
        pd.DataFrame([{**r, "feature": r["candidate"] + "_" + r["feature_set"], "kind": "feature",
                       "metric": "mae", "importance_mean": .5} for r in rows]).to_csv(
                           self.task / "candidate_importance.csv", index=False)
        build_study_report(self.out, [self.summary], {})
        html = (self.out / "dashboard.html").read_text()
        top = html.split('<section id="top-models">')[1].split("</section>")[0]
        impact = html.split('<section id="top-impact">')[1].split("</section>")[0]
        others = html.split('<section id="other-models">')[1].split("</section>")[0]
        self.assertEqual(top.count("<tr>"), 6)
        self.assertLess(top.index("model5"), top.index("model2"))
        self.assertNotIn("model0", top)
        self.assertIn("model5_all", impact)
        self.assertNotIn("model5_nonclimate", impact)
        self.assertIn("model5_nonclimate", others)
        self.assertIn("model0_all", others)

    def test_ranked_models_use_exact_weighted_holdout_scores_and_observations(self):
        comparisons = [{"candidate": "tree", "feature_set": feature_set, "comparison_status": "completed",
                        "holdout_rows": 3, "cv_mae_skill": .9, "holdout_r2": .123,
                        "holdout_mae": 8, "holdout_rmse": 9}
                       for feature_set in ("all", "nonclimate")]
        comparisons.extend([{**comparisons[0], "candidate": "partial"},
                            {**comparisons[0], "candidate": "no_export"}])
        pd.DataFrame(comparisons).to_csv(self.task / "candidate_comparisons.csv", index=False)
        # Distinct predictor sets for one candidate must retain their own prediction errors.
        held = pd.DataFrame({"row_id": [1, 2, 3], "actual": [0., 2., 8.], "weight": [1., 3., 1.],
                             "candidate": "tree", "feature_set": "all", "prediction": [0., 2., 8.]})
        pd.concat([held, held.assign(feature_set="nonclimate", prediction=2.8),
                   held.iloc[:1].assign(candidate="partial")]).to_csv(
                       self.task / "candidate_predictions.csv", index=False)
        build_study_report(self.out, [self.summary], {})
        html = (self.out / "dashboard.html").read_text()
        section = lambda name: html.split(f'<section id="{name}">')[1].split("</section>")[0]
        top = section("top-models")
        self.assertIn('Holdout R²', top)
        self.assertIn('Target mean', top)
        self.assertIn('Target median', top)
        def cells(*values):
            return ''.join('<td>' + value + '</td>' for value in values)
        self.assertIn(cells("tree", "all", "90.0%", "0.000", "0.000", "1.000", "2.800", "2.000"), top)
        self.assertIn(cells("tree", "nonclimate", "90.0%", "2.713", "2.080", "0.000", "2.800", "2.000"), top)
        # Saved comparison scores remain usable when a candidate export is absent or truncated.
        for name in ("partial", "no_export"):
            self.assertIn(cells(name, "all", "90.0%", "9.000", "8.000", "0.123", "—", "—"), top)
        self.assertIn(cells("0.000", "0.000", "1.000", "2.800", "2.000"), section("top-impact"))
        self.assertIn(cells("5.568", "4.500", "-0.253", "4.500", "0.000"), section("other-models"))

    def test_historical_summary_preserves_cv_metric_and_selected_r2_without_predictions(self):
        (self.task / 'holdout_predictions.csv').unlink()
        self.summary.update(holdout_r2=.25, holdout_rmse=8., holdout_mae=6.)
        build_study_report(self.out, [self.summary], {})
        html = (self.out / "dashboard.html").read_text()
        top = html.split('<section id="top-models">')[1].split("</section>")[0]
        self.assertIn('<td>rf_2</td><td>all</td><td>75.0%</td><td>8.000</td><td>6.000</td>'
                      '<td>0.250</td><td>—</td><td>—</td>', top)

    def test_constant_fractional_outcomes_have_undefined_r2(self):
        self.predictions["actual"] = 0.1
        self.predictions["weight"] = [1., 1., 1.]
        self.predictions.to_csv(self.task / "holdout_predictions.csv", index=False)
        build_study_report(self.out, [self.summary], {})
        scores = pd.read_csv(self.out / "target_summary.csv").iloc[0]
        self.assertTrue(pd.isna(scores.holdout_r2))
        self.assertAlmostEqual(scores.holdout_target_mean, .1)
        self.assertAlmostEqual(scores.holdout_target_median, .1)

    def _signed_rate_task(self):
        task = self.out / 'materials/PCC/DetRatePerYear'
        task.mkdir(parents=True)
        predictions = pd.DataFrame({
            'row_id': [1, 2, 3], 'group_id': ['rate_private_1', 'rate_private_2', 'rate_private_2'],
            'actual': [-4., -2., 0.], 'prediction': [-3., -2., -1.],
            'baseline_prediction': [-2., -2., -2.], 'nonclimate_prediction': [-2., -1., 0.],
            'weight': [1., 2., 1.]})
        predictions.to_csv(task / 'holdout_predictions.csv', index=False)
        pd.DataFrame({'feature': ['rate_weather'], 'kind': ['feature'], 'is_climate': [True],
                      'metric': ['rmse'], 'importance_mean': [2.], 'importance_std': [.2],
                      'repeats': [5], 'reliable': [True]}).to_csv(task / 'importance.csv', index=False)
        pd.DataFrame([{'family': 'random_forest', 'candidate': 'rf_20', 'feature_set': 'all',
                       'comparison_status': 'completed', 'cv_mae': 9., 'cv_rmse': 2.75,
                       'holdout_rmse': np.sqrt(.5), 'mae_skill': .5,
                       'climate_added_skill': .5, 'climate_added_rmse_skill': .42,
                       'importance_status': 'completed'}]).to_csv(task / 'family_summary.csv', index=False)
        return {'material': 'PCC', 'target': 'DetRatePerYear', 'original_target': 'DetRatePerYear',
                'target_kind': 'signed_pci_rate', 'target_units': 'PCI points/year',
                'selection_metric': 'mean_interval_weighted_cv_RMSE', 'cv_rmse': 2.75,
                'status': 'modeled', 'candidate': 'rf_20', 'valid_target_rows': 12,
                'valid_target_groups': 5, 'nonzero_fraction': 2 / 3, 'importance_reliable': True}

    def test_signed_rate_metrics_units_and_rankings_are_separate_from_deduct_totals(self):
        rate = self._signed_rate_task()
        build_study_report(self.out, [self.summary, rate],
                           {'task_mode': 'original_pipeline', 'metric_weighting': 'interval_days'})
        summary = pd.read_csv(self.out / 'target_summary.csv').set_index('target')
        row = summary.loc['DetRatePerYear']
        self.assertAlmostEqual(row.holdout_mae, .5)
        self.assertAlmostEqual(row.holdout_rmse, np.sqrt(.5))
        self.assertAlmostEqual(row.baseline_rmse, np.sqrt(2.))
        self.assertAlmostEqual(row.rmse_skill, .5)
        self.assertAlmostEqual(row.climate_added_rmse_skill, 1 - np.sqrt(.5) / np.sqrt(1.5))
        self.assertEqual(row.target_units, 'PCI points/year')
        self.assertEqual(row.baseline_kind, 'weighted_mean')
        self.assertEqual(row.selection_metric, 'mean_interval_weighted_cv_RMSE')
        self.assertAlmostEqual(row.cv_rmse, 2.75)
        importance = pd.read_csv(self.out / 'feature_importance.csv').set_index('target')
        self.assertEqual(importance.loc['DetRatePerYear', 'metric'], 'rmse')
        self.assertAlmostEqual(importance.loc['DetRatePerYear', 'baseline_relative_importance'], 2 / np.sqrt(2.))
        predictions = pd.read_csv(self.out / 'predictions.csv')
        self.assertEqual(predictions.loc[predictions.target.eq('DetRatePerYear'), 'prediction'].tolist(), [-3., -2., -1.])
        html = (self.out / 'dashboard.html').read_text()
        rate_overview = html.split('<h2>Signed PCI rate models</h2>', 1)[1].split('</section>', 1)[0]
        deduct_overview = html.split('<h2>Which deduct families are most predictable?</h2>', 1)[1].split('</section>', 1)[0]
        self.assertIn('DetRatePerYear', rate_overview)
        self.assertNotIn('family_example', rate_overview)
        self.assertNotIn('DetRatePerYear', deduct_overview)
        self.assertIn('training-derived weighted mean', rate_overview)
        self.assertIn('training-derived median', deduct_overview)
        self.assertIn('Weighted holdout RMSE', rate_overview)
        self.assertIn('<td>0.707</td>', rate_overview)
        self.assertIn('Observed PCI rate (points/year)', html)
        self.assertIn('negative values mean deterioration', html)
        self.assertIn('(PCI_end − PCI_start) × 365 / delta_days', html)
        self.assertIn('Top predictors (RMSE increase / baseline RMSE)', html)
        self.assertIn('Top predictors (MAE increase / baseline MAE)', html)
        self.assertIn('CV weighted RMSE', html)
        self.assertIn('<td>2.750</td>', html)
        self.assertIn('Adding climate changed holdout RMSE', html)
        self.assertNotIn('rate_private_', html)

    def test_rate_only_report_uses_exact_target_name_fallback_without_deduct_ranking(self):
        rate = self._signed_rate_task()
        del rate['target_kind']
        build_study_report(self.out, [rate], {'task_mode': 'original_pipeline', 'metric_weighting': 'interval_days'})
        html = (self.out / 'dashboard.html').read_text()
        self.assertIn('<title>Pavement target predictability study</title>', html)
        self.assertIn('Signed PCI rate models', html)
        self.assertNotIn('Which deduct families are most predictable?', html)
        self.assertNotIn('Predictors across deduct families', html)
        self.assertNotIn('Observed deduct-family total', html)
        self.assertNotIn('Two-stage conditional-mean diagnostics', html)

    def test_failed_candidate_statuses_survive_consolidation_and_are_visible(self):
        leaders = pd.read_csv(self.task/'leaderboard.csv')
        leaders['candidate_status'] = 'completed'
        failed = pd.DataFrame([{'candidate': 'unavailable', 'feature_set': 'all',
                                'cv_mae': np.nan, 'candidate_status': 'unavailable',
                                'error_code': 'MODEL_DEPENDENCY_UNAVAILABLE', 'family': 'generated'}])
        pd.concat([leaders, failed], ignore_index=True).to_csv(self.task/'leaderboard.csv', index=False)
        self.summary.update(candidate_failure_count=1, candidate_unavailable_count=1,
                            candidate_registry_version=1, candidate_family='random_forest')
        build_study_report(self.out, [self.summary], {})
        combined = pd.read_csv(self.out/'model_leaderboard.csv')
        self.assertEqual(combined.loc[combined.candidate.eq('unavailable'), 'candidate_status'].iloc[0], 'unavailable')
        self.assertIn('MODEL_DEPENDENCY_UNAVAILABLE', set(combined.error_code.dropna()))
        self.assertIn('Candidate attempts with errors:', (self.out/'dashboard.html').read_text())
        self.assertEqual(pd.read_csv(self.out/'target_summary.csv').candidate_registry_version.iloc[0], 1)

    def test_rank_uses_skill_not_raw_mae_and_preserves_skipped_slots(self):
        second = self.out / 'materials/PCC/family_other'
        second.mkdir(parents=True)
        pd.DataFrame({'actual': [100., 200.], 'prediction': [110., 190.],
                      'baseline_prediction': [0., 0.], 'weight': [1., 1.]}).to_csv(
                          second / 'holdout_predictions.csv', index=False)
        other = {'material': 'PCC', 'target': 'family_other', 'status': 'modeled'}
        skipped = {'material': 'APC', 'target': 'family_none', 'status': 'no_valid_target'}
        build_study_report(self.out, [self.summary, other, skipped], {})
        table = pd.read_csv(self.out / 'target_summary.csv')
        self.assertEqual(table.target.tolist(), ['family_other', 'family_example', 'family_none'])
        self.assertTrue(pd.isna(table.iloc[2].holdout_mae))
        html = (self.out / 'dashboard.html').read_text()
        self.assertIn('no_valid_target', html)
        self.assertIn('Feature rankings are exploratory', html)

    def test_literal_na_group_names_preserve_identity_and_group_support(self):
        groups = ['NA', 'N/A', 'NULL']
        self.predictions['group_id'] = groups
        self.predictions.to_csv(self.task / 'holdout_predictions.csv', index=False)
        build_study_report(self.out, [self.summary], {})
        row = pd.read_csv(self.out / 'target_summary.csv').iloc[0]
        self.assertEqual(row.holdout_groups, 3)
        self.assertAlmostEqual(row.holdout_mae, 1.)
        self.assertTrue(pd.isna(row.cv_mae))
        predictions = pd.read_csv(self.out / 'predictions.csv', keep_default_na=False)
        self.assertEqual(predictions.group_id.tolist(), groups)

    def test_zero_baseline_and_constant_holdout_are_undefined_not_perfect(self):
        self.predictions['actual'] = 0.
        self.predictions['prediction'] = 0.
        self.predictions['baseline_prediction'] = 0.
        self.predictions['nonclimate_prediction'] = 0.
        self.predictions.to_csv(self.task / 'holdout_predictions.csv', index=False)
        build_study_report(self.out, [self.summary], {})
        row = pd.read_csv(self.out / 'target_summary.csv').iloc[0]
        self.assertTrue(pd.isna(row.mae_skill))
        self.assertTrue(pd.isna(row.holdout_r2))
        self.assertTrue(pd.isna(row.climate_added_skill))
        self.assertTrue(pd.read_csv(self.out / 'feature_importance.csv').baseline_relative_importance.isna().all())

    def test_chart_caps_points_but_export_keeps_every_prediction(self):
        pd.concat([self.predictions] * 300, ignore_index=True).to_csv(self.task / 'holdout_predictions.csv', index=False)
        build_study_report(self.out, [self.summary], {})
        html = (self.out / 'dashboard.html').read_text()
        self.assertEqual(html.count('<circle '), 600)
        self.assertIn('600 of 900 holdout points shown', html)
        self.assertEqual(len(pd.read_csv(self.out / 'predictions.csv')), 900)

    def test_html_escaping_and_path_guards(self):
        self.summary['candidate'] = '<img src=x onerror=alert(1)>'
        importance = pd.read_csv(self.task / 'importance.csv')
        importance.loc[0, 'feature'] = '<svg onload=alert(1)>'
        importance.to_csv(self.task / 'importance.csv', index=False)
        build_study_report(self.out, [self.summary], {'features': ['<script>']})
        html = (self.out / 'dashboard.html').read_text()
        self.assertNotIn('<img', html)
        self.assertNotIn('<script>', html)
        self.assertNotIn('<svg onload', html)
        self.assertIn('&lt;img', html)
        self.assertIn('&lt;svg', html)
        with self.assertRaisesRegex(SafeError, 'INVALID_REPORT_TASK'):
            build_study_report(self.out, [{**self.summary, 'target': '../escape'}], {})
        with self.assertRaisesRegex(SafeError, 'DUPLICATE_REPORT_TASK'):
            build_study_report(self.out, [self.summary, self.summary], {})
        (self.out / 'target_summary.csv').unlink()
        (self.out / 'target_summary.csv').symlink_to(self.task / 'holdout_predictions.csv')
        with self.assertRaisesRegex(SafeError, 'SYMLINK_PATH_FORBIDDEN'):
            build_study_report(self.out, [self.summary], {})

    def test_empty_study_and_invalid_saved_predictions(self):
        build_study_report(self.out, [], {})
        for filename in ['target_summary.csv', 'feature_importance.csv', 'model_leaderboard.csv', 'predictions.csv']:
            self.assertTrue(pd.read_csv(self.out / filename).empty)
        self.assertIn('No target tasks were recorded', (self.out / 'dashboard.html').read_text())
        self.predictions.loc[0, 'weight'] = -1
        self.predictions.to_csv(self.task / 'holdout_predictions.csv', index=False)
        with self.assertRaisesRegex(SafeError, 'INVALID_STUDY_REPORT_PREDICTIONS'):
            build_study_report(self.out, [self.summary], {})

    def test_climate_coverage_and_section_grouping_are_visible_without_private_provenance(self):
        audit = {'observations': {'accounting': {'input_rows': 30, 'accepted_rows': 25, 'rejected_rows': 5}},
                 'climate': {'mode': 'existing', 'rows': 25, 'eligible_rows': 20,
                             'lookback_days': 365, 'historical_window_verified': False,
                             'counts': {'missing_location': 2, 'incomplete_hourly_coverage': 3},
                             'requests': ['private_location_request'],
                             'location_sources': ['private_location_source']},
                 'partition': {'grouping': 'section_identity'},
                 'model_rows': 20, 'excluded_climate_rows': 5}
        build_study_report(self.out, [self.summary], audit)
        html = (self.out / 'dashboard.html').read_text()
        self.assertIn('Incomplete hourly climate coverage', html)
        self.assertIn('Rows with complete eligible climate', html)
        self.assertIn('<td>Input inspections</td><td>30</td>', html)
        self.assertIn('<td>Accepted inspections</td><td>25</td>', html)
        self.assertIn('not independently verified', html)
        self.assertIn('does not establish performance', html)
        self.assertNotIn('private_location', html)

    def test_climate_grouping_and_constant_development_scope_remain_explicit(self):
        self.summary.update(status='constant_target', constant_target_scope='development',
                            candidate='median', importance_reliable=False)
        build_study_report(self.out, [self.summary], {'partition': {
            'grouping': 'climate_location', 'declared_groups': 15, 'validation_groups': 8}})
        html = (self.out / 'dashboard.html').read_text()
        self.assertIn('Groups joined by shared ERA5 grid locations', html)
        self.assertIn('Declared groups: 15', html)
        self.assertIn('Final validation groups: 8', html)
        self.assertIn('constant in the development data', html)
        self.assertIn('which may have different values', html)
        row = pd.read_csv(self.out / 'target_summary.csv').iloc[0]
        self.assertEqual(row.constant_target_scope, 'development')

    def test_sparsity_flag_is_descriptive_and_uses_strict_five_percent_threshold(self):
        for prevalence, expected in [(0., True), (.049, True), (.05, False), (.8, False)]:
            with self.subTest(prevalence=prevalence):
                self.summary['nonzero_fraction'] = prevalence
                build_study_report(self.out, [self.summary], {})
                row = pd.read_csv(self.out / 'target_summary.csv').iloc[0]
                self.assertEqual(bool(row.mostly_zero_target), expected)
                html = (self.out / 'dashboard.html').read_text()
                self.assertEqual('Mostly zero target:' in html, expected)
                self.assertIn('not an accuracy judgment', html)
                self.assertIn('Comparing many targets on this holdout is exploratory', html)
                self.assertIn('additional independent data', html)



class RegionalExplorationTests(unittest.TestCase):
    def test_single_surface_offers_field_selection_and_gallery_without_duplicate_plots(self):
        from pavement_analytics.report_exploration import exploration_sections
        from pavement_analytics.report_navigation import render_dashboard

        frame = pd.DataFrame({"x": [1, 2], "y": [2, 3], "z": [9, 11]})
        coords = pd.DataFrame({"latitude": [30, 30], "longitude": [2, 2]})
        surfaces = [("APC", frame, ["x"], ["y", "z"], coords)]
        association, histograms, _ = exploration_sections(surfaces)
        self.assertNotIn("<summary>APC", association + histograms)
        self.assertIn("Field type <select><option>Target</option><option>Feature</option>", histograms)
        self.assertIn("Target <select><option>y</option><option>z</option>", histograms)
        self.assertIn("<option>Compare all target distributions</option>", histograms)
        self.assertEqual(histograms.count("Histogram of y"), 1)
        html = render_dashboard("Test", "", {"fields": ("Fields", {"APC": histograms})}, ["APC"])
        self.assertIn(".gallery-picker:has(>label>select>option:last-child:checked)>[data-choice]{display:block}", html)

    def test_maps_are_independent_and_use_common_bins_and_constant_marker_size(self):
        from pavement_analytics.report_exploration import exploration_sections

        # +180 and -180 specify one location; a point across the date line stays in the same panel.
        locations = [(11., 180.)]*8 + [(11., -180.)]*2 + [(11., 179.)] + [(33., -87.), (55., 5.)]
        coords = pd.DataFrame(locations, columns=["latitude", "longitude"])
        frame = pd.DataFrame({"x": range(len(coords)), "y": range(len(coords))})
        surfaces = [("APC", frame, ["x"], ["y"], coords),
                    ("PCC", frame.iloc[:2], ["x"], ["y"], coords.iloc[:2])]
        matrices, distributions, maps = exploration_sections(surfaces, labels={"y": "7 <deduct>"})
        self.assertIn("7 &lt;deduct&gt;", matrices)
        self.assertIn("Histogram of 7 &lt;deduct&gt;", distributions)
        self.assertIn("13 of 13 modeling rows mapped to 4 distinct locations", maps)
        self.assertIn("2 of 2 modeling rows mapped to 1 distinct location", maps)
        self.assertIn("North America &amp; North Atlantic", maps)
        self.assertIn("Europe, Africa &amp; western Asia", maps)
        self.assertIn("Pacific &amp; Alaska · 11 rows · 2 locations", maps)
        circles = re.findall(r'<circle [^>]*r="([0-9.]+)" fill="(#[0-9a-f]+)"[^>]*><title>(.*?)</title>', maps)
        self.assertEqual(len(circles), 5)
        self.assertEqual(len({radius for radius, _, _ in circles}), 1)
        self.assertEqual(len({color for _, color, _ in circles}), 2)
        self.assertIn("11°, -180° · 10 rows", [title for _, _, title in circles])
        definitions = set(re.findall(r'<g id="(location-basemap-[^"]+)"', maps))
        self.assertEqual(len(definitions), 2)
        self.assertEqual(definitions, set(re.findall(r'<use href="#([^"]+)"', maps)))


if __name__ == '__main__':
    unittest.main()
