import contextlib
import io
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import unquote
import re

from pavement_analytics.cli import main
from pavement_analytics.io import write_json, sha256
from temp_support import temporary_directory


class RebuildReportTests(unittest.TestCase):
    def setUp(self):
        tmp = temporary_directory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / 'run #7'
        self.pipeline = self.run / 'pipeline'
        self.models = self.pipeline / '09_local_models'
        self.models.mkdir(parents=True)
        write_json(self.models / 'sweep_summary.json', {'summaries': [], 'audit': {'task_mode': 'original_pipeline'}})
        write_json(self.run / 'full_result.json', {'status': 'completed'})
        write_json(self.pipeline / 'run_report.json', {'status': 'completed_with_warnings'})
        self.report = self.pipeline / '10_report' / 'dashboard.html'
        self.report.parent.mkdir()
        self.report.write_text('original checkpointed dashboard')

    def _cli(self, run, *args):
        output = io.StringIO()
        with patch.dict(os.environ, {'GITHUB_ACTIONS': 'false'}), contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = main(['report', str(run), *args])
        return code, output.getvalue()

    def test_regenerates_separate_reports_from_tables_without_retraining(self):
        qualification = self.pipeline / '11_qualification' / 'qualification.html'
        qualification.parent.mkdir()
        qualification.write_text('saved evidence')
        (self.models / 'rate_benchmark.csv').write_text('example\n')
        recorded = {p: sha256(p) for p in self.run.rglob('*') if p.is_file()}
        with patch('pavement_analytics.full_modeling.run_full_models', side_effect=AssertionError('retrained')), \
                patch('pavement_analytics.monitor.open_local_window', return_value=True) as browser:
            code, output = self._cli(self.run, '--open')
        self.assertEqual(code, 0, output)
        dashboard = browser.call_args.args[0]
        self.assertIn(str(dashboard), output)
        self.assertEqual(dashboard.parent.parent, self.root)
        html = dashboard.read_text()
        hrefs = [unquote(h) for h in re.findall(r'href="([^"]+)"', html)]
        self.assertIn(qualification, [(dashboard.parent / h).resolve() for h in hrefs])
        self.assertIn(self.models / 'rate_benchmark.csv', [(dashboard.parent / h).resolve() for h in hrefs])
        self.assertFalse(any(h.endswith('rate_interval_diagnostics.csv') for h in hrefs))
        self.assertTrue((dashboard.parent / 'target_summary.csv').is_file())
        code, second = self._cli(self.run)
        self.assertEqual(code, 0, second)
        self.assertNotIn(str(dashboard), second)
        self.assertEqual({p: sha256(p) for p in self.run.rglob('*') if p.is_file()}, recorded)

    def test_rejects_incomplete_missing_and_symlinked_runs(self):
        missing = self.root / 'missing'
        code, message = self._cli(missing)
        self.assertEqual(code, 2)
        self.assertIn('REPORT_REQUIRES_COMPLETED_FULL_RUN', message)
        self.assertFalse(missing.exists())
        write_json(self.pipeline / 'run_report.json', {'status': 'running'})
        code, message = self._cli(self.run)
        self.assertEqual(code, 2)
        self.assertIn('REPORT_REQUIRES_COMPLETED_FULL_RUN', message)
        symlink = self.root / 'linked'
        symlink.symlink_to(self.run, target_is_directory=True)
        code, message = self._cli(symlink)
        self.assertEqual(code, 2)
        self.assertIn('SYMLINK_PATH_FORBIDDEN', message)
        self.assertEqual(list(self.root.glob('*pavement-report-*')), [])

    def test_failed_rebuild_cleans_staging(self):
        with patch('pavement_analytics.full_modeling.consolidate_full_models', side_effect=ValueError('private source text')):
            code, message = self._cli(self.run)
        self.assertEqual(code, 2)
        self.assertIn('CHECK_PRIVATE_REPORT_LOG_BESIDE_RUN', message)
        self.assertNotIn('private source text', message)
        retained = list(self.root.glob('*pavement-report-*'))
        self.assertEqual(len(retained), 1)
        self.assertEqual(retained[0].suffix, '.log')
        self.assertIn('private source text', retained[0].read_text())
        self.assertEqual(self.report.read_text(), 'original checkpointed dashboard')
