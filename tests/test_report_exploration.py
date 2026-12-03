"""Synthetic regression cases for the dashboard's association and distribution views."""
import re
import unittest
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from pavement_analytics.report_exploration import _associations, _distribution, _location_map


class ExploratoryChartTests(unittest.TestCase):
    def test_matrix_includes_every_predictor_and_uses_pairwise_support(self):
        clean = pd.DataFrame({
            'ascending': [1., 1., 1., 4., 4., 4.],
            'descending': [3., 3., 3., 0., 0., 0.],
            'group': ['X', 'X', 'X', 'Y', 'Y', 'Y'],
            'related': ['A', None, 'A', 'B', 'B', None],
            'constant': ['same'] * 6,
            'one': [None] * 5 + ['only'],
            'identity': list('ABCDEF'),
            'target': [2., 2., 2., 6., 6., 6.]
        })
        features = list(clean.columns[:-1])
        report = ET.fromstring(_associations(clean, features, ['target'], {'group': 'Original <group>'}))
        first, second = report.findall('div')
        self.assertEqual(len(first.findall('.//tbody/tr')), len(features))
        self.assertIn('Original <group>', ''.join(first.itertext()))
        self.assertNotIn('target', ''.join(first.itertext()))
        self.assertIn('target', ''.join(second.itertext()))
        cells = [row.findall('td') for row in first.findall('.//tbody/tr')]
        for row in range(len(features)):
            for col in range(len(features)):
                self.assertEqual(cells[row][col].text, cells[col][row].text)
                self.assertEqual(cells[row][col].get('title'), cells[col][row].get('title'))
        self.assertEqual(cells[0][1].text, '-1.00')
        self.assertEqual(cells[0][2].text, '1.00')
        self.assertEqual(cells[2][3].text, '1.00')
        self.assertEqual(cells[2][3].get('title'), '4 complete pairs')
        self.assertTrue(all(cell.text == '—' for cell in cells[4] + cells[5]))
        self.assertEqual(cells[6][6].text, '—')
        self.assertEqual(cells[6][2].text, '—')

    def histogram(self, values, name='46 deduct_total_end'):
        return ET.fromstring(_distribution('Example', pd.Series(values, name=name), 'Target'))

    def check_total(self, chart, expected):
        self.assertEqual(sum(int(tr[1].text.replace(',', '')) for tr in chart.findall('.//tbody/tr')), expected)

    def test_sparse_deduct_shows_rare_nonzero_and_accounts_for_every_row(self):
        chart = self.histogram([0.] * 2048 + [12.5] + [np.nan] * 7)
        text = ''.join(chart.itertext())
        self.assertIn('2,048 of 2,049 observed (99.95%)', text)
        self.assertIn('2,049 observed · 7 missing', text)
        self.assertIn('Deduct points', text)
        self.assertIn('Rows', text)
        self.assertEqual([n.text for n in chart.findall('.//rect/title')], ['12.5 · 1 row'])
        self.check_total(chart, 2049)

    def test_skewed_tails_stay_counted_and_signed_values_keep_their_scale(self):
        values = [-1e6, *np.linspace(-9., -1., 1200), 1e4]
        chart = self.histogram(values, 'DetRatePerYear')
        text = ''.join(chart.itertext())
        self.assertIn('Annual PCI change (PCI points/year)', text)
        self.assertIn('Lower tail outside the plotted range · 1 row', text)
        self.assertIn('Upper tail outside the plotted range · 1 row', text)
        self.assertGreater(len(chart.findall('.//rect')), 3)
        self.assertLessEqual(len(chart.findall('.//rect')), 24)
        self.check_total(chart, len(values))

    def test_constant_empty_near_constant_and_discrete_values(self):
        self.assertIn('No observed values', ''.join(self.histogram([np.nan]).itertext()))
        for values in ([0.] * 20, [7., 7., np.nextafter(7., 8.)], [-3., -1., 8., 8.]):
            with self.subTest(values=values):
                chart = self.histogram(values)
                labels = [tr[0].text for tr in chart.findall('.//tbody/tr')]
                self.assertEqual(len(set(labels)), len(set(values)))
                self.assertIn('distinct value', ''.join(chart.itertext()))
                self.check_total(chart, len(values))

    def test_markers_and_legend_share_five_distinct_colors(self):
        counts = [1, 23, 142, 802, 1500]
        report = _location_map({(30., float(i)): n for i, n in enumerate(counts)}, sum(counts), 'Test')
        colors = re.findall(r'<circle [^>]*fill="(#[a-f0-9]+)"', report)
        swatches = re.findall(r'background:(#[a-f0-9]+);border:', report)
        self.assertEqual(len(set(colors)), 5)
        self.assertEqual(set(colors), set(swatches))
        self.assertIn('Counts by coordinate', report)


if __name__ == '__main__':
    unittest.main()
