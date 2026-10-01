import unittest
import pandas as pd
import analytics as a


class ReputationTests(unittest.TestCase):
    def test_negation_and_blank_records(self):
        df = a.prepare_data(pd.DataFrame({'text':['good', 'not good', '', None]}))
        self.assertEqual(len(df), 2)
        self.assertEqual(df.iloc[0]['vader_label'], 'positive')
        self.assertEqual(df.iloc[1]['vader_label'], 'negative')

    def test_dates_and_literal_keyword_search(self):
        df = a.prepare_data(pd.DataFrame({'text':['A+B is great!', 'AB is terrible'], 'date':['2026-09-01','invalid']}), date_column='date')
        self.assertEqual(df['timestamp'].notna().sum(), 1)
        self.assertEqual(len(a.match_keywords(df,['A+B'])), 1)

    def test_spikes_use_weighted_prior_days_and_minimum_volume(self):
        rows = [{'text':'great', 'date':'2026-09-01'}]*20 + [{'text':'terrible', 'date':'2026-09-02'}]*20
        df = a.prepare_data(pd.DataFrame(rows), date_column='date')
        findings = a.alerts(df, threshold=90, spike_threshold=15, minimum_volume=10)
        self.assertEqual(len(findings), 1)
        self.assertIn('100.0 percentage points', findings[0][1])
        self.assertEqual(a.alerts(df, minimum_volume=100), [])

    def test_missing_dates_and_empty_data(self):
        df = a.prepare_data(pd.DataFrame({'text':['great']}))
        self.assertTrue(a.daily_metrics(df).empty)
        self.assertEqual(a.metrics(df.iloc[:0])['total'], 0)

    def test_demo_is_reproducible_and_metrics_sum(self):
        first, second = a.demo_data(), a.demo_data()
        pd.testing.assert_frame_equal(first, second)
        m = a.metrics(a.prepare_data(first.head(50),date_column='timestamp'))
        self.assertAlmostEqual(sum(m[label] for label in a.SENTIMENTS),100.)


if __name__ == '__main__':
    unittest.main()
