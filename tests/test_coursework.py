import unittest

import pandas as pd

from coursework_pipeline import build_coursework_sample, build_star_schema, clean_text, validate_schema


class CourseworkPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = build_coursework_sample()
        cls.tables = build_star_schema(cls.sample)

    def test_sample_shape_and_labels(self):
        self.assertEqual(self.sample.shape, (200, 9))
        self.assertEqual(self.sample['source_label'].value_counts().to_dict(), {0: 100, 4: 100})

    def test_cleaning_removes_url_and_mention(self):
        self.assertEqual(clean_text('Hi @shop see https://example.com now'), 'Hi see now')

    def test_no_empty_or_duplicate_records(self):
        self.assertFalse(self.sample['tweet_text'].eq('').any())
        self.assertFalse(self.sample['tweet_id'].duplicated().any())

    def test_date_and_score_transformations(self):
        self.assertTrue(pd.to_datetime(self.sample['tweet_date'], errors='coerce').notna().all())
        self.assertEqual(set(self.sample['sentiment_score']), {-1, 1})

    def test_warehouse_integrity(self):
        self.assertEqual(validate_schema(self.tables)['fact_rows'], 200)


if __name__ == '__main__':
    unittest.main()
