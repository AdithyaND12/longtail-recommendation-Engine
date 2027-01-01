import unittest
from html import escape
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from recommend import recommend_for_seed_ids, recommend_for_seeds, recommend_for_user
from src.config import ARTIFACTS_DIR


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"),
                                     default_timeout=90).run()
        self.assertFalse(self.app.exception)

    def check_rows(self, expected):
        self.assertFalse(self.app.exception)
        pd.testing.assert_frame_equal(self.app.dataframe[0].value, expected)
        listing = next(el.proto.body for el in self.app.get("html") if '<ol class="picks">' in el.proto.body)
        titles = [f"<strong>{escape(title)}</strong>" for title in expected.title]
        for title in titles:
            _, match, listing = listing.partition(title)
            self.assertTrue(match, title)
        self.assertIn(f"{sum(expected.segment == 'Long-Tail')} of {len(expected)} picks",
                      self.app.markdown[-1].value)

    def test_movie_selection(self):
        data, hybrid, content, labels = self.resources()
        expected, _ = recommend_for_seeds(data, hybrid, content, ["Inception (2010)", "Primer (2004)", "Moon (2009)"], 12)
        self.check_rows(expected)
        comma = data.movies[data.movies.title.str.contains(",")].iloc[0]
        duplicates = data.movies[data.movies.title.duplicated(False)]
        twins = duplicates[duplicates.title == duplicates.title.iloc[0]].movieId.tolist()
        self.assertNotEqual(labels(twins[0]), labels(twins[1]))
        ids = [comma.movieId, twins[1]]
        self.app.multiselect[0].set_value(ids).run()
        self.check_rows(expected)
        self.app.button[0].click().run()
        expected = recommend_for_seed_ids(data, hybrid, content, ids, 12, .45)
        self.check_rows(expected)
        self.app.multiselect[0].set_value([]).run().button[0].click().run()
        self.assertTrue(self.app.error)
        self.check_rows(expected)

    def resources(self):
        from recommend import load_models
        from src.data import load_dataset
        data = load_dataset()
        hybrid, content = load_models(data)
        return data, hybrid, content, self.app.multiselect[0].format_func

    def test_user_and_benchmark(self):
        data, hybrid, _, _ = self.resources()
        self.app.radio[1].set_value("Existing user").run()
        user = self.app.number_input[0].value
        self.app.button[0].click().run()
        expected = recommend_for_user(data, hybrid, user, 12, .4, .45)
        self.check_rows(expected)
        self.assertIn("rating", self.app.dataframe[1].value)
        self.app.number_input[0].set_value(int(max(data.user_ids)) + 1).run().button[0].click().run()
        self.assertTrue(self.app.error)
        self.check_rows(expected)
        self.app.radio[0].set_value("Benchmark").run()
        comparison = next(el.proto.body for el in self.app.get("html") if 'class="compare"' in el.proto.body)
        frame = pd.read_csv(ARTIFACTS_DIR / "benchmark_results.csv")
        for _, row in frame[frame.model == "LongTail-Hybrid (lam=0.45)"].iterrows():
            for metric in ["Recall@10", "TailRecall@10", "Tail%@10"]:
                self.assertIn(f"{row[metric]:.2%}", comparison)
        self.app.radio[0].set_value("Discover").run()
        self.check_rows(expected)
