import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src import data
from src.evaluate import evaluate_model
from src.models import LongTailHybridRecommender, TruncatedSVDCF
from src.ranking import select_topk


class RecommenderTests(unittest.TestCase):
    def test_full_rank_reconstruction(self):
        matrix = sparse.csr_matrix([[1., 2., 0.], [0., 1., 4.], [1., 0., 1.]])
        model = TruncatedSVDCF(n_components=3).fit(matrix, matrix.getnnz(axis=0))
        np.testing.assert_allclose(model.user_factors @ model.item_factors.T,
                                   normalize(matrix).toarray(), atol=1e-6)

    def test_quota_and_seen_exclusions(self):
        scores = np.array([9., 8., 7., 6., 5., -np.inf])
        tail = np.array([False, False, False, True, True, True])
        np.testing.assert_array_equal(select_topk(scores, tail, [0], 2, 0.5), [1, 3])
        np.testing.assert_array_equal(select_topk(scores, tail, [0, 3], 10, 1), [1, 2, 4])

    def test_request_weight_is_local(self):
        component = Mock()
        component.score_batch.return_value = np.array([[0., 1., 3.]])
        model = LongTailHybridRecommender(component, component, np.array([15, 10, 1]))
        matrix = sparse.csr_matrix((1, 3))
        users = np.array([0])
        baseline = model.score_batch(users, matrix)
        explored = model.score_batch(users, matrix, tail_weight=1.0)
        self.assertGreater(explored[0, 2], baseline[0, 2])
        np.testing.assert_array_equal(model.score_batch(users, matrix), baseline)

    def test_snapshot_and_served_policy(self):
        cutoff = 1577836800
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            movies = pd.DataFrame({"movieId": range(1, 11), "title": list("abcdefghij"),
                                   "genres": "Comedy"})
            movies.to_csv(root / "movies.csv", index=False)
            rows = [(1, i, 4., cutoff-1) for i in range(1, 6)]
            rows += [(1, 6, 1., cutoff-1), (1, 7, 5., cutoff), (1, 8, 3., cutoff+1),
                     (2, 8, 4., cutoff-1), (2, 9, 4., cutoff-1), (2, 10, 5., cutoff+2)]
            pd.DataFrame(rows, columns=["userId","movieId","rating","timestamp"]).to_csv(
                root / "ratings.csv", index=False)
            pd.DataFrame([(7, "past", cutoff-1), (7, "future", cutoff)],
                         columns=["movieId","tag","timestamp"]).to_csv(root / "tags.csv", index=False)
            with patch.multiple(data, CACHE_DIR=root, MOVIES_CSV=root/"movies.csv",
                                RATINGS_CSV=root/"ratings.csv", TAGS_CSV=root/"tags.csv"):
                bundle = data.load_dataset()
            self.assertEqual(bundle.seen_matrix[0].indices.tolist(), list(range(6)))
            self.assertEqual(bundle.train_matrix[0].nnz, 5)
            self.assertEqual(bundle.test_pos_items[0].tolist(), [6])
            self.assertEqual(bundle.movie_ids.tolist(), list(range(1, 10)))
            self.assertIn("past", bundle.tags_text[6])
            self.assertNotIn("future", bundle.tags_text[6])

            class Model:
                name = "fixture"

                def score_batch(self, users, matrix):
                    return np.tile([0, 0, 0, 0, 0, 99, 1, 2, 3], (len(users), 1))

            bundle.is_tail = bundle.movie_ids == 7
            self.assertEqual(evaluate_model(Model(), bundle, k=1)["Recall@1"], 0)
            self.assertEqual(evaluate_model(Model(), bundle, k=1, min_tail_frac=1)["Recall@1"], 1)


if __name__ == "__main__":
    unittest.main()
