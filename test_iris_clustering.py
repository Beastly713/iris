import unittest

import numpy as np

from iris_clustering import KMedoids, cluster_data, evaluate, load_and_preprocess


class IrisClusteringTests(unittest.TestCase):
    def test_kmedoids_returns_valid_partition(self) -> None:
        x = np.array([[0.0], [0.1], [10.0], [10.1], [20.0], [20.1]])
        model = KMedoids(n_clusters=3, random_state=42)
        labels = model.fit_predict(x)

        self.assertEqual(len(labels), len(x))
        self.assertEqual(len(np.unique(labels)), 3)
        self.assertIsNotNone(model.medoid_indices_)
        assert model.medoid_indices_ is not None
        self.assertEqual(len(np.unique(model.medoid_indices_)), 3)

    def test_full_pipeline_outputs_bounded_metrics(self) -> None:
        x_scaled, true_labels, _ = load_and_preprocess()
        predictions = cluster_data(x_scaled)
        results = evaluate(x_scaled, true_labels, predictions)

        self.assertEqual(results.shape, (3, 3))
        self.assertTrue(results.notna().all().all())
        self.assertTrue(results["Silhouette Score"].between(-1, 1).all())
        self.assertTrue(results["Rand Index"].between(0, 1).all())
        self.assertTrue(results["Adjusted Rand Index"].between(-1, 1).all())


if __name__ == "__main__":
    unittest.main()
