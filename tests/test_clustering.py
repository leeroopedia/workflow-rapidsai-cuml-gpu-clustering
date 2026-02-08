"""
Unit tests for clustering workflow components.

These tests use scikit-learn as a CPU fallback so they can run
without a GPU. On GPU-equipped machines, cuML is used automatically.
"""

import numpy as np
import pytest
from sklearn.datasets import make_blobs

from src.clustering.factory import create_clusterer
from src.clustering.kmeans import KMeansClusterer
from src.clustering.dbscan import DBSCANClusterer
from src.clustering.hdbscan import HDBSCANClusterer
from src.data.loader import load_data
from src.evaluation.metrics import evaluate_clustering


@pytest.fixture
def sample_data():
    """Generate a small clustered dataset for testing."""
    X, y = make_blobs(n_samples=300, n_features=5, centers=3, random_state=42)
    return X.astype(np.float32), y


class TestDataLoader:
    def test_synthetic_data(self):
        X, y = load_data(source="synthetic", n_samples=100, n_features=5)
        assert X.shape == (100, 5)
        assert y is not None
        assert len(y) == 100

    def test_synthetic_dtype(self):
        X, _ = load_data(source="synthetic", n_samples=50, n_features=3)
        assert X.dtype == np.float32


class TestFactory:
    def test_create_kmeans(self):
        c = create_clusterer("kmeans", {"n_clusters": 3})
        assert isinstance(c, KMeansClusterer)

    def test_create_dbscan(self):
        c = create_clusterer("dbscan", {"eps": 0.5})
        assert isinstance(c, DBSCANClusterer)

    def test_create_hdbscan(self):
        c = create_clusterer("hdbscan", {"min_cluster_size": 5})
        assert isinstance(c, HDBSCANClusterer)

    def test_unknown_algorithm(self):
        with pytest.raises(ValueError, match="Unknown algorithm"):
            create_clusterer("unknown", {})


class TestKMeans:
    def test_fit(self, sample_data):
        X, _ = sample_data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit(X)
        assert clusterer.labels_ is not None
        assert len(clusterer.labels_) == X.shape[0]
        assert set(clusterer.labels_) == {0, 1, 2}

    def test_predict(self, sample_data):
        X, _ = sample_data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit(X)
        new_labels = clusterer.predict(X[:10])
        assert len(new_labels) == 10

    def test_get_results(self, sample_data):
        X, _ = sample_data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit(X)
        results = clusterer.get_results()
        assert results["algorithm"] == "KMeans"
        assert results["n_clusters"] == 3
        assert "inertia" in results


class TestDBSCAN:
    def test_fit(self, sample_data):
        X, _ = sample_data
        clusterer = DBSCANClusterer(eps=1.5, min_samples=5)
        clusterer.fit(X)
        assert clusterer.labels_ is not None
        assert len(clusterer.labels_) == X.shape[0]

    def test_get_results(self, sample_data):
        X, _ = sample_data
        clusterer = DBSCANClusterer(eps=1.5, min_samples=5)
        clusterer.fit(X)
        results = clusterer.get_results()
        assert results["algorithm"] == "DBSCAN"
        assert "n_clusters" in results
        assert "n_noise_points" in results


class TestEvaluation:
    def test_evaluate_with_ground_truth(self, sample_data):
        X, y = sample_data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit(X)
        metrics = evaluate_clustering(
            X, clusterer.labels_, ground_truth=y, compute_silhouette=True
        )
        assert "silhouette_score" in metrics
        assert "adjusted_rand_score" in metrics
        assert metrics["n_clusters"] == 3

    def test_evaluate_without_ground_truth(self, sample_data):
        X, _ = sample_data
        clusterer = KMeansClusterer(n_clusters=3, random_state=42)
        clusterer.fit(X)
        metrics = evaluate_clustering(X, clusterer.labels_, compute_silhouette=True)
        assert "silhouette_score" in metrics
        assert "adjusted_rand_score" not in metrics
