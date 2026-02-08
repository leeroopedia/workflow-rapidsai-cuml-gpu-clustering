#!/usr/bin/env python3
"""
Quickstart example: GPU clustering in <20 lines.

Demonstrates the simplest usage of cuML KMeans, DBSCAN, and HDBSCAN.
Falls back to scikit-learn if cuML is not installed.
"""

import numpy as np
from sklearn.datasets import make_blobs

# Generate sample data
X, y_true = make_blobs(n_samples=5000, n_features=10, centers=5, random_state=42)
X = X.astype(np.float32)

# --- KMeans ---
try:
    from cuml.cluster import KMeans
except ImportError:
    from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X)
print(f"KMeans: {len(set(kmeans.labels_.tolist() if hasattr(kmeans.labels_, 'tolist') else kmeans.labels_))} clusters, inertia={kmeans.inertia_:.2f}")

# --- DBSCAN ---
try:
    from cuml.cluster import DBSCAN
except ImportError:
    from sklearn.cluster import DBSCAN

dbscan = DBSCAN(eps=1.5, min_samples=5)
dbscan.fit(X)
db_labels = np.asarray(dbscan.labels_.tolist() if hasattr(dbscan.labels_, 'tolist') else dbscan.labels_)
n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
print(f"DBSCAN: {n_clusters_db} clusters, {np.sum(db_labels == -1)} noise points")

# --- HDBSCAN ---
try:
    from cuml.cluster import HDBSCAN
except ImportError:
    from hdbscan import HDBSCAN

hdbscan = HDBSCAN(min_cluster_size=50)
hdbscan.fit(X)
hdb_labels = np.asarray(hdbscan.labels_.tolist() if hasattr(hdbscan.labels_, 'tolist') else hdbscan.labels_)
n_clusters_hdb = len(set(hdb_labels)) - (1 if -1 in hdb_labels else 0)
print(f"HDBSCAN: {n_clusters_hdb} clusters, {np.sum(hdb_labels == -1)} noise points")
