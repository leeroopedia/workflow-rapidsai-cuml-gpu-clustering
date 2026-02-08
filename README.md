# GPU-Accelerated Clustering with RAPIDS cuML

> Run KMeans, DBSCAN, and HDBSCAN clustering on NVIDIA GPUs for 10-50x speedups over CPU-based scikit-learn, with a familiar sklearn-compatible API.

## Overview

### What is this?

A ready-to-run workflow for unsupervised clustering on GPU. It wraps RAPIDS cuML's clustering algorithms (KMeans, DBSCAN, HDBSCAN) into a clean pipeline that handles data loading, feature scaling, model fitting, label assignment, and result evaluation — all accelerated on NVIDIA GPUs.

### Why use this?

Clustering large datasets on CPU can be painfully slow. cuML's GPU implementations deliver 10-50x speedups on the same algorithms, using the same scikit-learn API you already know. This workflow provides a structured project you can use as-is or adapt for production workloads, without having to wire up the GPU pipeline yourself.

### When to use this?

Use this workflow when you have a tabular numeric dataset and need to discover natural groupings or segment data points into clusters.

**Example use cases:**

- **Customer segmentation** — group users by behavior for targeted marketing
- **Anomaly detection** — identify outliers as DBSCAN noise points (-1 labels)
- **Image compression** — reduce color palettes via KMeans quantization
- **Exploratory data analysis** — find structure in high-dimensional data
- **Genomics** — cluster gene expression profiles across samples

**Algorithm selection guide:**

| Algorithm | Best when... | Determines # clusters? |
|-----------|-------------|----------------------|
| **KMeans** | Number of clusters is known; clusters are roughly spherical | No (you specify k) |
| **DBSCAN** | Clusters have arbitrary shapes; you want noise detection | Yes (density-based) |
| **HDBSCAN** | Varying-density clusters; no epsilon tuning desired | Yes (hierarchical density) |

---

## Quick Start

### Prerequisites

- Python 3.10+
- NVIDIA GPU with CUDA 12.x drivers (for GPU acceleration)
- [RAPIDS cuML](https://rapids.ai/start.html) installed (`pip install cuml-cu12`)

> **No GPU?** The workflow automatically falls back to scikit-learn on CPU.

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-rapidsai-cuml-gpu-clustering.git
cd workflow-rapidsai-cuml-gpu-clustering
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run KMeans on synthetic data (default)
python scripts/run_clustering.py

# Run DBSCAN
python scripts/run_clustering.py --algorithm dbscan

# Run HDBSCAN
python scripts/run_clustering.py --algorithm hdbscan

# Use your own data
python scripts/run_clustering.py --data path/to/data.csv --algorithm kmeans

# Compare all three algorithms
python scripts/compare_algorithms.py
```

---

## Project Structure

```
workflow-rapidsai-cuml-gpu-clustering/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default hyperparameters for all algorithms
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # CSV and synthetic data loading
│   │   └── preprocessing.py      # Feature scaling (StandardScaler)
│   ├── clustering/
│   │   ├── __init__.py
│   │   ├── base.py               # Abstract base class for clusterers
│   │   ├── factory.py            # Create clusterer by name
│   │   ├── kmeans.py             # KMeans wrapper
│   │   ├── dbscan.py             # DBSCAN wrapper
│   │   └── hdbscan.py            # HDBSCAN wrapper
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py            # Silhouette, ARI, inertia metrics
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading
│       └── io.py                 # Save labels/metrics to disk
├── scripts/
│   ├── run_clustering.py         # Main entry point (single algorithm)
│   ├── compare_algorithms.py     # Side-by-side algorithm comparison
│   └── predict_new_data.py       # KMeans predict on unseen data
├── examples/
│   └── quickstart.py             # Minimal 20-line example
├── tests/
│   └── test_clustering.py        # Unit tests
└── .gitignore
```

**Why this structure?** This is an ML workflow, so code is organized by responsibility: `data/` for loading and preprocessing, `clustering/` for algorithm wrappers, `evaluation/` for metrics, and `scripts/` for user-facing entry points. The factory pattern in `clustering/factory.py` makes it easy to add new algorithms without changing the pipeline.

---

## Configuration

All parameters are configured in `config/default.yaml`. Override any parameter via CLI flags.

### Key Parameters

#### Data

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.source` | CSV file path or `"synthetic"` | `"synthetic"` |
| `data.n_samples` | Sample count for synthetic data | `10000` |
| `data.n_features` | Feature count for synthetic data | `20` |
| `data.scale` | Apply StandardScaler before clustering | `true` |

#### KMeans

| Parameter | Description | Default |
|-----------|-------------|---------|
| `kmeans.n_clusters` | Number of clusters | `8` |
| `kmeans.max_iter` | Maximum EM iterations | `300` |
| `kmeans.tol` | Convergence tolerance | `1e-4` |
| `kmeans.init` | Initialization method | `"scalable-k-means++"` |
| `kmeans.n_init` | Number of random starts | `"auto"` |

#### DBSCAN

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dbscan.eps` | Maximum neighborhood distance | `0.5` |
| `dbscan.min_samples` | Minimum points for a core sample | `5` |
| `dbscan.metric` | Distance metric | `"euclidean"` |

#### HDBSCAN

| Parameter | Description | Default |
|-----------|-------------|---------|
| `hdbscan.min_cluster_size` | Minimum cluster size | `5` |
| `hdbscan.cluster_selection_method` | Extraction method (`"eom"` or `"leaf"`) | `"eom"` |
| `hdbscan.metric` | Distance metric | `"euclidean"` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows five steps, matching the cuML clustering pipeline:

1. **Data Preparation** — Load data from CSV or generate synthetic blobs. Optionally scale features with StandardScaler (recommended for distance-based algorithms).

2. **Algorithm Selection** — Choose KMeans, DBSCAN, or HDBSCAN and set hyperparameters via config file or CLI flags.

3. **Model Fitting** — Call `fit()` on the GPU. cuML handles host-to-device transfers automatically when you pass NumPy arrays.

4. **Label Assignment** — Retrieve `labels_` from the fitted model. KMeans also supports `predict()` on new data. DBSCAN/HDBSCAN label noise as -1.

5. **Result Evaluation** — Compute silhouette score, adjusted Rand index (if ground truth is available), and algorithm-specific metrics like inertia.

### CLI Options

```bash
python scripts/run_clustering.py --help
```

| Flag | Description |
|------|-------------|
| `--config PATH` | YAML config file |
| `--algorithm {kmeans,dbscan,hdbscan}` | Algorithm choice |
| `--data PATH` | CSV file or `"synthetic"` |
| `--n-samples N` | Synthetic data sample count |
| `--no-scale` | Disable feature scaling |
| `--output-dir DIR` | Output directory |
| `--kmeans-n-clusters N` | Override KMeans cluster count |
| `--dbscan-eps F` | Override DBSCAN epsilon |
| `--hdbscan-min-cluster-size N` | Override HDBSCAN min cluster size |

### Using Your Own Data

Prepare a CSV file with numeric columns (non-numeric columns are ignored):

```bash
python scripts/run_clustering.py \
    --data my_dataset.csv \
    --algorithm kmeans \
    --kmeans-n-clusters 10
```

### Programmatic Usage

```python
from src.data.loader import load_data
from src.data.preprocessing import scale_features
from src.clustering.factory import create_clusterer
from src.evaluation.metrics import evaluate_clustering

X, _ = load_data("synthetic", n_samples=50000, n_features=20)
X = scale_features(X)

clusterer = create_clusterer("kmeans", {"n_clusters": 10})
clusterer.fit(X)

metrics = evaluate_clustering(X, clusterer.labels_, compute_silhouette=True)
print(metrics)
```

---

## Development

### Running Tests

```bash
# Install test dependencies
pip install pytest

# Run tests (works without GPU — uses sklearn fallback)
pytest tests/ -v
```

### Code Style

- Type hints on all public function signatures
- Docstrings follow Google style (Args, Returns, Raises)
- Logging at INFO level for progress, DEBUG for details

---

## References

- [RAPIDS cuML Documentation](https://docs.rapids.ai/api/cuml/stable/)
- [cuML GitHub Repository](https://github.com/rapidsai/cuml)
- [cuML Clustering API](https://docs.rapids.ai/api/cuml/stable/api/#clustering)
- [scikit-learn Clustering Guide](https://scikit-learn.org/stable/modules/clustering.html)
- [RAPIDS Installation Guide](https://rapids.ai/start.html)

---

## License

Apache License 2.0 — consistent with the RAPIDS cuML project.
