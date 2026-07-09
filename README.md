# Iris clustering comparison

This project compares K-means, k-medoids (PAM), and Ward agglomerative
hierarchical clustering on the Iris dataset.

## Method

- Load the 150 observations and all four numeric features from scikit-learn.
- Standardize each feature with `StandardScaler`; distance-based methods are
  otherwise disproportionately influenced by features with larger scales.
- Fit each algorithm with `n_clusters=3`.
- Evaluate with silhouette score, Rand index, and adjusted Rand index (ARI).
- Use PCA only to display the four-dimensional clusters in two dimensions.

K-means uses k-means++ initialization, 20 restarts, and a fixed seed.
K-medoids is implemented from scratch using k-medoids++ initialization and
the PAM swap procedure with Euclidean distance. Agglomerative clustering uses
Ward linkage and Euclidean distance.

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python iris_clustering.py
```

The command prints the comparison table and creates:

- `outputs/metrics.csv`
- `outputs/cluster_comparison.png`
- `outputs/metrics_comparison.png`
- `outputs/report.md`

Run the checks with:

```bash
python -m unittest -v test_iris_clustering.py
```
