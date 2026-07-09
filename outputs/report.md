# Iris clustering results

All four Iris measurements were standardized to zero mean and unit variance.
The algorithms used three clusters because Iris has three known species.

## Metrics

| Algorithm | Silhouette Score | Rand Index | Adjusted Rand Index |
| --- | --- | --- | --- |
| K-means | 0.4599 | 0.8322 | 0.6201 |
| K-medoids (PAM) | 0.4508 | 0.8568 | 0.6765 |
| Agglomerative (Ward) | 0.4467 | 0.8252 | 0.6153 |

Higher is better for every metric. Silhouette score is an internal measure of
cohesion and separation and does not use species labels. Rand index (RI) and
adjusted Rand index (ARI) compare the partition with the known Iris species;
ARI additionally corrects for agreement expected by chance.

## Interpretation

- Best silhouette score: **K-means**
- Best Rand index: **K-medoids (PAM)**
- Best adjusted Rand index: **K-medoids (PAM)**
- Highest simple mean across the three reported metrics: **K-medoids (PAM)**

On this run, **K-medoids (PAM)** gives the strongest overall numerical result.
The result should still be read metric by metric: silhouette measures cluster
geometry, while RI and ARI measure recovery of the known species. Iris
setosa is usually separated cleanly, whereas versicolor and virginica overlap
in feature space, preventing perfect agreement for unsupervised methods.

The 2D PCA visualization preserves **95.81%** of the standardized
dataset's variance. PCA is used only for visualization; clustering and metric
calculation use all four standardized features.
