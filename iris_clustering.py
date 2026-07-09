"""Compare K-means, k-medoids (PAM), and agglomerative clustering on Iris."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache")
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    pairwise_distances,
    rand_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42
N_CLUSTERS = 3


class KMedoids:
    """A compact Partitioning Around Medoids implementation.

    The algorithm minimizes total within-cluster Euclidean dissimilarity. It
    uses k-medoids++ initialization and the standard PAM swap phase.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        *,
        max_iter: int = 300,
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.medoid_indices_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_iter_: int = 0

    def _initialize(self, distances: np.ndarray) -> np.ndarray:
        """Select medoids with a k-means++-style distance distribution."""
        rng = np.random.default_rng(self.random_state)
        n_samples = distances.shape[0]
        medoids = [int(rng.integers(n_samples))]

        while len(medoids) < self.n_clusters:
            nearest = distances[:, medoids].min(axis=1)
            nearest[medoids] = 0.0
            weights = nearest**2
            if weights.sum() == 0:
                candidates = np.setdiff1d(np.arange(n_samples), medoids)
                medoids.append(int(rng.choice(candidates)))
            else:
                medoids.append(int(rng.choice(n_samples, p=weights / weights.sum())))
        return np.asarray(medoids, dtype=int)

    @staticmethod
    def _assign(
        distances: np.ndarray, medoids: np.ndarray
    ) -> tuple[np.ndarray, float]:
        distances_to_medoids = distances[:, medoids]
        labels = np.argmin(distances_to_medoids, axis=1)
        cost = float(distances_to_medoids[np.arange(len(labels)), labels].sum())
        return labels, cost

    def fit_predict(self, x: np.ndarray) -> np.ndarray:
        if not 1 <= self.n_clusters <= len(x):
            raise ValueError("n_clusters must be between 1 and n_samples")

        distances = pairwise_distances(x, metric="euclidean")
        medoids = self._initialize(distances)
        labels, best_cost = self._assign(distances, medoids)

        for iteration in range(1, self.max_iter + 1):
            best_swap: np.ndarray | None = None
            medoid_set = set(medoids)
            non_medoids = [i for i in range(len(x)) if i not in medoid_set]

            for position in range(self.n_clusters):
                for candidate in non_medoids:
                    trial = medoids.copy()
                    trial[position] = candidate
                    _, trial_cost = self._assign(distances, trial)
                    if trial_cost < best_cost - 1e-12:
                        best_cost = trial_cost
                        best_swap = trial

            self.n_iter_ = iteration
            if best_swap is None:
                break
            medoids = best_swap
            labels, _ = self._assign(distances, medoids)

        self.medoid_indices_ = medoids
        self.labels_, self.inertia_ = self._assign(distances, medoids)
        return self.labels_


def load_and_preprocess() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load Iris and standardize all four numeric measurements."""
    iris = load_iris()
    x_scaled = StandardScaler().fit_transform(iris.data)
    return x_scaled, iris.target, list(iris.target_names)


def cluster_data(x_scaled: np.ndarray) -> dict[str, np.ndarray]:
    """Fit all three algorithms with three clusters."""
    return {
        "K-means": KMeans(
            n_clusters=N_CLUSTERS,
            init="k-means++",
            n_init=20,
            max_iter=300,
            random_state=RANDOM_STATE,
        ).fit_predict(x_scaled),
        "K-medoids (PAM)": KMedoids(
            n_clusters=N_CLUSTERS,
            max_iter=300,
            random_state=RANDOM_STATE,
        ).fit_predict(x_scaled),
        "Agglomerative (Ward)": AgglomerativeClustering(
            n_clusters=N_CLUSTERS,
            linkage="ward",
            metric="euclidean",
        ).fit_predict(x_scaled),
    }


def evaluate(
    x_scaled: np.ndarray,
    true_labels: np.ndarray,
    predictions: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compute internal and external clustering metrics."""
    rows = []
    for algorithm, labels in predictions.items():
        rows.append(
            {
                "Algorithm": algorithm,
                "Silhouette Score": silhouette_score(x_scaled, labels),
                "Rand Index": rand_score(true_labels, labels),
                "Adjusted Rand Index": adjusted_rand_score(true_labels, labels),
            }
        )
    return pd.DataFrame(rows).set_index("Algorithm")


def plot_clusters(
    x_scaled: np.ndarray,
    true_labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    target_names: list[str],
    output_path: Path,
) -> float:
    """Project standardized data to 2D with PCA and plot each partition."""
    pca = PCA(n_components=2)
    projected = pca.fit_transform(x_scaled)
    explained = float(pca.explained_variance_ratio_.sum())

    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    panels = [("True species", true_labels), *predictions.items()]

    for ax, (title, labels) in zip(axes.flat, panels):
        scatter = ax.scatter(
            projected[:, 0],
            projected[:, 1],
            c=labels,
            cmap="viridis",
            s=45,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
        if title == "True species":
            handles, _ = scatter.legend_elements()
            ax.legend(handles, target_names, title="Species", loc="best")
        else:
            handles, _ = scatter.legend_elements()
            ax.legend(handles, [f"Cluster {i}" for i in range(N_CLUSTERS)])

    fig.suptitle("Iris clustering comparison (PCA visualization)", fontsize=16)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return explained


def plot_metrics(results: pd.DataFrame, output_path: Path) -> None:
    """Save a grouped bar chart of all evaluation metrics."""
    long_results = (
        results.reset_index()
        .melt(id_vars="Algorithm", var_name="Metric", value_name="Score")
    )
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(
        data=long_results,
        x="Algorithm",
        y="Score",
        hue="Metric",
        palette="Set2",
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Clustering evaluation metrics", fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=10)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_report(results: pd.DataFrame, explained: float, path: Path) -> None:
    """Create a short data-driven Markdown interpretation."""
    winners = {
        metric: results[metric].idxmax()
        for metric in ("Silhouette Score", "Rand Index", "Adjusted Rand Index")
    }
    mean_scores = results.mean(axis=1)
    overall = mean_scores.idxmax()
    headers = ["Algorithm", *results.columns]
    table_rows = [
        [algorithm, *(f"{value:.4f}" for value in row)]
        for algorithm, row in results.iterrows()
    ]
    markdown_table = "\n".join(
        [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *["| " + " | ".join(row) + " |" for row in table_rows],
        ]
    )

    report = f"""# Iris clustering results

All four Iris measurements were standardized to zero mean and unit variance.
The algorithms used three clusters because Iris has three known species.

## Metrics

{markdown_table}

Higher is better for every metric. Silhouette score is an internal measure of
cohesion and separation and does not use species labels. Rand index (RI) and
adjusted Rand index (ARI) compare the partition with the known Iris species;
ARI additionally corrects for agreement expected by chance.

## Interpretation

- Best silhouette score: **{winners["Silhouette Score"]}**
- Best Rand index: **{winners["Rand Index"]}**
- Best adjusted Rand index: **{winners["Adjusted Rand Index"]}**
- Highest simple mean across the three reported metrics: **{overall}**

On this run, **{overall}** gives the strongest overall numerical result.
The result should still be read metric by metric: silhouette measures cluster
geometry, while RI and ARI measure recovery of the known species. Iris
setosa is usually separated cleanly, whereas versicolor and virginica overlap
in feature space, preventing perfect agreement for unsupervised methods.

The 2D PCA visualization preserves **{explained:.2%}** of the standardized
dataset's variance. PCA is used only for visualization; clustering and metric
calculation use all four standardized features.
"""
    path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for metrics, plots, and report (default: outputs)",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    x_scaled, true_labels, target_names = load_and_preprocess()
    predictions = cluster_data(x_scaled)
    results = evaluate(x_scaled, true_labels, predictions)

    results.to_csv(args.output_dir / "metrics.csv", float_format="%.6f")
    explained = plot_clusters(
        x_scaled,
        true_labels,
        predictions,
        target_names,
        args.output_dir / "cluster_comparison.png",
    )
    plot_metrics(results, args.output_dir / "metrics_comparison.png")
    write_report(results, explained, args.output_dir / "report.md")

    print("\nIris clustering comparison\n")
    print(results.round(4).to_string())
    print(f"\nArtifacts saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
