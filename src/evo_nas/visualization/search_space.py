"""Search space visualization - 2D projection of architecture space."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


def plot_search_space(
    genomes: List[Genome],
    highlight_genomes: Optional[List[Genome]] = None,
    title: str = "Search Space Projection",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot a 2D projection of the search space using PCA.

    Each point represents a genome. The projection uses the genome's
    flat encoding to create a 2D visualization of architectural diversity.

    Args:
        genomes: List of genomes to plot.
        highlight_genomes: Optional list of specific genomes to highlight.
        title: Plot title.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt

    if len(genomes) < 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "Need at least 2 genomes for projection",
                ha="center", va="center", transform=ax.transAxes)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return fig, ax

    # Extract features and reduce to 2D
    features = np.array([g.encode() for g in genomes])

    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(features)
    except ImportError:
        # Fallback to first two dimensions
        coords = features[:, :2]
        # Normalize
        coords = (coords - coords.mean(axis=0)) / (coords.std(axis=0) + 1e-10)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Color by fitness if available
    fitnesses = [g.fitness for g in genomes if g.fitness is not None]

    if fitnesses and any(f is not None for f in fitnesses):
        valid_fitnesses = np.array([f if f is not None else -1 for f in fitnesses])
        sc = ax.scatter(
            coords[:, 0], coords[:, 1],
            c=valid_fitnesses,
            cmap="viridis",
            alpha=0.7,
            s=30,
        )
        plt.colorbar(sc, ax=ax, label="Fitness")
    else:
        ax.scatter(coords[:, 0], coords[:, 1], alpha=0.6, s=30, c="steelblue")

    # Highlight specific genomes
    if highlight_genomes:
        highlight_features = np.array([g.encode() for g in highlight_genomes])
        try:
            highlight_coords = pca.transform(highlight_features)
        except (NameError, Exception):
            highlight_coords = highlight_features[:, :2]

        ax.scatter(
            highlight_coords[:, 0], highlight_coords[:, 1],
            c="red", s=100, marker="*", edgecolors="black",
            linewidths=1, label="Highlighted",
        )
        ax.legend()

    ax.set_xlabel("PC1" if 'pca' in dir() else "Feature 1")
    ax.set_ylabel("PC2" if 'pca' in dir() else "Feature 2")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved search space plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax
