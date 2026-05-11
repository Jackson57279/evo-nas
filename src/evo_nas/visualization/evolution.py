"""Evolution progress visualization - fitness curves and diversity heatmaps."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def plot_evolution_progress(
    fitness_history: Dict[str, List[float]],
    generations: List[int],
    title: str = "Evolution Progress",
    save_path: Optional[str] = None,
    show: bool = False,
    log_scale: bool = False,
) -> Any:
    """Plot fitness over generations during evolution.

    Shows max, mean, and median fitness trajectories with
    shaded standard deviation region.

    Args:
        fitness_history: Dict with 'max', 'mean', 'min', 'std' fitness lists.
        generations: List of generation numbers.
        title: Plot title.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.
        log_scale: Whether to use log scale for y-axis.

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))

    gens = np.array(generations) if generations else np.arange(len(fitness_history.get("mean", [])))

    # Main fitness curves
    if "max" in fitness_history and fitness_history["max"]:
        ax.plot(gens, fitness_history["max"], "b-", linewidth=2, label="Max Fitness", alpha=0.8)

    if "mean" in fitness_history and fitness_history["mean"]:
        mean_vals = np.array(fitness_history["mean"])
        ax.plot(gens, mean_vals, "g-", linewidth=2, label="Mean Fitness", alpha=0.8)

        # Shaded standard deviation
        if "std" in fitness_history and fitness_history["std"]:
            std_vals = np.array(fitness_history["std"])
            ax.fill_between(
                gens,
                mean_vals - std_vals,
                mean_vals + std_vals,
                alpha=0.15,
                color="g",
                label="±1 Std Dev",
            )

    if "median" in fitness_history and fitness_history["median"]:
        ax.plot(gens, fitness_history["median"], "y--", linewidth=1.5,
                label="Median Fitness", alpha=0.7)

    if "min" in fitness_history and fitness_history["min"]:
        ax.plot(gens, fitness_history["min"], "r-", linewidth=1,
                label="Min Fitness", alpha=0.5)

    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    if log_scale:
        ax.set_yscale("log")

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved evolution progress plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax


def plot_diversity_heatmap(
    history: Dict[int, List[float]],
    title: str = "Population Diversity Over Time",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot a heatmap of population diversity across generations.

    Shows how pairwise genome distances evolve, revealing
    exploration vs exploitation patterns.

    Args:
        history: Dict mapping generation -> list of pairwise distances.
        title: Plot title.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt

    if not history:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No diversity history available",
                ha="center", va="center", transform=ax.transAxes)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return fig, ax

    generations = sorted(history.keys())

    # Build a matrix: each row is a generation, each column is a distance bin
    max_dist = max(max(dists) for dists in history.values() if dists) if any(
        dists for dists in history.values() if dists
    ) else 1.0
    n_bins = 20

    matrix = np.zeros((len(generations), n_bins))
    for i, gen in enumerate(generations):
        dists = history[gen]
        if dists:
            hist, _ = np.histogram(dists, bins=n_bins, range=(0, max_dist), density=True)
            matrix[i] = hist

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest",
                   extent=[0, max_dist, generations[-1], generations[0]])

    plt.colorbar(im, ax=ax, label="Density")
    ax.set_xlabel("Pairwise Distance")
    ax.set_ylabel("Generation")
    ax.set_title(title)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved diversity heatmap to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax
