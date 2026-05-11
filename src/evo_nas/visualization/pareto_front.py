"""Pareto frontier and parameter importance visualization."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome
from evo_nas.analysis.pareto import ParetoFrontier
from evo_nas.analysis.importance import ImportanceAnalyzer

logger = logging.getLogger(__name__)


def plot_pareto_frontier(
    genomes: List[Genome],
    fitness_label: str = "Fitness (Accuracy)",
    complexity_label: str = "Complexity (Params)",
    title: str = "Pareto Frontier: Fitness vs Complexity",
    save_path: Optional[str] = None,
    show: bool = False,
    highlight_pareto: bool = True,
) -> Any:
    """Plot the Pareto frontier showing fitness vs complexity trade-off.

    Each point is an evaluated genome. Non-dominated (Pareto-optimal)
    solutions are highlighted and connected.

    Args:
        genomes: List of evaluated genomes.
        fitness_label: Label for fitness axis.
        complexity_label: Label for complexity axis.
        title: Plot title.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.
        highlight_pareto: Whether to highlight Pareto-optimal points.

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt

    evaluated = [(g, g.fitness, float(g.compute_num_params()))
                 for g in genomes if g.fitness is not None]
    if len(evaluated) < 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, "Need at least 2 evaluated genomes",
                ha="center", va="center", transform=ax.transAxes)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return fig, ax

    fig, ax = plt.subplots(figsize=(10, 8))

    all_genomes = [g for g, _, _ in evaluated]
    fitnesses = np.array([f for _, f, _ in evaluated])
    complexities = np.array([c for _, _, c in evaluated])

    # Main scatter
    sc = ax.scatter(
        complexities, fitnesses,
        c=fitnesses, cmap="viridis", alpha=0.6, s=40,
        edgecolors="gray", linewidths=0.5,
    )
    plt.colorbar(sc, ax=ax, label=fitness_label)

    # Pareto front
    if highlight_pareto:
        frontier = ParetoFrontier()
        pareto_genomes = frontier.compute(all_genomes)

        if pareto_genomes:
            pareto_fitnesses = [g.fitness for g in pareto_genomes]
            pareto_complexities = [float(g.compute_num_params()) for g in pareto_genomes]

            # Sort by complexity for the line
            sort_idx = np.argsort(pareto_complexities)
            sorted_complexity = np.array(pareto_complexities)[sort_idx]
            sorted_fitness = np.array(pareto_fitnesses)[sort_idx]

            ax.plot(
                sorted_complexity, sorted_fitness,
                "r--", linewidth=2, alpha=0.8, label="Pareto Front",
            )
            ax.scatter(
                sorted_complexity, sorted_fitness,
                c="red", s=80, marker="D", edgecolors="black",
                linewidths=1, zorder=5, label="Pareto-optimal",
            )

    # Best fitness annotation
    best_idx = np.argmax(fitnesses)
    ax.annotate(
        f"Best: {fitnesses[best_idx]:.4f}",
        xy=(complexities[best_idx], fitnesses[best_idx]),
        xytext=(5, 5), textcoords="offset points",
        fontsize=9, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="black", lw=1),
    )

    ax.set_xlabel(complexity_label)
    ax.set_ylabel(fitness_label)
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved Pareto frontier plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax


def plot_parameter_importance(
    importances: Dict[str, float],
    title: str = "Architecture Parameter Importance",
    top_n: int = 10,
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot a horizontal bar chart of parameter importance.

    Shows which architectural parameters most influence performance.

    Args:
        importances: Dict mapping parameter names to importance scores.
        title: Plot title.
        top_n: Number of top features to display.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt

    if not importances:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "No importance data available",
                ha="center", va="center", transform=ax.transAxes)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return fig, ax

    # Sort by importance and take top N
    sorted_items = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    top_items = sorted_items[:top_n]

    names = [item[0] for item in top_items]
    scores = [item[1] for item in top_items]

    fig, ax = plt.subplots(figsize=(10, max(4, len(names) * 0.4)))

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(names)))
    bars = ax.barh(range(len(names)), scores, color=colors[::-1], edgecolor="gray")

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, axis="x")

    # Add value labels
    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_width() + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.4f}",
            va="center", fontsize=8,
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved parameter importance plot to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax
