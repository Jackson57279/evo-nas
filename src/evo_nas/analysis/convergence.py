"""Convergence analysis for evolutionary NAS runs."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome
from evo_nas.core.population import Population

logger = logging.getLogger(__name__)


class ConvergenceAnalyzer:
    """Analyzes convergence behavior of evolutionary NAS runs.

    Tracks fitness trajectories, diversity trends, and generational
    distance to assess whether the search is converging properly.
    """

    def __init__(self) -> None:
        """Initialize convergence analyzer."""
        self._fitness_history: Dict[int, Dict[str, float]] = {}
        self._diversity_history: Dict[int, float] = {}

    def record_generation(
        self, population: Population, generation: int
    ) -> None:
        """Record statistics for a generation.

        Args:
            population: Current population.
            generation: Generation number.
        """
        stats = population.get_stats()
        self._fitness_history[generation] = {
            "mean": stats["mean"],
            "max": stats["max"],
            "min": stats["min"],
            "std": stats["std"],
            "median": stats["median"],
        }

        div = population.get_diversity_metrics()
        self._diversity_history[generation] = div.get("mean_hamming", 0.0)

    def fitness_convergence(self) -> Dict[str, List[float]]:
        """Get fitness convergence curves.

        Returns:
            Dict with 'mean', 'max', 'min', 'std' lists over generations.
        """
        generations = sorted(self._fitness_history.keys())
        return {
            "generations": generations,
            "mean": [self._fitness_history[g]["mean"] for g in generations],
            "max": [self._fitness_history[g]["max"] for g in generations],
            "min": [self._fitness_history[g]["min"] for g in generations],
            "std": [self._fitness_history[g]["std"] for g in generations],
            "median": [self._fitness_history[g]["median"] for g in generations],
        }

    def diversity_trend(self) -> Tuple[List[int], List[float]]:
        """Get diversity trend over generations.

        Returns:
            (generations, diversity_values) tuple.
        """
        generations = sorted(self._diversity_history.keys())
        values = [self._diversity_history[g] for g in generations]
        return generations, values

    def generational_distance(self) -> List[float]:
        """Compute generational distance between consecutive generations.

        Measures how much the population changes between generations.

        Returns:
            List of distances (one fewer than total generations).
        """
        gens = sorted(self._fitness_history.keys())
        distances = []
        for i in range(1, len(gens)):
            prev = self._fitness_history[gens[i - 1]]
            curr = self._fitness_history[gens[i]]
            dist = float(np.sqrt(
                (curr["mean"] - prev["mean"]) ** 2 +
                (curr["max"] - prev["max"]) ** 2
            ))
            distances.append(dist)
        return distances

    def convergence_speed(self, threshold: float = 0.01) -> int:
        """Estimate how many generations to reach convergence.

        Convergence is defined as the generation where max fitness
        improvement over the last 3 generations drops below threshold.

        Args:
            threshold: Minimum relative improvement to consider as converged.

        Returns:
            Generation at which convergence was reached (0 = not converged).
        """
        data = self.fitness_convergence()
        max_vals = data["max"]
        generations = data["generations"]

        if len(max_vals) < 4:
            return 0

        for i in range(3, len(max_vals)):
            recent = max_vals[i - 3:i + 1]
            improvements = []
            for j in range(1, len(recent)):
                if recent[j - 1] > 0:
                    imp = (recent[j] - recent[j - 1]) / abs(recent[j - 1])
                else:
                    imp = recent[j] - recent[j - 1]
                improvements.append(imp)

            if all(abs(imp) < threshold for imp in improvements):
                return int(generations[i])

        return 0

    def is_stagnated(
        self, window: int = 5, tolerance: float = 0.001
    ) -> bool:
        """Check if the search has stagnated.

        Args:
            window: Number of recent generations to check.
            tolerance: Maximum acceptable fitness change.

        Returns:
            True if max fitness hasn't improved significantly.
        """
        data = self.fitness_convergence()
        max_vals = data["max"]
        if len(max_vals) < window:
            return False

        recent = max_vals[-window:]
        return max(recent) - min(recent) < tolerance

    def summary(self) -> Dict[str, float]:
        """Get a summary of convergence analysis.

        Returns:
            Dictionary with convergence metrics.
        """
        data = self.fitness_convergence()
        if not data["generations"]:
            return {
                "total_generations": 0,
                "best_fitness": 0.0,
                "final_mean_fitness": 0.0,
                "convergence_gen": 0,
                "is_stagnated": True,
            }

        return {
            "total_generations": len(data["generations"]),
            "best_fitness": float(max(data["max"])),
            "final_mean_fitness": float(data["mean"][-1]) if data["mean"] else 0.0,
            "convergence_gen": self.convergence_speed(),
            "is_stagnated": float(self.is_stagnated()),
        }
