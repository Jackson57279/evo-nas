"""Pareto frontier computation for multi-objective NAS."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


class ParetoFrontier:
    """Computes and analyzes Pareto-optimal architectures.

    Handles the trade-off between fitness (accuracy) and complexity
    (parameter count, FLOPs) to find non-dominated solutions.
    """

    def __init__(self, maximize_fitness: bool = True) -> None:
        """Initialize Pareto frontier analyzer.

        Args:
            maximize_fitness: Whether fitness is maximized (True) or minimized (False).
        """
        self.maximize_fitness = maximize_fitness

    def compute(
        self,
        genomes: List[Genome],
        fitness_key: str = "fitness",
        complexity_key: str = "params",
    ) -> List[Genome]:
        """Find Pareto-optimal genomes.

        A genome A dominates genome B if:
        - A has better or equal fitness AND lower or equal complexity
        - A is strictly better in at least one objective

        Args:
            genomes: List of evaluated genomes.
            fitness_key: Attribute name for fitness ('fitness') or metrics key.
            complexity_key: Metrics key for complexity ('params').

        Returns:
            List of Pareto-optimal genomes (non-dominated set).
        """
        if not genomes:
            return []

        n = len(genomes)
        # Extract objectives
        objectives = np.zeros((n, 2))
        for i, g in enumerate(genomes):
            fit = g.fitness if fitness_key == "fitness" else g.extra_metrics.get(fitness_key, 0.0)
            if fit is None:
                fit = -1e6
            objectives[i, 0] = fit

            comp = g.extra_metrics.get(complexity_key, float(g.compute_num_params()))
            objectives[i, 1] = comp

        # Determine domination direction
        # Fitness: maximize (so higher is better)
        # Complexity: minimize (so lower is better)
        fit_sign = 1.0 if self.maximize_fitness else -1.0

        pareto_mask = np.ones(n, dtype=bool)
        for i in range(n):
            if not pareto_mask[i]:
                continue
            for j in range(n):
                if i == j or not pareto_mask[j]:
                    continue
                # Check if j dominates i
                j_dominates_i = (
                    (fit_sign * objectives[j, 0] > fit_sign * objectives[i, 0] and
                     -objectives[j, 1] >= -objectives[i, 1]) or
                    (fit_sign * objectives[j, 0] >= fit_sign * objectives[i, 0] and
                     -objectives[j, 1] > -objectives[i, 1])
                )
                if j_dominates_i:
                    pareto_mask[i] = False
                    break
                # Check if i dominates j
                i_dominates_j = (
                    (fit_sign * objectives[i, 0] > fit_sign * objectives[j, 0] and
                     -objectives[i, 1] >= -objectives[j, 1]) or
                    (fit_sign * objectives[i, 0] >= fit_sign * objectives[j, 0] and
                     -objectives[i, 1] > -objectives[j, 1])
                )
                if i_dominates_j:
                    pareto_mask[j] = False

        pareto_genomes = [genomes[i] for i in range(n) if pareto_mask[i]]
        logger.info(f"Pareto front: {len(pareto_genomes)}/{n} genomes are non-dominated")
        return pareto_genomes

    def hypervolume(
        self,
        genomes: List[Genome],
        reference_point: Optional[Tuple[float, float]] = None,
    ) -> float:
        """Compute the hypervolume indicator for the Pareto front.

        Hypervolume measures the volume of the objective space dominated
        by the Pareto front, relative to a reference point.

        Args:
            genomes: List of evaluated genomes.
            reference_point: (fitness, complexity) reference point.
                Defaults to (0, max_params * 1.1).

        Returns:
            Hypervolume value (higher is better).
        """
        if not genomes:
            return 0.0

        pareto = self.compute(genomes)
        if not pareto:
            return 0.0

        objectives = []
        for g in pareto:
            fit = g.fitness if g.fitness is not None else 0.0
            comp = float(g.compute_num_params())
            objectives.append([fit, comp])

        objectives = np.array(objectives)

        if reference_point is None:
            ref_fitness = min(0.0, np.min(objectives[:, 0]) - 0.1)
            ref_complexity = np.max(objectives[:, 1]) * 1.1
        else:
            ref_fitness, ref_complexity = reference_point

        # Sort by fitness (ascending for hypervolume calculation)
        sorted_idx = np.argsort(objectives[:, 0])
        sorted_obj = objectives[sorted_idx]

        if self.maximize_fitness:
            # For maximization, we want area above the reference
            volume = 0.0
            prev_fitness = ref_fitness
            for _, comp in reversed(sorted_obj):
                width = max(0.0, comp)  # complexity is always positive
                height = max(0.0, ref_complexity - comp)
                volume += width * height
            return volume

        volume = 0.0
        prev_complexity = ref_complexity
        for fit, comp in sorted_obj:
            width = max(0.0, fit - ref_fitness)
            height = max(0.0, prev_complexity - comp)
            volume += width * height
            prev_complexity = comp
        return volume

    def distance_to_reference(
        self,
        genome: Genome,
        reference_fitness: float,
        reference_complexity: float,
    ) -> float:
        """Compute Euclidean distance from a genome to a reference point.

        Args:
            genome: The genome to measure.
            reference_fitness: Target fitness value.
            reference_complexity: Target complexity value.

        Returns:
            Euclidean distance to the reference point.
        """
        fit = genome.fitness if genome.fitness is not None else 0.0
        comp = float(genome.compute_num_params())
        return float(np.sqrt((fit - reference_fitness) ** 2 + (comp - reference_complexity) ** 2))

    def get_front_statistics(self, genomes: List[Genome]) -> Dict[str, float]:
        """Get summary statistics of the Pareto front.

        Args:
            genomes: List of evaluated genomes.

        Returns:
            Dictionary with front statistics.
        """
        pareto = self.compute(genomes)

        if not pareto:
            return {
                "n_front": 0,
                "best_fitness": 0.0,
                "median_fitness": 0.0,
                "best_complexity": 0.0,
                "median_complexity": 0.0,
                "hypervolume": 0.0,
            }

        fitnesses = [g.fitness for g in pareto if g.fitness is not None]
        complexities = [float(g.compute_num_params()) for g in pareto]

        return {
            "n_front": len(pareto),
            "best_fitness": float(max(fitnesses)) if fitnesses else 0.0,
            "median_fitness": float(np.median(fitnesses)) if fitnesses else 0.0,
            "best_complexity": float(min(complexities)) if complexities else 0.0,
            "median_complexity": float(np.median(complexities)) if complexities else 0.0,
            "hypervolume": self.hypervolume(genomes),
        }
