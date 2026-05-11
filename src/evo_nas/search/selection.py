"""Selection strategies for evolutionary NAS.

Provides various methods for selecting parents from a population
based on fitness, rank, or multi-objective criteria.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Callable, List, Optional

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


class SelectionStrategy(ABC):
    """Abstract base class for selection strategies."""

    @abstractmethod
    def select(
        self,
        genomes: List[Genome],
        n: int,
        fitness_fn: Optional[Callable[[Genome], float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Genome]:
        """Select n individuals from the population.

        Args:
            genomes: List of genomes to select from.
            n: Number of individuals to select.
            fitness_fn: Optional function to get fitness (uses g.fitness if None).
            rng: Optional numpy random generator.

        Returns:
            List of n selected genomes (may include duplicates).
        """
        ...


class TournamentSelection(SelectionStrategy):
    """Tournament selection.

    Randomly picks k individuals and selects the best one.
    Repeated n times to form the selected set.
    """

    def __init__(self, tournament_size: int = 3) -> None:
        """Initialize tournament selection.

        Args:
            tournament_size: Number of individuals in each tournament.
        """
        self.tournament_size = tournament_size

    def select(
        self,
        genomes: List[Genome],
        n: int,
        fitness_fn: Optional[Callable[[Genome], float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Genome]:
        """Select n individuals via tournament selection."""
        if rng is None:
            rng = np.random.default_rng()

        if not genomes:
            return []

        selected = []
        pop_size = len(genomes)
        tournament_size = min(self.tournament_size, pop_size)

        for _ in range(n):
            indices = rng.integers(0, pop_size, size=tournament_size)
            candidates = [genomes[i] for i in indices]

            if fitness_fn is not None:
                best = max(candidates, key=fitness_fn)
            else:
                best = max(candidates, key=lambda g: g.fitness if g.fitness is not None else float("-inf"))

            selected.append(best)

        return selected


class RouletteSelection(SelectionStrategy):
    """Fitness-proportional (roulette wheel) selection.

    Individuals are selected with probability proportional to their fitness.
    Assumes positive fitness values. If fitness values are negative or zero,
    a rank-based shift is applied.
    """

    def select(
        self,
        genomes: List[Genome],
        n: int,
        fitness_fn: Optional[Callable[[Genome], float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Genome]:
        """Select n individuals via roulette wheel selection."""
        if rng is None:
            rng = np.random.default_rng()

        if not genomes:
            return []

        if fitness_fn is not None:
            fitnesses = np.array([fitness_fn(g) for g in genomes], dtype=np.float64)
        else:
            fitnesses = np.array([g.fitness if g.fitness is not None else float("-inf")
                                  for g in genomes], dtype=np.float64)

        # Handle negative/inf values
        valid_mask = np.isfinite(fitnesses)
        if not np.any(valid_mask):
            # All invalid: select uniformly
            indices = rng.integers(0, len(genomes), size=n)
            return [genomes[i] for i in indices]

        # Shift to make all positive
        min_fit = np.min(fitnesses[valid_mask])
        if min_fit < 0:
            fitnesses = fitnesses - min_fit + 1e-10
        elif min_fit == 0:
            fitnesses = fitnesses + 1e-10

        fitnesses[~valid_mask] = 0.0

        total_fitness = np.sum(fitnesses)
        if total_fitness <= 0:
            indices = rng.integers(0, len(genomes), size=n)
            return [genomes[i] for i in indices]

        probabilities = fitnesses / total_fitness
        indices = rng.choice(len(genomes), size=n, p=probabilities)
        return [genomes[i] for i in indices]


class RankSelection(SelectionStrategy):
    """Rank-based selection.

    Individuals are ranked by fitness and selection probability is
    linearly proportional to rank. Reduces selection pressure compared
    to roulette and maintains diversity.
    """

    def __init__(self, selective_pressure: float = 1.5) -> None:
        """Initialize rank selection.

        Args:
            selective_pressure: Controls how much better ranks are favored
                (1.0 = uniform, 2.0 = strong pressure).
        """
        self.selective_pressure = selective_pressure

    def select(
        self,
        genomes: List[Genome],
        n: int,
        fitness_fn: Optional[Callable[[Genome], float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Genome]:
        """Select n individuals via rank-based selection."""
        if rng is None:
            rng = np.random.default_rng()

        if not genomes:
            return []

        if fitness_fn is not None:
            ranked = sorted(genomes, key=fitness_fn, reverse=True)
        else:
            ranked = sorted(genomes, key=lambda g: g.fitness if g.fitness is not None
                            else float("-inf"), reverse=True)

        pop_size = len(ranked)
        # Linear ranking: best gets selective_pressure * uniform probability
        sp = min(self.selective_pressure, 2.0)
        ranks = np.arange(pop_size, dtype=np.float64)
        probabilities = (2.0 - sp) / pop_size + 2.0 * ranks * (sp - 1.0) / (pop_size * (pop_size - 1))
        probabilities = probabilities[::-1]  # best first
        probabilities = probabilities / np.sum(probabilities)

        indices = rng.choice(pop_size, size=n, p=probabilities)
        return [ranked[i] for i in indices]


class NSGASelection(SelectionStrategy):
    """NSGA-II selection using non-dominated sorting and crowding distance.

    Selects parents based on Pareto rank (non-dominated front) and
    crowding distance (diversity within each front).
    """

    def __init__(self, tournament_size: int = 3) -> None:
        """Initialize NSGA selection.

        Args:
            tournament_size: Tournament size for selection.
        """
        self.tournament_size = tournament_size

    def select(
        self,
        genomes: List[Genome],
        n: int,
        fitness_fn: Optional[Callable[[Genome], float]] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> List[Genome]:
        """Select n individuals using NSGA-II's crowded tournament."""
        if rng is None:
            rng = np.random.default_rng()

        if not genomes:
            return []

        pop_size = len(genomes)
        tournament_size = min(self.tournament_size, pop_size)

        # Compute non-dominated fronts
        fronts = self._non_dominated_sort(genomes)
        crowding_distances = self._crowding_distance(genomes, fronts)

        selected = []
        for _ in range(n):
            indices = rng.integers(0, pop_size, size=tournament_size)
            best_idx = indices[0]

            for idx in indices[1:]:
                # Lower front number is better
                front_compare = self._get_front_rank(fronts, idx) - self._get_front_rank(fronts, best_idx)
                if front_compare < 0:
                    best_idx = idx
                elif front_compare == 0:
                    # Higher crowding distance is better
                    if crowding_distances[idx] > crowding_distances[best_idx]:
                        best_idx = idx

            selected.append(genomes[best_idx])

        return selected

    def _get_front_rank(self, fronts: List[List[int]], idx: int) -> int:
        """Get the front rank for an individual."""
        for rank, front in enumerate(fronts):
            if idx in front:
                return rank
        return len(fronts)

    def _non_dominated_sort(self, genomes: List[Genome]) -> List[List[int]]:
        """Perform non-dominated sorting.

        Assumes fitness is the first objective (maximize) and
        parameter count (negative) is the second objective (maximize).
        """
        n = len(genomes)
        if n == 0:
            return []

        # Extract objectives: fitness (maximize) and -complexity (maximize)
        objectives = np.zeros((n, 2))
        for i, g in enumerate(genomes):
            objectives[i, 0] = g.fitness if g.fitness is not None else -1e6
            objectives[i, 1] = -g.compute_num_params()

        fronts = []
        remaining = set(range(n))

        while remaining:
            front = []
            for i in list(remaining):
                dominated = False
                for j in remaining:
                    if i == j:
                        continue
                    # Check if j dominates i
                    if (objectives[j, 0] >= objectives[i, 0] and
                        objectives[j, 1] >= objectives[i, 1] and
                        (objectives[j, 0] > objectives[i, 0] or
                         objectives[j, 1] > objectives[i, 1])):
                        dominated = True
                        break

                if not dominated:
                    front.append(i)

            if not front:
                front = list(remaining)

            fronts.append(front)
            for idx in front:
                remaining.remove(idx)

        return fronts

    def _crowding_distance(
        self, genomes: List[Genome], fronts: List[List[int]]
    ) -> np.ndarray:
        """Compute crowding distance for each individual."""
        n = len(genomes)
        distances = np.zeros(n)

        for front in fronts:
            if len(front) <= 2:
                for idx in front:
                    distances[idx] = float("inf")
                continue

            m = len(front)
            # Sort by fitness
            front_fitness = [(idx, genomes[idx].fitness if genomes[idx].fitness is not None else -1e6)
                             for idx in front]
            front_fitness.sort(key=lambda x: x[1])

            # Sort by negative params
            front_params = [(idx, -genomes[idx].compute_num_params()) for idx in front]
            front_params.sort(key=lambda x: x[1])

            # Boundaries
            distances[front_fitness[0][0]] = float("inf")
            distances[front_fitness[-1][0]] = float("inf")

            # Crowding distance for fitness objective
            f_min = front_fitness[0][1]
            f_max = front_fitness[-1][1]
            f_range = f_max - f_min if f_max > f_min else 1.0

            for k in range(1, m - 1):
                idx = front_fitness[k][0]
                if np.isfinite(distances[idx]):
                    distances[idx] += (front_fitness[k + 1][1] - front_fitness[k - 1][1]) / f_range

            # Crowding distance for complexity objective
            c_min = front_params[0][1]
            c_max = front_params[-1][1]
            c_range = c_max - c_min if c_max > c_min else 1.0

            for k in range(1, m - 1):
                idx = front_params[k][0]
                if np.isfinite(distances[idx]):
                    distances[idx] += (front_params[k + 1][1] - front_params[k - 1][1]) / c_range

        return distances
