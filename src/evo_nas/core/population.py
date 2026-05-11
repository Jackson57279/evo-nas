"""Population management for evolutionary NAS."""

from __future__ import annotations

import copy
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)


class Population:
    """Manages a collection of genomes across generations.

    Tracks the full set of individuals, their fitness values,
    and provides statistics and selection utilities.

    Attributes:
        generation: Current generation number.
    """

    def __init__(self, genomes: Optional[List[Genome]] = None, generation: int = 0) -> None:
        """Initialize population.

        Args:
            genomes: Initial list of genomes.
            generation: Starting generation number.
        """
        self._genomes: List[Genome] = list(genomes) if genomes else []
        self.generation: int = generation
        self._history: Dict[int, List[Genome]] = {}  # generation -> snapshot

    @property
    def size(self) -> int:
        """Return the number of individuals in the population."""
        return len(self._genomes)

    @property
    def genomes(self) -> List[Genome]:
        """Return the list of genomes (read-only access)."""
        return self._genomes

    def add(self, genomes: List[Genome]) -> None:
        """Add individuals to the population.

        Args:
            genomes: List of genomes to add.
        """
        self._genomes.extend(genomes)

    def remove(self, indices: List[int]) -> None:
        """Remove individuals at given indices.

        Args:
            indices: List of indices to remove (sorted descending handled internally).
        """
        for idx in sorted(indices, reverse=True):
            if 0 <= idx < len(self._genomes):
                self._genomes.pop(idx)

    def get_fitnesses(self) -> np.ndarray:
        """Get fitness array for all evaluated individuals.

        Returns:
            Numpy array of fitness values. Unevaluated individuals are set to -inf.
        """
        fitnesses = []
        for g in self._genomes:
            if g.fitness is not None:
                fitnesses.append(g.fitness)
            else:
                fitnesses.append(float("-inf"))
        return np.array(fitnesses, dtype=np.float32)

    def get_stats(self) -> Dict[str, float]:
        """Compute population fitness statistics.

        Returns:
            Dictionary with keys: mean, max, min, std, median, count.
            Returns zeros if no evaluated individuals exist.
        """
        fitnesses = [g.fitness for g in self._genomes if g.fitness is not None]
        if not fitnesses:
            return {"mean": 0.0, "max": 0.0, "min": 0.0, "std": 0.0, "median": 0.0, "count": 0}

        return {
            "mean": float(np.mean(fitnesses)),
            "max": float(np.max(fitnesses)),
            "min": float(np.min(fitnesses)),
            "std": float(np.std(fitnesses)),
            "median": float(np.median(fitnesses)),
            "count": len(fitnesses),
        }

    def keep_best(self, n: int) -> None:
        """Keep only the top n individuals by fitness.

        Args:
            n: Number of best individuals to retain.
        """
        if n <= 0:
            self._genomes = []
            return

        evaluated = [(i, g) for i, g in enumerate(self._genomes) if g.fitness is not None]
        evaluated.sort(key=lambda x: x[1].fitness, reverse=True)  # type: ignore[operator]

        # Keep top n evaluated
        best = evaluated[:n]

        # Add any unevaluated if we have room
        unevaluated = [g for g in self._genomes if g.fitness is None]
        remaining = n - len(best)
        if remaining > 0:
            best.extend((None, g) for g in unevaluated[:remaining])

        self._genomes = [g for _, g in best]

    def age(self) -> None:
        """Increment the generation counter."""
        self.generation += 1

    def get_best(self) -> Optional[Genome]:
        """Return the genome with highest fitness.

        Returns:
            Best genome or None if population is empty.
        """
        evaluated = [g for g in self._genomes if g.fitness is not None]
        if not evaluated:
            return None
        return max(evaluated, key=lambda g: g.fitness)  # type: ignore[return-value, arg-type]

    def get_worst(self) -> Optional[Genome]:
        """Return the genome with lowest fitness.

        Returns:
            Worst genome or None if population is empty.
        """
        evaluated = [g for g in self._genomes if g.fitness is not None]
        if not evaluated:
            return None
        return min(evaluated, key=lambda g: g.fitness)  # type: ignore[return-value, arg-type]

    def sort_by_fitness(self, reverse: bool = True) -> List[Genome]:
        """Return genomes sorted by fitness.

        Args:
            reverse: If True, sort descending (best first).

        Returns:
            Sorted list of genomes.
        """
        evaluated = [(g.fitness if g.fitness is not None else float("-inf"), g)
                     for g in self._genomes]
        evaluated.sort(key=lambda x: x[0], reverse=reverse)
        return [g for _, g in evaluated]

    def snapshot(self) -> None:
        """Save a snapshot of current population for history tracking."""
        self._history[self.generation] = copy.deepcopy(self._genomes)

    def get_history(self) -> Dict[int, List[Genome]]:
        """Get population history snapshots."""
        return dict(self._history)

    def get_diversity_metrics(self) -> Dict[str, float]:
        """Compute basic diversity metrics.

        Returns:
            Dictionary with genotypic diversity measures.
        """
        if len(self._genomes) < 2:
            return {"mean_hamming": 0.0, "min_hamming": 0.0, "max_hamming": 0.0}

        n = len(self._genomes)
        hamming_dists = []

        for i in range(min(n, 50)):  # sample for speed
            for j in range(i + 1, min(n, 50)):
                g1 = self._genomes[i]
                g2 = self._genomes[j]
                dist = _genome_hamming_distance(g1, g2)
                hamming_dists.append(dist)

        if not hamming_dists:
            return {"mean_hamming": 0.0, "min_hamming": 0.0, "max_hamming": 0.0}

        return {
            "mean_hamming": float(np.mean(hamming_dists)),
            "min_hamming": float(np.min(hamming_dists)),
            "max_hamming": float(np.max(hamming_dists)),
        }

    def __len__(self) -> int:
        return len(self._genomes)

    def __getitem__(self, idx: int) -> Genome:
        return self._genomes[idx]

    def __iter__(self):
        return iter(self._genomes)

    def __repr__(self) -> str:
        stats = self.get_stats()
        return (
            f"Population(gen={self.generation}, size={self.size}, "
            f"mean_fit={stats['mean']:.4f}, max_fit={stats['max']:.4f})"
        )


def _genome_hamming_distance(g1: Genome, g2: Genome) -> float:
    """Compute Hamming-like distance between two genomes.

    Measures differences in layer count, layer types, and skip connections.

    Args:
        g1: First genome.
        g2: Second genome.

    Returns:
        Distance value (higher = more different).
    """
    dist = 0.0

    # Layer count difference
    dist += abs(len(g1.layers) - len(g2.layers)) * 0.5

    # Layer type differences
    for i in range(min(len(g1.layers), len(g2.layers))):
        if g1.layers[i].op_type != g2.layers[i].op_type:
            dist += 1.0
        else:
            # Parameter differences
            all_keys = set(g1.layers[i].params.keys()) | set(g2.layers[i].params.keys())
            for k in all_keys:
                v1 = g1.layers[i].params.get(k)
                v2 = g2.layers[i].params.get(k)
                if v1 != v2:
                    dist += 0.5

    # Skip connection differences
    g1_sc = set(g1.skip_connections)
    g2_sc = set(g2.skip_connections)
    dist += len(g1_sc ^ g2_sc) * 0.3  # symmetric difference

    return dist
