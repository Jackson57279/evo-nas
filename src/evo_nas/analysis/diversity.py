"""Population diversity metrics for evolutionary NAS."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np

from evo_nas.core.genome import Genome
from evo_nas.core.population import _genome_hamming_distance

logger = logging.getLogger(__name__)


class DiversityAnalyzer:
    """Analyzes population diversity across multiple dimensions.

    Tracks genotypic diversity (genome structure differences),
    phenotypic diversity (performance variance), and novelty scores
    to help maintain exploration in the evolutionary search.
    """

    def __init__(self) -> None:
        """Initialize diversity analyzer."""
        self._history: Dict[int, Dict[str, float]] = {}

    def genotypic_diversity(self, genomes: List[Genome]) -> float:
        """Compute mean pairwise Hamming distance between genomes.

        Measures architectural diversity based on layer types,
        parameters, and skip connections.

        Args:
            genomes: List of genomes to analyze.

        Returns:
            Mean pairwise distance (0 = identical, higher = more diverse).
        """
        if len(genomes) < 2:
            return 0.0

        n = min(len(genomes), 100)  # Sample for speed with large populations
        indices = np.random.choice(len(genomes), n, replace=False)

        total_dist = 0.0
        count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total_dist += _genome_hamming_distance(
                    genomes[indices[i]], genomes[indices[j]]
                )
                count += 1

        return total_dist / count if count > 0 else 0.0

    def phenotypic_diversity(self, genomes: List[Genome]) -> float:
        """Compute performance variance across the population.

        High phenotypic diversity indicates the population spans
        a wide range of fitness values.

        Args:
            genomes: List of evaluated genomes.

        Returns:
            Standard deviation of fitness values (0 if all same).
        """
        fitnesses = [g.fitness for g in genomes if g.fitness is not None]
        if len(fitnesses) < 2:
            return 0.0
        return float(np.std(fitnesses))

    def novelty_score(
        self,
        genome: Genome,
        reference_genomes: List[Genome],
        k: int = 5,
    ) -> float:
        """Compute novelty score as mean distance to k-nearest neighbors.

        Higher scores indicate more novel/unique architectures.

        Args:
            genome: The genome to score.
            reference_genomes: Population to compare against.
            k: Number of nearest neighbors to consider.

        Returns:
            Novelty score (mean distance to k nearest neighbors).
        """
        if not reference_genomes:
            return 1.0

        distances = [
            _genome_hamming_distance(genome, ref)
            for ref in reference_genomes
        ]
        distances.sort()

        k = min(k, len(distances))
        return float(np.mean(distances[:k]))

    def compute_all(self, genomes: List[Genome]) -> Dict[str, float]:
        """Compute all diversity metrics.

        Args:
            genomes: List of genomes to analyze.

        Returns:
            Dictionary with all diversity metrics.
        """
        return {
            "genotypic_diversity": self.genotypic_diversity(genomes),
            "phenotypic_diversity": self.phenotypic_diversity(genomes),
            "population_size": len(genomes),
            "evaluated_ratio": sum(1 for g in genomes if g.fitness is not None) / max(1, len(genomes)),
        }

    def record(self, generation: int, genomes: List[Genome]) -> None:
        """Record diversity metrics for a generation.

        Args:
            generation: Current generation number.
            genomes: Population genomes.
        """
        self._history[generation] = self.compute_all(genomes)

    def get_history(self) -> Dict[int, Dict[str, float]]:
        """Get recorded diversity history.

        Returns:
            Dict mapping generation -> diversity metrics.
        """
        return dict(self._history)
