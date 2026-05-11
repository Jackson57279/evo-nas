"""Tests for Pareto frontier computation."""

import pytest
import numpy as np
from evo_nas.analysis.pareto import ParetoFrontier
from evo_nas.core.genome import Genome, LayerConfig


@pytest.fixture
def genomes():
    """Create genomes with varying fitness and complexity."""
    genomes = []
    configs = [
        (0.9, 1000),
        (0.85, 500),
        (0.8, 200),
        (0.7, 100),
        (0.95, 2000),
        (0.6, 50),
        (0.88, 800),
        (0.75, 150),
    ]
    for fitness, params in configs:
        g = Genome(layers=[LayerConfig("linear", {"out_features": params // 10})])
        g.fitness = fitness
        g.extra_metrics["params"] = float(params)
        genomes.append(g)
    return genomes


class TestParetoFrontier:
    def test_compute_returns_pareto_set(self, genomes):
        frontier = ParetoFrontier()
        pareto = frontier.compute(genomes)
        assert len(pareto) > 0
        assert len(pareto) <= len(genomes)

    def test_non_dominated_property(self, genomes):
        frontier = ParetoFrontier()
        pareto = frontier.compute(genomes)
        for i, g1 in enumerate(pareto):
            for j, g2 in enumerate(pareto):
                if i != j:
                    # Neither should dominate the other
                    dominates = (
                        (g1.fitness >= g2.fitness and
                         g1.compute_num_params() <= g2.compute_num_params()) and
                        (g1.fitness > g2.fitness or
                         g1.compute_num_params() < g2.compute_num_params())
                    )
                    assert not dominates

    def test_empty_genomes(self):
        frontier = ParetoFrontier()
        pareto = frontier.compute([])
        assert pareto == []

    def test_single_genome(self, genomes):
        frontier = ParetoFrontier()
        pareto = frontier.compute([genomes[0]])
        assert len(pareto) == 1

    def test_hypervolume_positive(self, genomes):
        frontier = ParetoFrontier()
        hv = frontier.hypervolume(genomes)
        assert hv >= 0

    def test_hypervolume_empty(self):
        frontier = ParetoFrontier()
        hv = frontier.hypervolume([])
        assert hv == 0.0

    def test_distance_to_reference(self, genomes):
        frontier = ParetoFrontier()
        dist = frontier.distance_to_reference(genomes[0], 1.0, 0)
        assert dist >= 0

    def test_front_statistics(self, genomes):
        frontier = ParetoFrontier()
        stats = frontier.get_front_statistics(genomes)
        assert "best_fitness" in stats
        assert "n_front" in stats
        assert stats["n_front"] > 0

    def test_dominated_not_in_front(self, genomes):
        """A clearly dominated genome should not be in the Pareto front."""
        frontier = ParetoFrontier()
        # Add a dominated genome
        dominated = Genome(
            layers=[LayerConfig("linear", {"out_features": 100})]
        )
        dominated.fitness = 0.5
        dominated.extra_metrics["params"] = 5000.0
        all_genomes = genomes + [dominated]
        pareto = frontier.compute(all_genomes)
        assert dominated not in pareto
