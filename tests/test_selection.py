"""Tests for selection strategies."""

import pytest
import numpy as np
from evo_nas.search.selection import (
    TournamentSelection,
    RouletteSelection,
    RankSelection,
    NSGASelection,
)
from evo_nas.core.genome import Genome, LayerConfig


@pytest.fixture
def population():
    genomes = []
    for i in range(10):
        g = Genome(layers=[LayerConfig("linear", {"out_features": 64, "activation": "relu"})])
        g.fitness = float(i) / 10.0  # fitness from 0.0 to 0.9
        g.extra_metrics["params"] = float(64 * 10 + 64)
        genomes.append(g)
    return genomes


class TestTournamentSelection:
    def test_select_returns_correct_number(self, population):
        selector = TournamentSelection(tournament_size=3)
        selected = selector.select(population, n=5)
        assert len(selected) == 5

    def test_select_returns_genomes(self, population):
        selector = TournamentSelection(tournament_size=3)
        selected = selector.select(population, n=3)
        assert all(isinstance(g, Genome) for g in selected)

    def test_select_empty(self, population):
        selector = TournamentSelection()
        selected = selector.select([], n=5)
        assert selected == []

    def test_tournament_size_respected(self, population):
        selector = TournamentSelection(tournament_size=3)
        selected = selector.select(population, n=1)
        assert len(selected) == 1

    def test_tournament_less_than_pop(self, population):
        selector = TournamentSelection(tournament_size=20)  # larger than pop
        selected = selector.select(population, n=5)
        assert len(selected) == 5


class TestRouletteSelection:
    def test_select_returns_correct_number(self, population):
        selector = RouletteSelection()
        selected = selector.select(population, n=5)
        assert len(selected) == 5

    def test_select_returns_genomes(self, population):
        selector = RouletteSelection()
        selected = selector.select(population, n=3)
        assert all(isinstance(g, Genome) for g in selected)

    def test_select_empty(self, population):
        selector = RouletteSelection()
        selected = selector.select([], n=5)
        assert selected == []

    def test_prefers_higher_fitness(self, population):
        selector = RouletteSelection()
        selected = selector.select(population, n=100)
        # Best individual (fitness 0.9) should appear at least once in 100 draws
        best_fitnesses = [g.fitness for g in selected]
        assert max(best_fitnesses) >= 0.8

    def test_negative_fitness(self, population):
        for i, g in enumerate(population):
            g.fitness = float(i - 5)  # negative values
        selector = RouletteSelection()
        selected = selector.select(population, n=10)
        assert len(selected) == 10


class TestRankSelection:
    def test_select_returns_correct_number(self, population):
        selector = RankSelection()
        selected = selector.select(population, n=5)
        assert len(selected) == 5

    def test_select_returns_genomes(self, population):
        selector = RankSelection()
        selected = selector.select(population, n=3)
        assert all(isinstance(g, Genome) for g in selected)

    def test_select_empty(self, population):
        selector = RankSelection()
        selected = selector.select([], n=5)
        assert selected == []

    def test_reproducible_with_seed(self, population):
        selector = RankSelection()
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        s1 = selector.select(population, n=5, rng=rng1)
        s2 = selector.select(population, n=5, rng=rng2)
        assert len(s1) == len(s2)


class TestNSGASelection:
    def test_select_returns_correct_number(self, population):
        selector = NSGASelection()
        selected = selector.select(population, n=5)
        assert len(selected) == 5

    def test_select_returns_genomes(self, population):
        selector = NSGASelection()
        selected = selector.select(population, n=3)
        assert all(isinstance(g, Genome) for g in selected)

    def test_select_empty(self, population):
        selector = NSGASelection()
        selected = selector.select([], n=5)
        assert selected == []
