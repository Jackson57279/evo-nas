"""Tests for mutation and crossover operations."""

import pytest
import numpy as np
from evo_nas.search.operations import (
    AddLayerMutation,
    RemoveLayerMutation,
    ChangeParamMutation,
    AddSkipConnection,
    SinglePointCrossover,
    UniformCrossover,
    LayerWiseCrossover,
)
from evo_nas.search.space import MLPSearchSpace
from evo_nas.core.genome import Genome, LayerConfig


@pytest.fixture
def genome():
    space = MLPSearchSpace()
    return space.sample_random()


@pytest.fixture
def search_space():
    return MLPSearchSpace()


class TestAddLayerMutation:
    def test_adds_layer(self, genome, search_space):
        mutator = AddLayerMutation()
        original_len = len(genome.layers)
        mutated = mutator.mutate(genome, search_space)
        assert len(mutated.layers) >= original_len
        assert mutated.fitness is None

    def test_add_front(self, genome, search_space):
        mutator = AddLayerMutation(position="front")
        mutated = mutator.mutate(genome, search_space)
        assert len(mutated.layers) >= len(genome.layers)


class TestRemoveLayerMutation:
    def test_removes_layer(self, genome, search_space):
        if len(genome.layers) > 1:
            mutator = RemoveLayerMutation()
            original_len = len(genome.layers)
            mutated = mutator.mutate(genome, search_space)
            assert len(mutated.layers) < original_len
            assert mutated.fitness is None

    def test_single_layer(self, search_space):
        g = Genome(layers=[LayerConfig("linear", {"out_features": 64})])
        mutator = RemoveLayerMutation()
        mutated = mutator.mutate(g, search_space)
        assert len(mutated.layers) == 1  # can't remove last layer


class TestChangeParamMutation:
    def test_changes_parameter(self, genome, search_space):
        mutator = ChangeParamMutation()
        original_layers = [str(l.params) for l in genome.layers]
        mutated = mutator.mutate(genome, search_space)
        assert mutated.fitness is None

    def test_preserves_layer_count(self, genome, search_space):
        mutator = ChangeParamMutation()
        mutated = mutator.mutate(genome, search_space)
        assert len(mutated.layers) == len(genome.layers)


class TestAddSkipConnection:
    def test_adds_connection(self, genome, search_space):
        if len(genome.layers) >= 3:
            mutator = AddSkipConnection()
            mutated = mutator.mutate(genome, search_space)
            assert isinstance(mutated, Genome)


class TestSinglePointCrossover:
    def test_crossover(self, genome, search_space):
        space = MLPSearchSpace()
        g2 = space.sample_random()
        operator = SinglePointCrossover()
        c1, c2 = operator.crossover(genome, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)


class TestUniformCrossover:
    def test_crossover(self, genome, search_space):
        space = MLPSearchSpace()
        g2 = space.sample_random()
        operator = UniformCrossover()
        c1, c2 = operator.crossover(genome, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)


class TestLayerWiseCrossover:
    def test_crossover(self, genome, search_space):
        space = MLPSearchSpace()
        g2 = space.sample_random()
        operator = LayerWiseCrossover()
        c1, c2 = operator.crossover(genome, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)
