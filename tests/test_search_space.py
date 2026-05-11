"""Tests for search space module."""

import pytest
import numpy as np
from evo_nas.search.space import MLPSearchSpace, CNNSearchSpace, MicroTransformerSearchSpace
from evo_nas.core.genome import Genome, LayerConfig


class TestMLPSearchSpace:
    def test_sample_random(self):
        space = MLPSearchSpace()
        g = space.sample_random()
        assert space.validate(g)
        assert len(g.layers) >= 1

    def test_sample_random_reproducible(self):
        space = MLPSearchSpace()
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        g1 = space.sample_random(rng1)
        g2 = space.sample_random(rng2)
        assert len(g1.layers) == len(g2.layers)

    def test_validate_valid(self):
        space = MLPSearchSpace()
        g = space.sample_random()
        assert space.validate(g) is True

    def test_validate_invalid_empty(self):
        space = MLPSearchSpace()
        g = Genome()
        assert space.validate(g) is False

    def test_validate_invalid_op_type(self):
        space = MLPSearchSpace()
        g = Genome(layers=[LayerConfig("conv2d", {"out_channels": 64})])
        assert space.validate(g) is False

    def test_mutate(self):
        space = MLPSearchSpace()
        g = space.sample_random()
        mutated = space.mutate(g, mutation_rate=1.0)
        assert isinstance(mutated, Genome)
        assert mutated.fitness is None

    def test_crossover(self):
        space = MLPSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = space.crossover(g1, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)

    def test_min_max_layers(self):
        space = MLPSearchSpace(min_layers=2, max_layers=3)
        for _ in range(20):
            g = space.sample_random()
            n_linear = sum(1 for l in g.layers if l.op_type == "linear")
            assert 2 <= n_linear <= 3

    def test_activations(self):
        space = MLPSearchSpace(activations=["relu", "gelu"])
        g = space.sample_random()
        for layer in g.layers:
            if layer.op_type == "linear":
                assert layer.params.get("activation") in ["relu", "gelu"]


class TestCNNSearchSpace:
    def test_sample_random(self):
        space = CNNSearchSpace()
        g = space.sample_random()
        assert space.validate(g)

    def test_validate_valid(self):
        space = CNNSearchSpace()
        g = space.sample_random()
        assert space.validate(g) is True

    def test_min_max_conv_layers(self):
        space = CNNSearchSpace(min_conv_layers=2, max_conv_layers=3)
        for _ in range(10):
            g = space.sample_random()
            n_conv = sum(1 for l in g.layers if l.op_type == "conv2d")
            assert 2 <= n_conv <= 3

    def test_mutate(self):
        space = CNNSearchSpace()
        g = space.sample_random()
        mutated = space.mutate(g, mutation_rate=1.0)
        assert isinstance(mutated, Genome)

    def test_crossover(self):
        space = CNNSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = space.crossover(g1, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)


class TestMicroTransformerSearchSpace:
    def test_sample_random(self):
        space = MicroTransformerSearchSpace()
        g = space.sample_random()
        assert space.validate(g)

    def test_validate_valid(self):
        space = MicroTransformerSearchSpace()
        g = space.sample_random()
        assert space.validate(g) is True

    def test_attention_heads(self):
        space = MicroTransformerSearchSpace(min_heads=2, max_heads=4)
        g = space.sample_random()
        for layer in g.layers:
            if layer.op_type == "attention":
                assert 2 <= layer.params.get("n_head", 0) <= 4

    def test_mutate(self):
        space = MicroTransformerSearchSpace()
        g = space.sample_random()
        mutated = space.mutate(g, mutation_rate=1.0)
        assert isinstance(mutated, Genome)

    def test_crossover(self):
        space = MicroTransformerSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = space.crossover(g1, g2)
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)
