"""Tests for the genome module."""

import pytest
import numpy as np
from evo_nas.core.genome import Genome, LayerConfig, GenomeFactory
from evo_nas.search.space import MLPSearchSpace, CNNSearchSpace


class TestLayerConfig:
    def test_create(self):
        layer = LayerConfig("linear", {"out_features": 128, "activation": "relu"})
        assert layer.op_type == "linear"
        assert layer.params["out_features"] == 128

    def test_default_params(self):
        layer = LayerConfig("dropout")
        assert layer.op_type == "dropout"
        assert layer.params == {}


class TestGenome:
    def test_empty_genome(self):
        g = Genome()
        assert len(g.layers) == 0
        assert len(g.skip_connections) == 0
        assert g.fitness is None

    def test_genome_with_layers(self):
        layers = [
            LayerConfig("linear", {"out_features": 128, "activation": "relu"}),
            LayerConfig("linear", {"out_features": 64, "activation": "relu"}),
        ]
        g = Genome(layers=layers)
        assert len(g.layers) == 2
        assert g.layers[0].params["out_features"] == 128

    def test_genome_with_skip_connections(self):
        layers = [
            LayerConfig("linear", {"out_features": 128, "activation": "relu"}),
            LayerConfig("linear", {"out_features": 128, "activation": "relu"}),
            LayerConfig("linear", {"out_features": 64, "activation": "relu"}),
        ]
        g = Genome(layers=layers, skip_connections=[(0, 2)])
        assert len(g.skip_connections) == 1
        assert g.skip_connections[0] == (0, 2)

    def test_mutate(self):
        space = MLPSearchSpace()
        g = space.sample_random()
        original_layers = len(g.layers)
        mutated = g.mutate(space, mutation_rate=1.0)
        assert mutated is not g
        assert mutated.fitness is None

    def test_single_point_crossover(self):
        space = MLPSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = g1.crossover(g2, method="single_point")
        assert c1 is not g1
        assert c2 is not g2
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)

    def test_uniform_crossover(self):
        space = MLPSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = g1.crossover(g2, method="uniform")
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)

    def test_layer_wise_crossover(self):
        space = MLPSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        c1, c2 = g1.crossover(g2, method="layer_wise")
        assert isinstance(c1, Genome)
        assert isinstance(c2, Genome)

    def test_crossover_invalid_method(self):
        space = MLPSearchSpace()
        g1 = space.sample_random()
        g2 = space.sample_random()
        with pytest.raises(ValueError):
            g1.crossover(g2, method="invalid")

    def test_encode_returns_array(self):
        space = MLPSearchSpace()
        g = space.sample_random()
        encoding = g.encode()
        assert isinstance(encoding, np.ndarray)
        assert len(encoding) == 100

    def test_compute_num_params_linear(self):
        g = Genome(layers=[LayerConfig("linear", {"out_features": 128, "activation": "relu"})])
        n = g.compute_num_params()
        assert n > 0  # weights + bias for input -> 128

    def test_compute_num_params_conv(self):
        g = Genome(layers=[LayerConfig("conv2d", {"out_channels": 64, "kernel_size": 3})])
        n = g.compute_num_params()
        assert n > 0  # 3*64*3*3 + 64

    def test_compute_depth(self):
        g = Genome(layers=[
            LayerConfig("linear", {"out_features": 128}),
            LayerConfig("linear", {"out_features": 64}),
        ])
        assert g.compute_depth() == 2

    def test_fitness_assignment(self):
        g = Genome()
        g.fitness = 0.95
        assert g.fitness == 0.95


class TestGenomeFactory:
    def test_random_genome(self):
        space = MLPSearchSpace()
        g = GenomeFactory.random_genome(space)
        assert isinstance(g, Genome)
        assert len(g.layers) >= 1

    def test_seed_mlp(self):
        g = GenomeFactory.seed_mlp()
        assert len(g.layers) >= 3
        assert all(l.op_type in ("linear", "dropout") for l in g.layers)

    def test_seed_mlp_custom(self):
        g = GenomeFactory.seed_mlp([512, 256], dropout=0.2)
        assert len(g.layers) >= 2

    def test_seed_lenet(self):
        g = GenomeFactory.seed_lenet()
        assert len(g.layers) == 8

    def test_seed_mini_transformer(self):
        g = GenomeFactory.seed_mini_transformer(d_model=64, nhead=4, num_layers=2)
        assert len(g.layers) >= 6  # 2 layers * 3 ops each
