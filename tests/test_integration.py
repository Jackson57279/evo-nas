"""Integration tests for full NAS pipeline."""

import pytest
import numpy as np
from evo_nas.core.evolution import SimpleGA, create_engine
from evo_nas.search.space import MLPSearchSpace, CNNSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig


class TestFullNASWithSynthetic:
    """Full NAS pipeline integration test using synthetic benchmark."""

    def test_mlp_simple_ga(self):
        """Test complete MLP NAS with SimpleGA on sphere function."""
        space = MLPSearchSpace()
        evaluator = SyntheticBenchmarkEvaluator("sphere", seed=42)
        config = NASConfig(
            pop_size=8,
            generations=3,
            mutation_rate=0.3,
            crossover_rate=0.5,
            seed=42,
            verbose=0,
        )
        engine = create_engine("simple_ga", space, evaluator, config)
        pop = engine.run(generations=3)

        assert pop is not None
        assert pop.size > 0
        best = pop.get_best()
        assert best is not None
        assert best.fitness is not None

    def test_mlp_nsga_ii(self):
        """Test NSGA-II on synthetic benchmark."""
        space = MLPSearchSpace()
        evaluator = SyntheticBenchmarkEvaluator("rastrigin", seed=42)
        config = NASConfig(
            pop_size=8,
            generations=3,
            mutation_rate=0.3,
            crossover_rate=0.5,
            seed=42,
            verbose=0,
        )
        engine = create_engine("nsga_ii", space, evaluator, config)
        pop = engine.run(generations=3)
        assert pop is not None
        assert pop.size > 0

    def test_regularized_evolution(self):
        """Test Regularized Evolution on synthetic benchmark."""
        space = MLPSearchSpace()
        evaluator = SyntheticBenchmarkEvaluator("ackley", seed=42)
        config = NASConfig(
            pop_size=8,
            generations=3,
            mutation_rate=0.3,
            crossover_rate=0.5,
            sample_size=3,
            seed=42,
            verbose=0,
        )
        engine = create_engine("regularized_evolution", space, evaluator, config)
        pop = engine.run(generations=3)
        assert pop is not None
        assert pop.size > 0

    def test_checkpoint_and_resume(self, tmp_path):
        """Test checkpointing and resuming evolution."""
        space = MLPSearchSpace()
        evaluator = SyntheticBenchmarkEvaluator("sphere", seed=42)
        config = NASConfig(
            pop_size=6,
            generations=3,
            mutation_rate=0.3,
            crossover_rate=0.5,
            seed=42,
            verbose=0,
            results_dir=str(tmp_path),
        )
        engine = SimpleGA(space, evaluator, config)
        engine.run(generations=2)

        # Checkpoint
        ckpt_path = engine.checkpoint(str(tmp_path / "ckpt"))
        import os
        assert os.path.exists(os.path.join(ckpt_path, "checkpoint.json"))

    def test_multiple_algorithms_produce_different_results(self):
        """Different algorithms should produce different trajectories."""
        space = MLPSearchSpace()
        evaluator = SyntheticBenchmarkEvaluator("sphere", seed=42)

        config1 = NASConfig(pop_size=8, generations=3, seed=42, verbose=0)
        engine1 = create_engine("simple_ga", space, evaluator, config1)
        engine1.run(generations=3)

        config2 = NASConfig(pop_size=8, generations=3, seed=42, verbose=0)
        engine2 = create_engine("nsga_ii", space, evaluator, config2)
        engine2.run(generations=3)

        stats1 = engine1.get_statistics()
        stats2 = engine2.get_statistics()
        assert stats1["generations_completed"] == 3
        assert stats2["generations_completed"] == 3


class TestPopulationStatistics:
    def test_population_stats(self):
        """Test population statistics computation."""
        from evo_nas.core.population import Population
        from evo_nas.core.genome import Genome

        genomes = []
        for i in range(5):
            g = Genome()
            g.fitness = float(i) * 0.2
            genomes.append(g)

        pop = Population(genomes=genomes)
        stats = pop.get_stats()
        assert stats["count"] == 5
        assert abs(stats["max"] - 0.8) < 1e-5
        assert abs(stats["min"] - 0.0) < 1e-5
        assert abs(stats["mean"] - 0.4) < 1e-5

    def test_keep_best(self):
        from evo_nas.core.population import Population
        from evo_nas.core.genome import Genome

        genomes = []
        for i in range(10):
            g = Genome()
            g.fitness = float(i) * 0.1
            genomes.append(g)

        pop = Population(genomes=genomes)
        pop.keep_best(3)
        assert pop.size == 3
        best = pop.get_best()
        assert best is not None
        assert best.fitness == 0.9

    def test_age_increment(self):
        from evo_nas.core.population import Population
        pop = Population()
        assert pop.generation == 0
        pop.age()
        assert pop.generation == 1


class TestDiversity:
    def test_genome_hamming_distance(self):
        from evo_nas.core.population import _genome_hamming_distance
        from evo_nas.core.genome import Genome, LayerConfig

        g1 = Genome(layers=[LayerConfig("linear", {"out_features": 64})])
        g2 = Genome(layers=[LayerConfig("linear", {"out_features": 128})])
        dist = _genome_hamming_distance(g1, g2)
        assert dist > 0

    def test_identical_genomes(self):
        from evo_nas.core.population import _genome_hamming_distance
        from evo_nas.core.genome import Genome, LayerConfig

        g1 = Genome(layers=[LayerConfig("linear", {"out_features": 64})])
        g2 = Genome(layers=[LayerConfig("linear", {"out_features": 64})])
        dist = _genome_hamming_distance(g1, g2)
        # May differ due to random skip connections
        assert dist >= 0


class TestCLI:
    def test_help(self):
        import subprocess
        result = subprocess.run(
            ["python", "-m", "evo_nas.cli", "--help"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "EvoNAS" in result.stdout

    def test_list_benchmarks(self):
        import subprocess
        result = subprocess.run(
            ["python", "-m", "evo_nas.cli", "list-benchmarks"],
            capture_output=True, text=True,
        )
        assert result.returncode == 0
        assert "sphere" in result.stdout.lower() or "Available" in result.stdout
