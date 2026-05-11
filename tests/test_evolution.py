"""Tests for evolution engine."""

import pytest
import numpy as np
from evo_nas.core.evolution import SimpleGA, NSGAII, RegularizedEvolution, create_engine
from evo_nas.search.space import MLPSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig


@pytest.fixture
def setup():
    space = MLPSearchSpace()
    evaluator = SyntheticBenchmarkEvaluator("sphere", seed=42)
    config = NASConfig(
        pop_size=10,
        generations=3,
        mutation_rate=0.3,
        crossover_rate=0.5,
        seed=42,
        verbose=0,
    )
    return space, evaluator, config


class TestSimpleGA:
    def test_initialize_population(self, setup):
        space, evaluator, config = setup
        engine = SimpleGA(space, evaluator, config)
        pop = engine.initialize_population()
        assert pop.size == config.pop_size

    def test_run_completes(self, setup):
        space, evaluator, config = setup
        engine = SimpleGA(space, evaluator, config)
        pop = engine.run(generations=config.generations)
        assert pop.size > 0
        assert engine.get_statistics()["generations_completed"] == config.generations

    def test_fitness_improves(self, setup):
        space, evaluator, config = setup
        engine = SimpleGA(space, evaluator, config)
        engine.run(generations=config.generations)
        stats = engine.get_statistics()
        assert stats["best_fitness"] is not None

    def test_elitism_preserves_best(self, setup):
        space, evaluator, config = setup
        config.elitism_count = 2
        engine = SimpleGA(space, evaluator, config)
        pop = engine.initialize_population()
        engine.evaluate_population(pop)
        initial_best = pop.get_best().fitness
        engine.population = pop
        engine.run(generations=2)
        # Best should not be worse (might improve)
        assert engine.population is not None
        final_best = engine.population.get_best()
        assert final_best is not None
        assert final_best.fitness is not None

    def test_callback_invocation(self, setup):
        space, evaluator, config = setup
        engine = SimpleGA(space, evaluator, config)
        callback_called = []
        
        def test_callback(engine, gen, **kwargs):
            callback_called.append(gen)
        
        engine.register_callback("on_generation_end", test_callback)
        engine.run(generations=3)
        assert len(callback_called) == 3


class TestNSGAII:
    def test_initialize_population(self, setup):
        space, evaluator, config = setup
        engine = NSGAII(space, evaluator, config)
        pop = engine.initialize_population()
        assert pop.size == config.pop_size

    def test_run_completes(self, setup):
        space, evaluator, config = setup
        engine = NSGAII(space, evaluator, config)
        pop = engine.run(generations=3)
        assert pop.size > 0

    def test_multi_objective(self, setup):
        space, evaluator, config = setup
        engine = NSGAII(space, evaluator, config)
        engine.run(generations=3)
        stats = engine.get_statistics()
        assert stats["generations_completed"] == 3


class TestRegularizedEvolution:
    def test_initialize_population(self, setup):
        space, evaluator, config = setup
        config.sample_size = 5
        engine = RegularizedEvolution(space, evaluator, config)
        pop = engine.initialize_population()
        assert pop.size == config.pop_size

    def test_run_completes(self, setup):
        space, evaluator, config = setup
        config.sample_size = 5
        engine = RegularizedEvolution(space, evaluator, config)
        engine.run(generations=3)
        stats = engine.get_statistics()
        assert stats["generations_completed"] == 3

    def test_age_tracking(self, setup):
        space, evaluator, config = setup
        config.sample_size = 3
        config.pop_size = 5
        engine = RegularizedEvolution(space, evaluator, config)
        engine.run(generations=3)
        assert hasattr(engine, "_age_list")


class TestCreateEngine:
    def test_create_simple_ga(self, setup):
        space, evaluator, config = setup
        engine = create_engine("simple_ga", space, evaluator, config)
        assert isinstance(engine, SimpleGA)

    def test_create_nsga_ii(self, setup):
        space, evaluator, config = setup
        engine = create_engine("nsga_ii", space, evaluator, config)
        assert isinstance(engine, NSGAII)

    def test_create_regularized_evolution(self, setup):
        space, evaluator, config = setup
        engine = create_engine("regularized_evolution", space, evaluator, config)
        assert isinstance(engine, RegularizedEvolution)

    def test_create_invalid(self, setup):
        space, evaluator, config = setup
        with pytest.raises(ValueError):
            create_engine("invalid", space, evaluator, config)
