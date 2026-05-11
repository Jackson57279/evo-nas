"""Main evolutionary loop implementing various NAS algorithms."""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple, Type

import numpy as np

from evo_nas.core.genome import Genome, GenomeFactory
from evo_nas.core.population import Population
from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult
from evo_nas.search.space import SearchSpace
from evo_nas.search.selection import (
    SelectionStrategy,
    TournamentSelection,
    RouletteSelection,
    RankSelection,
    NSGASelection,
)
from evo_nas.utils.config import NASConfig

logger = logging.getLogger(__name__)


class EvolutionEngine(ABC):
    """Abstract base class for evolutionary NAS engines.

    Provides the common interface and shared functionality for
    different evolutionary algorithms.

    Attributes:
        search_space: The architecture search space.
        evaluator: The fitness evaluator.
        population: Current population of genomes.
        config: Configuration parameters.
        callbacks: Dict of callback hooks.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        evaluator: BaseEvaluator,
        config: Optional[NASConfig] = None,
    ) -> None:
        """Initialize evolution engine.

        Args:
            search_space: Search space for architectures.
            evaluator: Fitness evaluator.
            config: Optional configuration (uses defaults if None).
        """
        self.search_space = search_space
        self.evaluator = evaluator
        self.config = config or NASConfig()
        self.population: Optional[Population] = None
        self._rng = np.random.default_rng(self.config.seed)
        self._generation = 0
        self._best_fitness_history: List[float] = []
        self._mean_fitness_history: List[float] = []
        self._callbacks: Dict[str, List[Callable]] = {
            "on_generation_start": [],
            "on_generation_end": [],
            "on_evaluate": [],
            "on_checkpoint": [],
        }

    def register_callback(self, event: str, callback: Callable) -> None:
        """Register a callback for a specific event.

        Args:
            event: Event name ('on_generation_start', 'on_generation_end',
                   'on_evaluate', 'on_checkpoint').
            callback: Function to call. Receives (engine, generation, ...).
        """
        if event in self._callbacks:
            self._callbacks[event].append(callback)
        else:
            logger.warning(f"Unknown callback event: {event}")

    def _trigger_callbacks(self, event: str, **kwargs: Any) -> None:
        """Trigger all callbacks for an event.

        Args:
            event: Event name.
            kwargs: Additional arguments to pass to callbacks.
        """
        for callback in self._callbacks.get(event, []):
            try:
                callback(self, self._generation, **kwargs)
            except Exception as e:
                logger.warning(f"Callback {callback.__name__} failed: {e}")

    def initialize_population(self) -> Population:
        """Create and evaluate the initial population.

        Returns:
            The initialized population.
        """
        logger.info(
            f"Initializing population of {self.config.pop_size} individuals "
            f"in {type(self.search_space).__name__}"
        )

        genomes = []
        # Add seed genomes
        if "mlp" in type(self.search_space).__name__.lower():
            genomes.append(GenomeFactory.seed_mlp([256, 128, 64]))
            genomes.append(GenomeFactory.seed_mlp([128, 64]))
        elif "cnn" in type(self.search_space).__name__.lower():
            genomes.append(GenomeFactory.seed_lenet())

        # Fill remaining with random
        while len(genomes) < self.config.pop_size:
            genome = self.search_space.sample_random(self._rng)
            genomes.append(genome)

        self.population = Population(genomes=genomes, generation=0)
        return self.population

    def evaluate_population(self, population: Population) -> None:
        """Evaluate all unevaluated genomes in the population.

        Args:
            population: The population to evaluate.
        """
        unevaluated = [(i, g) for i, g in enumerate(population.genomes)
                       if g.fitness is None]

        if not unevaluated:
            return

        logger.info(f"Evaluating {len(unevaluated)} genomes...")
        for idx, genome in unevaluated:
            result = self.evaluator.evaluate(genome)
            genome.fitness = result.fitness
            genome.extra_metrics = result.metrics
            self._trigger_callbacks("on_evaluate", genome=genome, result=result)

    @abstractmethod
    def step(self) -> Population:
        """Execute a single generation step.

        Returns:
            The updated population.
        """
        ...

    def run(self, generations: int) -> Population:
        """Run evolution for the specified number of generations.

        Args:
            generations: Number of generations to run.

        Returns:
            The final population.
        """
        if self.population is None:
            self.population = self.initialize_population()
            self.evaluate_population(self.population)

        start_time = time.time()
        logger.info(f"Starting evolution for {generations} generations")

        for gen in range(generations):
            self._generation = gen
            self._trigger_callbacks("on_generation_start")

            self.population = self.step()
            self.population.age()

            stats = self.population.get_stats()
            self._best_fitness_history.append(stats["max"])
            self._mean_fitness_history.append(stats["mean"])

            if self.config.verbose >= 1:
                elapsed = time.time() - start_time
                logger.info(
                    f"Gen {gen + 1}/{generations} | "
                    f"Best: {stats['max']:.4f} | "
                    f"Mean: {stats['mean']:.4f} | "
                    f"Size: {self.population.size} | "
                    f"Time: {elapsed:.1f}s"
                )

            self._trigger_callbacks("on_generation_end", stats=stats)

            # Checkpoint
            if (self.config.checkpoint_freq > 0
                    and (gen + 1) % self.config.checkpoint_freq == 0):
                self.checkpoint()

        total_time = time.time() - start_time
        logger.info(
            f"Evolution completed in {total_time:.1f}s. "
            f"Best fitness: {self._best_fitness_history[-1]:.4f}"
        )

        return self.population

    def checkpoint(self, path: Optional[str] = None) -> str:
        """Save a checkpoint of the current evolution state.

        Args:
            path: Directory to save checkpoint. Defaults to config.results_dir.

        Returns:
            Path to the saved checkpoint directory.
        """
        save_dir = path or os.path.join(self.config.results_dir, f"checkpoint_gen_{self._generation}")
        os.makedirs(save_dir, exist_ok=True)

        if self.population:
            # Save genomes
            genomes_data = []
            for g in self.population.genomes:
                genome_dict = {
                    "layers": [
                        {"op_type": l.op_type, "params": dict(l.params)}
                        for l in g.layers
                    ],
                    "skip_connections": list(g.skip_connections),
                    "fitness": g.fitness,
                    "extra_metrics": dict(g.extra_metrics),
                }
                genomes_data.append(genome_dict)

            checkpoint = {
                "generation": self._generation,
                "pop_size": self.population.size,
                "genomes": genomes_data,
                "best_fitness_history": self._best_fitness_history,
                "mean_fitness_history": self._mean_fitness_history,
                "config": self.config.to_dict(),
            }

            path = os.path.join(save_dir, "checkpoint.json")
            with open(path, "w") as f:
                json.dump(checkpoint, f, indent=2, default=str)

            self._trigger_callbacks("on_checkpoint", path=path)
            logger.info(f"Checkpoint saved to {path}")

        return save_dir

    @classmethod
    def load_checkpoint(
        cls: Type["EvolutionEngine"],
        path: str,
        search_space: SearchSpace,
        evaluator: BaseEvaluator,
        config: Optional[NASConfig] = None,
    ) -> "EvolutionEngine":
        """Load evolution state from a checkpoint.

        Args:
            path: Path to checkpoint JSON file.
            search_space: Search space instance.
            evaluator: Evaluator instance.
            config: Optional config overrides.

        Returns:
            EvolutionEngine instance with loaded state.

        Raises:
            FileNotFoundError: If checkpoint file doesn't exist.
        """
        import json

        with open(path) as f:
            data = json.load(f)

        checkpoint_config = NASConfig(**data.get("config", {}))
        if config:
            checkpoint_config = config

        # Determine algorithm from config
        algo_name = checkpoint_config.algorithm
        engine = create_engine(algo_name, search_space, evaluator, checkpoint_config)

        # Restore population
        genomes = []
        for g_data in data["genomes"]:
            layers = []
            for l_data in g_data["layers"]:
                from evo_nas.core.genome import LayerConfig
                layers.append(LayerConfig(l_data["op_type"], dict(l_data["params"])))
            genome = Genome(
                layers=layers,
                skip_connections=[tuple(sc) for sc in g_data.get("skip_connections", [])],
            )
            genome.fitness = g_data.get("fitness")
            genome.extra_metrics = dict(g_data.get("extra_metrics", {}))
            genomes.append(genome)

        engine.population = Population(genomes=genomes, generation=data.get("generation", 0))
        engine._generation = data.get("generation", 0)
        engine._best_fitness_history = list(data.get("best_fitness_history", []))
        engine._mean_fitness_history = list(data.get("mean_fitness_history", []))

        logger.info(f"Loaded checkpoint from {path} (generation {engine._generation})")
        return engine

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive evolution statistics.

        Returns:
            Dictionary with evolution statistics.
        """
        if not self._best_fitness_history:
            return {}

        return {
            "generations_completed": len(self._best_fitness_history),
            "best_fitness": max(self._best_fitness_history) if self._best_fitness_history else None,
            "final_best_fitness": self._best_fitness_history[-1] if self._best_fitness_history else None,
            "final_mean_fitness": self._mean_fitness_history[-1] if self._mean_fitness_history else None,
            "best_fitness_history": self._best_fitness_history,
            "mean_fitness_history": self._mean_fitness_history,
            "population_size": self.population.size if self.population else 0,
            "search_space": type(self.search_space).__name__,
            "algorithm": type(self).__name__,
        }


class SimpleGA(EvolutionEngine):
    """Standard Genetic Algorithm for NAS.

    Uses tournament selection, crossover, and mutation with
    generational replacement (with elitism).
    """

    def __init__(
        self,
        search_space: SearchSpace,
        evaluator: BaseEvaluator,
        config: Optional[NASConfig] = None,
        selection_strategy: Optional[SelectionStrategy] = None,
    ) -> None:
        super().__init__(search_space, evaluator, config)
        self.selection = selection_strategy or TournamentSelection(
            tournament_size=self.config.tournament_size
        )

    def step(self) -> Population:
        """Execute one generation of SimpleGA.

        Returns:
            Updated population.
        """
        assert self.population is not None, "Population not initialized"

        pop = self.population
        elite_count = self.config.elitism_count
        pop_size = self.config.pop_size

        # Keep elites
        elites: List[Genome] = []
        if elite_count > 0:
            elites = pop.sort_by_fitness(reverse=True)[:elite_count]
            elites = copy.deepcopy(elites)

        # Generate offspring
        offspring: List[Genome] = []
        target_offspring = pop_size - len(elites)

        while len(offspring) < target_offspring:
            # Select parents
            parents = self.selection.select(
                pop.genomes, 2, rng=self._rng
            )

            parent1, parent2 = parents[0], parents[1]

            # Crossover
            if self._rng.random() < self.config.crossover_rate:
                child1, child2 = self.search_space.crossover(
                    parent1, parent2, method="single_point", rng=self._rng
                )
            else:
                child1, child2 = copy.deepcopy(parent1), copy.deepcopy(parent2)

            # Mutation
            child1 = self.search_space.mutate(child1, self.config.mutation_rate, self._rng)
            child2 = self.search_space.mutate(child2, self.config.mutation_rate, self._rng)

            child1.fitness = None
            child2.fitness = None
            offspring.extend([child1, child2])

        # Trim to exact size
        offspring = offspring[:target_offspring]

        # Evaluate offspring
        for genome in offspring:
            result = self.evaluator.evaluate(genome)
            genome.fitness = result.fitness
            genome.extra_metrics = result.metrics
            self._trigger_callbacks("on_evaluate", genome=genome, result=result)

        # Create new population
        new_pop = Population(genomes=elites + offspring, generation=pop.generation + 1)
        return new_pop


class NSGAII(EvolutionEngine):
    """NSGA-II: Non-dominated Sorting Genetic Algorithm II.

    Multi-objective optimization balancing fitness and architecture complexity.
    Uses non-dominated sorting and crowding distance for selection.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        evaluator: BaseEvaluator,
        config: Optional[NASConfig] = None,
    ) -> None:
        super().__init__(search_space, evaluator, config)
        self.selection = NSGASelection(tournament_size=self.config.tournament_size)

    def step(self) -> Population:
        """Execute one generation of NSGA-II.

        Returns:
            Updated population.
        """
        assert self.population is not None, "Population not initialized"

        pop = self.population
        pop_size = self.config.pop_size

        # Generate offspring via tournament selection
        offspring: List[Genome] = []

        while len(offspring) < pop_size:
            parents = self.selection.select(
                pop.genomes, 2, rng=self._rng
            )
            parent1, parent2 = parents[0], parents[1]

            if self._rng.random() < self.config.crossover_rate:
                child1, child2 = self.search_space.crossover(
                    parent1, parent2, method="single_point", rng=self._rng
                )
            else:
                child1, child2 = copy.deepcopy(parent1), copy.deepcopy(parent2)

            child1 = self.search_space.mutate(child1, self.config.mutation_rate, self._rng)
            child2 = self.search_space.mutate(child2, self.config.mutation_rate, self._rng)
            child1.fitness = None
            child2.fitness = None
            offspring.extend([child1, child2])

        offspring = offspring[:pop_size]

        # Evaluate offspring
        for genome in offspring:
            result = self.evaluator.evaluate(genome)
            genome.fitness = result.fitness
            genome.extra_metrics = result.metrics
            self._trigger_callbacks("on_evaluate", genome=genome, result=result)

        # Combine parent and offspring populations
        combined = Population(genomes=pop.genomes + offspring)

        # Non-dominated sorting and selection
        selected = self._nsga_select(combined, pop_size)
        new_pop = Population(genomes=selected, generation=pop.generation + 1)
        return new_pop

    def _nsga_select(self, population: Population, n: int) -> List[Genome]:
        """Select top n individuals using NSGA-II's non-dominated sorting and crowding distance."""
        from evo_nas.search.selection import NSGASelection

        # Create temporary selector to use its methods
        selector = NSGASelection()
        fronts = selector._non_dominated_sort(population.genomes)

        selected: List[Genome] = []
        for front in fronts:
            if len(selected) + len(front) <= n:
                selected.extend([population.genomes[i] for i in front])
            else:
                # Fill remaining by crowding distance
                remaining = n - len(selected)
                crowding_distances = selector._crowding_distance(population.genomes, [front])
                # Sort front by crowding distance descending
                front_sorted = sorted(front, key=lambda i: crowding_distances[i], reverse=True)
                selected.extend([population.genomes[i] for i in front_sorted[:remaining]])
                break

        return selected


class RegularizedEvolution(EvolutionEngine):
    """Regularized Evolution for Image Classifier Architecture Search.

    Based on: "Regularized Evolution for Image Classifier Architecture Search"
    by Real et al. (AAAI 2019).

    Maintains a population of size P. At each step:
    1. Sample S individuals uniformly from the population
    2. Select the best among the S as the parent
    3. Mutate the parent to produce a child
    4. Evaluate the child
    5. Remove the oldest individual from the population
    6. Add the child to the population

    The aging mechanism (removing oldest) serves as regularization,
    preventing premature convergence.
    """

    def __init__(
        self,
        search_space: SearchSpace,
        evaluator: BaseEvaluator,
        config: Optional[NASConfig] = None,
    ) -> None:
        super().__init__(search_space, evaluator, config)
        self._age_counter = 0
        self._age_list: List[int] = []  # age of each individual

    def initialize_population(self) -> Population:
        """Initialize population with age tracking."""
        pop = super().initialize_population()
        self._age_list = list(range(len(pop.genomes)))
        self._age_counter = len(pop.genomes)
        return pop

    def step(self) -> Population:
        """Execute one generation of Regularized Evolution.

        Returns:
            Updated population.
        """
        assert self.population is not None, "Population not initialized"

        pop = self.population
        sample_size = min(self.config.sample_size, pop.size)

        # Sample S individuals uniformly
        indices = self._rng.choice(pop.size, size=sample_size, replace=False)
        sample = [(i, pop[i]) for i in indices]

        # Select best in sample as parent
        parent_idx, parent = max(sample, key=lambda x: x[1].fitness if x[1].fitness is not None else float("-inf"))

        # Mutate parent to create child
        child = self.search_space.mutate(parent, self.config.mutation_rate, self._rng)
        child.fitness = None

        # Evaluate child
        result = self.evaluator.evaluate(child)
        child.fitness = result.fitness
        child.extra_metrics = result.metrics
        self._trigger_callbacks("on_evaluate", genome=child, result=result)

        # Remove oldest individual
        if self._age_list:
            oldest_idx = min(range(len(self._age_list)), key=lambda i: self._age_list[i])
            removed_idx = oldest_idx
            pop.remove([removed_idx])
            self._age_list.pop(removed_idx)
            # Adjust parent_idx if needed
            if removed_idx < parent_idx:
                parent_idx -= 1

        # Add child
        pop.add([child])
        self._age_list.append(self._age_counter)
        self._age_counter += 1

        return pop


def create_engine(
    algorithm: str,
    search_space: SearchSpace,
    evaluator: BaseEvaluator,
    config: Optional[NASConfig] = None,
) -> EvolutionEngine:
    """Factory function to create an evolution engine by name.

    Args:
        algorithm: Algorithm name ('simple_ga', 'nsga_ii', 'regularized_evolution').
        search_space: Search space instance.
        evaluator: Evaluator instance.
        config: Optional configuration.

    Returns:
        An EvolutionEngine instance.

    Raises:
        ValueError: If algorithm name is unknown.
    """
    engines: Dict[str, Type[EvolutionEngine]] = {
        "simple_ga": SimpleGA,
        "nsga_ii": NSGAII,
        "regularized_evolution": RegularizedEvolution,
    }

    if algorithm not in engines:
        raise ValueError(
            f"Unknown algorithm: {algorithm}. "
            f"Available: {list(engines.keys())}"
        )

    return engines[algorithm](search_space, evaluator, config)
