"""Synthetic benchmark functions for testing evolutionary algorithms.

Provides well-known optimization test functions that serve as
fast, deterministic stand-ins for real architecture evaluation.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome, LayerConfig
from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult
from evo_nas.search.space import MLPSearchSpace

logger = logging.getLogger(__name__)


class SyntheticBenchmark:
    """Collection of synthetic benchmark functions.

    Each function maps a genome's numeric encoding to a fitness score,
    enabling fast testing of the evolutionary algorithm without real training.
    """

    def __init__(self, seed: Optional[int] = None) -> None:
        """Initialize synthetic benchmark.

        Args:
            seed: Random seed for reproducibility.
        """
        self.rng = np.random.default_rng(seed)

    def sphere(self, genome: Genome) -> float:
        """Sphere function: f(x) = sum(x_i^2).

        Simple convex function. Minimum at x = 0 where f = 0.
        We negate for maximization.

        Args:
            genome: Genome to evaluate.

        Returns:
            Fitness value (higher is better).
        """
        encoding = genome.encode()
        return float(-np.sum(encoding ** 2))

    def rastrigin(self, genome: Genome) -> float:
        """Rastrigin function: f(x) = 10n + sum(x_i^2 - 10*cos(2*pi*x_i)).

        Highly multimodal function with many local optima.
        Tests the algorithm's ability to escape local optima.

        Args:
            genome: Genome to evaluate.

        Returns:
            Fitness value (higher is better).
        """
        encoding = genome.encode()
        n = len(encoding)
        term = encoding ** 2 - 10 * np.cos(2 * np.pi * encoding)
        return float(-(10 * n + np.sum(term)))

    def ackley(self, genome: Genome) -> float:
        """Ackley function: multimodal with many local minima.

        Tests exploration capability.

        Args:
            genome: Genome to evaluate.

        Returns:
            Fitness value (higher is better).
        """
        encoding = genome.encode()
        n = len(encoding)
        term1 = -20 * np.exp(-0.2 * np.sqrt(np.sum(encoding ** 2) / n))
        term2 = -np.exp(np.sum(np.cos(2 * np.pi * encoding)) / n)
        return float(-(term1 + term2 + 20 + np.e))

    def rosenbrock(self, genome: Genome) -> float:
        """Rosenbrock function: valley-shaped with narrow ridge.

        Tests convergence to global optimum in narrow valleys.

        Args:
            genome: Genome to evaluate.

        Returns:
            Fitness value (higher is better).
        """
        encoding = genome.encode()[:50]  # Use first 50 dims
        n = len(encoding)
        if n < 2:
            return 0.0
        term = np.sum(100 * (encoding[1:] - encoding[:-1] ** 2) ** 2 + (1 - encoding[:-1]) ** 2)
        return float(-term)

    def get_function(self, name: str) -> Callable[[Genome], float]:
        """Get a benchmark function by name.

        Args:
            name: Function name ('sphere', 'rastrigin', 'ackley', 'rosenbrock').

        Returns:
            The benchmark function.

        Raises:
            ValueError: If function name is unknown.
        """
        functions = {
            "sphere": self.sphere,
            "rastrigin": self.rastrigin,
            "ackley": self.ackley,
            "rosenbrock": self.rosenbrock,
        }
        if name not in functions:
            raise ValueError(f"Unknown benchmark function: {name}. "
                             f"Available: {list(functions.keys())}")
        return functions[name]


class SyntheticBenchmarkEvaluator(BaseEvaluator):
    """Evaluator that uses synthetic test functions for fast algorithm testing.

    Maps genomes to numerical encodings and evaluates them on
    well-known optimization benchmarks.
    """

    def __init__(
        self,
        function_name: str = "sphere",
        seed: Optional[int] = None,
    ) -> None:
        """Initialize synthetic benchmark evaluator.

        Args:
            function_name: Name of the benchmark function.
            seed: Random seed.
        """
        self.benchmark = SyntheticBenchmark(seed)
        self.function = self.benchmark.get_function(function_name)
        self.function_name = function_name

    def evaluate(self, genome: Genome) -> EvaluationResult:
        """Evaluate a genome on the synthetic benchmark.

        Args:
            genome: Genome to evaluate.

        Returns:
            EvaluationResult with fitness from the synthetic function.
        """
        fitness = self.function(genome)
        n_params = genome.compute_num_params()
        n_layers = len(genome.layers)

        return EvaluationResult(
            fitness=fitness,
            metrics={
                "params": float(n_params),
                "layers": float(n_layers),
                "function": self.function_name,
            },
            valid=True,
        )

    def get_optimal_fitness(self) -> float:
        """Get the known optimal fitness for this function.

        Returns:
            The maximum possible fitness value.
        """
        return 0.0  # All functions have optimum at 0 (negated)
