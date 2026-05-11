"""
Benchmark Comparison Example
============================
Compare different evolutionary algorithms on synthetic benchmarks.

Tests SimpleGA, NSGA-II, and Regularized Evolution on
Sphere, Rastrigin, Ackley, and Rosenbrock functions.
"""

import logging
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from evo_nas.core.evolution import create_engine
from evo_nas.search.space import MLPSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark_comparison")


def run_experiment(algorithm: str, function: str, seed: int) -> dict:
    """Run a single experiment and return results."""
    config = NASConfig(
        pop_size=20,
        generations=5,
        mutation_rate=0.3,
        crossover_rate=0.5,
        sample_size=5,
        seed=seed,
        verbose=0,
    )

    search_space = MLPSearchSpace()
    evaluator = SyntheticBenchmarkEvaluator(function, seed=seed)
    engine = create_engine(algorithm, search_space, evaluator, config)

    start = time.time()
    engine.run(generations=config.generations)
    elapsed = time.time() - start

    stats = engine.get_statistics()
    return {
        "algorithm": algorithm,
        "function": function,
        "best_fitness": stats.get("best_fitness"),
        "final_fitness": stats.get("final_best_fitness"),
        "time": elapsed,
        "generations": stats.get("generations_completed"),
    }


def main():
    logger.info("=" * 60)
    logger.info("EvoNAS - Benchmark Comparison")
    logger.info("=" * 60)

    algorithms = ["simple_ga", "nsga_ii", "regularized_evolution"]
    functions = ["sphere", "rastrigin", "ackley", "rosenbrock"]

    results = []

    for function in functions:
        logger.info(f"\n--- Function: {function.upper()} ---")
        for algorithm in algorithms:
            logger.info(f"  Running {algorithm}...")
            result = run_experiment(algorithm, function, seed=42)
            results.append(result)
            logger.info(
                f"    Best: {result['best_fitness']:.4f} | "
                f"Final: {result['final_fitness']:.4f} | "
                f"Time: {result['time']:.2f}s"
            )

    # Summary table
    logger.info("\n" + "=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    header = f"{'Algorithm':<25} {'Function':<12} {'Best':<12} {'Time':<8}"
    logger.info(header)
    logger.info("-" * 60)

    for r in results:
        logger.info(
            f"{r['algorithm']:<25} {r['function']:<12} "
            f"{r['best_fitness']:<12.4f} {r['time']:<8.2f}"
        )

    logger.info("\nComparison complete!")


if __name__ == "__main__":
    main()
