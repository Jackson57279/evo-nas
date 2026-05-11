"""
EvoNAS MNIST Example
====================
Evolutionary Neural Architecture Search on MNIST.

This example demonstrates a complete NAS workflow:
1. Define search space (MLP for MNIST)
2. Run evolutionary search with SimpleGA
3. Visualize results

For speed, uses small population and few generations.
"""

import logging
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from evo_nas.core.evolution import SimpleGA, create_engine
from evo_nas.search.space import MLPSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("nas_mnist")


def main():
    # Configuration
    config = NASConfig(
        search_space="mlp",
        algorithm="simple_ga",
        pop_size=10,
        generations=3,
        mutation_rate=0.3,
        crossover_rate=0.5,
        seed=42,
        verbose=1,
    )

    logger.info("=" * 50)
    logger.info("EvoNAS - MNIST Architecture Search")
    logger.info("=" * 50)
    logger.info(f"Algorithm: {config.algorithm}")
    logger.info(f"Population: {config.pop_size}")
    logger.info(f"Generations: {config.generations}")
    logger.info(f"Search Space: {config.search_space}")

    # Setup search space and evaluator
    logger.info("\nInitializing search space...")
    search_space = MLPSearchSpace(
        min_layers=1,
        max_layers=3,
        min_units=16,
        max_units=128,
        activations=["relu", "tanh"],
    )

    # Use synthetic benchmark for speed (acts as proxy for real MNIST eval)
    # Replace with MNISTBenchmark for real training
    evaluator = SyntheticBenchmarkEvaluator("sphere", seed=config.seed)

    # Create and run engine
    logger.info("\nStarting evolution...")
    engine = create_engine(config.algorithm, search_space, evaluator, config)
    final_population = engine.run(generations=config.generations)

    # Results
    logger.info("\n" + "=" * 50)
    logger.info("RESULTS")
    logger.info("=" * 50)

    best = final_population.get_best()
    if best:
        logger.info(f"Best genome fitness: {best.fitness:.4f}")
        logger.info(f"Best genome depth: {best.compute_depth()} layers")
        logger.info(f"Best genome params: {best.compute_num_params():,}")

        logger.info("\nBest architecture layers:")
        for i, layer in enumerate(best.layers):
            logger.info(f"  Layer {i}: {layer.op_type} {layer.params}")

    stats = final_population.get_stats()
    logger.info(f"\nFinal population statistics:")
    logger.info(f"  Mean fitness: {stats['mean']:.4f}")
    logger.info(f"  Max fitness: {stats['max']:.4f}")
    logger.info(f"  Std fitness: {stats['std']:.4f}")
    logger.info(f"  Population size: {stats['count']}")

    # Save best genome info
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    if best:
        with open(os.path.join(results_dir, "best_genome.txt"), "w") as f:
            f.write(f"Fitness: {best.fitness}\n")
            f.write(f"Parameters: {best.compute_num_params():,}\n")
            f.write(f"Depth: {best.compute_depth()}\n")
            f.write("\nLayers:\n")
            for i, layer in enumerate(best.layers):
                f.write(f"  {i}: {layer.op_type} {layer.params}\n")
            if best.skip_connections:
                f.write(f"\nSkip connections: {best.skip_connections}\n")
        logger.info(f"\nBest genome saved to {results_dir}/best_genome.txt")

    # Visualize (if matplotlib available)
    try:
        from evo_nas.visualization.evolution import plot_evolution_progress
        stats_dict = engine.get_statistics()
        gens = list(range(1, len(stats_dict["best_fitness_history"]) + 1))
        plot_evolution_progress(
            {
                "max": stats_dict["best_fitness_history"],
                "mean": stats_dict["mean_fitness_history"],
            },
            gens,
            title="MNIST NAS - Evolution Progress",
            save_path=os.path.join(results_dir, "mnist_evolution.png"),
        )
        logger.info(f"Evolution plot saved to {results_dir}/mnist_evolution.png")

        from evo_nas.visualization.architectures import plot_architecture
        if best:
            plot_architecture(
                best,
                title=f"Best MNIST Architecture (Fitness: {best.fitness:.4f})",
                save_path=os.path.join(results_dir, "best_mnist_architecture.png"),
            )
            logger.info(f"Architecture diagram saved")
    except Exception as e:
        logger.warning(f"Visualization skipped: {e}")

    logger.info("\nNAS search completed successfully!")


if __name__ == "__main__":
    main()
