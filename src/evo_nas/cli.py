"""Command-line interface for EvoNAS."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np

from evo_nas import __version__
from evo_nas.core.evolution import create_engine, EvolutionEngine
from evo_nas.core.genome import Genome
from evo_nas.evaluate.trainer import TrainingEvaluator
from evo_nas.evaluate.base import BaseEvaluator
from evo_nas.utils.config import NASConfig, load_config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evo_nas.cli")


def _get_search_space(space_type: str, config: NASConfig) -> Any:
    """Get search space instance by type name."""
    if space_type == "mlp":
        from evo_nas.search.space import MLPSearchSpace
        return MLPSearchSpace()
    elif space_type == "cnn":
        from evo_nas.search.space import CNNSearchSpace
        return CNNSearchSpace()
    elif space_type == "transformer":
        from evo_nas.search.space import MicroTransformerSearchSpace
        return MicroTransformerSearchSpace()
    else:
        raise ValueError(f"Unknown search space: {space_type}")


def _get_evaluator(config: NASConfig) -> BaseEvaluator:
    """Get evaluator based on config."""
    input_shape = {
        "mlp": (784,),
        "cnn": (1, 28, 28),
        "transformer": (64,),
    }.get(config.search_space, (1, 28, 28))

    from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator

    # If epochs <= 0, use synthetic benchmark
    if config.train_epochs <= 0:
        return SyntheticBenchmarkEvaluator("sphere", config.seed)

    return TrainingEvaluator(
        search_space_type=config.search_space,
        input_shape=input_shape,
        num_classes=10,
        train_epochs=config.train_epochs,
        batch_size=config.batch_size,
        learning_rate=config.learning_rate,
        early_stopping_patience=config.early_stopping_patience,
        validation_split=config.validation_split,
        device=config.device,
        verbose=config.verbose >= 2,
    )


def cmd_search(args: argparse.Namespace) -> None:
    """Run a NAS search.

    Args:
        args: Command-line arguments.
    """
    # Load config
    if args.config:
        config = load_config(args.config)
    else:
        config = NASConfig(
            search_space=args.space or "mlp",
            algorithm=args.algorithm or "simple_ga",
            pop_size=args.pop_size or 50,
            generations=args.generations or 10,
            mutation_rate=args.mutation_rate or 0.3,
            crossover_rate=args.crossover_rate or 0.5,
            train_epochs=args.epochs or 5,
            seed=args.seed,
            verbose=2 if args.verbose else 1,
            results_dir=args.output or "results",
            checkpoint_freq=args.checkpoint_freq or 0,
        )

    logger.info(f"Running NAS search with config: {config.to_dict()}")

    # Setup
    search_space = _get_search_space(config.search_space, config)
    evaluator = _get_evaluator(config)
    engine = create_engine(config.algorithm, search_space, evaluator, config)

    # Run
    population = engine.run(config.generations)

    # Results
    best = population.get_best()
    if best:
        logger.info(f"Best genome fitness: {best.fitness:.4f}")
        logger.info(f"Best genome layers: {len(best.layers)}")
        logger.info(f"Best genome params: {best.compute_num_params()}")

    # Save results
    os.makedirs(config.results_dir, exist_ok=True)
    results = {
        "config": config.to_dict(),
        "statistics": engine.get_statistics(),
        "best_genome": {
            "layers": [
                {"op_type": l.op_type, "params": dict(l.params)}
                for l in best.layers
            ] if best else [],
            "skip_connections": list(best.skip_connections) if best else [],
            "fitness": best.fitness if best else None,
            "num_params": best.compute_num_params() if best else 0,
        } if best else None,
        "population": [
            {
                "fitness": g.fitness,
                "num_layers": len(g.layers),
                "num_params": g.compute_num_params(),
            }
            for g in population.genomes
        ],
    }

    results_path = os.path.join(config.results_dir, "nas_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {results_path}")

    # Generate visualizations
    try:
        from evo_nas.visualization.evolution import plot_evolution_progress
        stats = engine.get_statistics()
        if stats.get("generations_completed", 0) > 0:
            gens = list(range(1, stats["generations_completed"] + 1))
            plot_evolution_progress(
                {"max": stats["best_fitness_history"], "mean": stats["mean_fitness_history"]},
                gens,
                title=f"NAS Evolution - {config.algorithm}",
                save_path=os.path.join(config.results_dir, "evolution_progress.png"),
            )
            logger.info(f"Evolution progress plot saved")

        from evo_nas.visualization.architectures import plot_architecture
        if best:
            plot_architecture(
                best,
                title=f"Best Architecture (Fitness: {best.fitness:.4f})",
                save_path=os.path.join(config.results_dir, "best_architecture.png"),
            )
            logger.info(f"Architecture diagram saved")
    except Exception as e:
        logger.warning(f"Visualization failed: {e}")

    logger.info("NAS search completed!")


def cmd_analyze(args: argparse.Namespace) -> None:
    """Analyze NAS search results.

    Args:
        args: Command-line arguments.
    """
    # Load results
    results_path = args.results
    if os.path.isdir(results_path):
        results_path = os.path.join(results_path, "nas_results.json")

    if not os.path.exists(results_path):
        logger.error(f"Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path) as f:
        results = json.load(f)

    logger.info(f"Analyzing results from {results_path}")

    # Reconstruct genomes
    genomes = []
    for g_data in results.get("population", []):
        genome_data = results.get("best_genome", {})
        genome = Genome(
            layers=[
                __import__("evo_nas.core.genome", fromlist=["LayerConfig"]).LayerConfig(
                    l["op_type"], l["params"]
                )
                for l in genome_data.get("layers", [])
            ],
        )
        genome.fitness = g_data.get("fitness")
        genomes.append(genome)

    if not genomes:
        logger.warning("No genomes found in results")
        return

    # Analyze convergence
    from evo_nas.analysis.convergence import ConvergenceAnalyzer
    analyzer = ConvergenceAnalyzer()
    history = results.get("statistics", {}).get("best_fitness_history", [])
    if history:
        logger.info(f"Best fitness over run: {max(history):.4f}")
        logger.info(f"Final fitness: {history[-1]:.4f}")

    # Analyze diversity
    if len(genomes) > 1:
        from evo_nas.analysis.diversity import DiversityAnalyzer
        div_analyzer = DiversityAnalyzer()
        metrics = div_analyzer.compute_all(genomes)
        logger.info(f"Population diversity: {metrics}")

    # Analyze importance
    from evo_nas.analysis.importance import ImportanceAnalyzer
    imp_analyzer = ImportanceAnalyzer()
    importances = imp_analyzer.analyze(genomes)
    if importances:
        logger.info("Top 5 important parameters:")
        for name, score in list(importances.items())[:5]:
            logger.info(f"  {name}: {score:.4f}")

    # Pareto analysis
    from evo_nas.analysis.pareto import ParetoFrontier
    frontier = ParetoFrontier()
    pareto = frontier.compute(genomes)
    logger.info(f"Pareto front: {len(pareto)}/{len(genomes)} non-dominated solutions")

    # Save analysis results
    analysis = {
        "n_genomes": len(genomes),
        "n_pareto": len(pareto),
        "convergence": {
            "best_fitness": max(history) if history else None,
            "final_fitness": history[-1] if history else None,
        },
        "top_importances": dict(list(importances.items())[:10]) if importances else {},
    }

    out_path = os.path.join(os.path.dirname(results_path), "analysis.json")
    with open(out_path, "w") as f:
        json.dump(analysis, f, indent=2)
    logger.info(f"Analysis saved to {out_path}")


def cmd_visualize(args: argparse.Namespace) -> None:
    """Generate visualizations from NAS results.

    Args:
        args: Command-line arguments.
    """
    results_dir = args.results
    results_path = os.path.join(results_dir, "nas_results.json")

    if not os.path.exists(results_path):
        logger.error(f"Results file not found: {results_path}")
        sys.exit(1)

    with open(results_path) as f:
        results = json.load(f)

    stats = results.get("statistics", {})
    output_dir = os.path.join(results_dir, "visualizations")
    os.makedirs(output_dir, exist_ok=True)

    # Evolution progress
    if stats.get("generations_completed", 0) > 0:
        from evo_nas.visualization.evolution import plot_evolution_progress
        gens = list(range(1, stats["generations_completed"] + 1))
        plot_evolution_progress(
            {
                "max": stats.get("best_fitness_history", []),
                "mean": stats.get("mean_fitness_history", []),
            },
            gens,
            title="Evolution Progress",
            save_path=os.path.join(output_dir, "evolution_progress.png"),
        )
        logger.info("Generated evolution progress plot")

    # Best architecture
    best_data = results.get("best_genome", {})
    if best_data and best_data.get("layers"):
        from evo_nas.core.genome import LayerConfig
        from evo_nas.visualization.architectures import plot_architecture

        genome = Genome(
            layers=[LayerConfig(l["op_type"], l["params"]) for l in best_data["layers"]],
            skip_connections=[tuple(sc) for sc in best_data.get("skip_connections", [])],
        )
        genome.fitness = best_data.get("fitness")

        plot_architecture(
            genome,
            title=f"Best Architecture (Fitness: {genome.fitness:.4f})",
            save_path=os.path.join(output_dir, "best_architecture.png"),
        )
        logger.info("Generated architecture diagram")

    # Parameter importance if available
    analysis_path = os.path.join(results_dir, "analysis.json")
    if os.path.exists(analysis_path):
        with open(analysis_path) as f:
            analysis = json.load(f)
        if analysis.get("top_importances"):
            from evo_nas.visualization.pareto_front import plot_parameter_importance
            plot_parameter_importance(
                analysis["top_importances"],
                title="Parameter Importance",
                save_path=os.path.join(output_dir, "parameter_importance.png"),
            )
            logger.info("Generated parameter importance plot")

    logger.info(f"Visualizations saved to {output_dir}")


def cmd_list_benchmarks(args: argparse.Namespace) -> None:
    """List available benchmarks.

    Args:
        args: Command-line arguments.
    """
    _ = args  # Unused
    print("\nAvailable Benchmarks:")
    print("=" * 50)
    print("\nSynthetic Functions:")
    print("  sphere     - Simple convex function (f(x) = -sum(x_i^2))")
    print("  rastrigin  - Highly multimodal, many local optima")
    print("  ackley     - Multimodal with many local minima")
    print("  rosenbrock - Valley-shaped with narrow ridge")

    print("\nReal Datasets:")
    print("  mnist      - MNIST digit classification (small, fast)")
    print("  (more coming soon)")

    print("\nAvailable Algorithms:")
    print("  simple_ga           - Standard genetic algorithm")
    print("  nsga_ii             - Multi-objective optimization")
    print("  regularized_evolution - Aging-based regularization")

    print("\nAvailable Search Spaces:")
    print("  mlp         - Multi-Layer Perceptron (1-5 layers)")
    print("  cnn         - Convolutional Neural Network (2-8 layers)")
    print("  transformer - Mini Transformer (2-6 layers)")
    print()


def main() -> None:
    """Main entry point for the evo-nas CLI."""
    parser = argparse.ArgumentParser(
        description=f"EvoNAS v{__version__} - Evolutionary Neural Architecture Search",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  evo-nas search --space mlp --algorithm simple_ga --generations 10 --pop-size 20
  evo-nas search --config config.yaml
  evo-nas analyze results/
  evo-nas visualize results/
  evo-nas list-benchmarks
        """,
    )
    parser.add_argument("--version", action="version", version=f"EvoNAS v{__version__}")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Search command
    search_parser = subparsers.add_parser("search", help="Run NAS search")
    search_parser.add_argument("--config", "-c", type=str, help="Config file path")
    search_parser.add_argument("--space", "-s", type=str, default="mlp",
                               choices=["mlp", "cnn", "transformer"],
                               help="Search space type")
    search_parser.add_argument("--algorithm", "-a", type=str, default="simple_ga",
                               choices=["simple_ga", "nsga_ii", "regularized_evolution"],
                               help="Evolution algorithm")
    search_parser.add_argument("--generations", "-g", type=int, default=10,
                               help="Number of generations")
    search_parser.add_argument("--pop-size", "-p", type=int, default=50,
                               help="Population size")
    search_parser.add_argument("--mutation-rate", "-m", type=float, default=0.3,
                               help="Mutation rate")
    search_parser.add_argument("--crossover-rate", "-cr", type=float, default=0.5,
                               help="Crossover rate")
    search_parser.add_argument("--epochs", "-e", type=int, default=5,
                               help="Training epochs per evaluation")
    search_parser.add_argument("--seed", type=int, default=None, help="Random seed")
    search_parser.add_argument("--output", "-o", type=str, default="results",
                               help="Output directory")
    search_parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    search_parser.add_argument("--checkpoint-freq", type=int, default=0,
                               help="Checkpoint frequency (0 = no checkpoints)")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze search results")
    analyze_parser.add_argument("results", type=str, help="Results directory or file")

    # Visualize command
    viz_parser = subparsers.add_parser("visualize", help="Generate visualizations")
    viz_parser.add_argument("results", type=str, help="Results directory")

    # List benchmarks command
    subparsers.add_parser("list-benchmarks", help="List available benchmarks")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    if args.command == "search":
        cmd_search(args)
    elif args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "visualize":
        cmd_visualize(args)
    elif args.command == "list-benchmarks":
        cmd_list_benchmarks(args)


if __name__ == "__main__":
    main()
