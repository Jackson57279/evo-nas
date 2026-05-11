"""
Analyze NAS Results Example
===========================
Analyze and visualize results from a completed NAS run.

Demonstrates the analysis module's capabilities:
- Convergence analysis
- Population diversity
- Pareto frontier computation
- Parameter importance
- Architecture visualization
"""

import logging
import os
import sys
from typing import List

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from evo_nas.core.evolution import SimpleGA, create_engine
from evo_nas.core.genome import Genome
from evo_nas.core.population import Population
from evo_nas.search.space import MLPSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig
from evo_nas.analysis.convergence import ConvergenceAnalyzer
from evo_nas.analysis.diversity import DiversityAnalyzer
from evo_nas.analysis.pareto import ParetoFrontier
from evo_nas.analysis.importance import ImportanceAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("analyze_results")


def main():
    logger.info("=" * 50)
    logger.info("EvoNAS - Results Analysis")
    logger.info("=" * 50)

    # First, run a quick NAS to get results
    logger.info("Running quick NAS to generate analysis data...")
    config = NASConfig(
        pop_size=15,
        generations=5,
        mutation_rate=0.3,
        crossover_rate=0.5,
        seed=42,
        verbose=0,
    )

    search_space = MLPSearchSpace()
    evaluator = SyntheticBenchmarkEvaluator("rastrigin", seed=42)
    engine = create_engine("simple_ga", search_space, evaluator, config)
    final_population = engine.run(generations=config.generations)

    all_genomes = final_population.genomes
    logger.info(f"Total genomes: {len(all_genomes)}")

    # 1. Convergence Analysis
    logger.info("\n" + "-" * 40)
    logger.info("1. CONVERGENCE ANALYSIS")
    logger.info("-" * 40)

    conv_analyzer = ConvergenceAnalyzer()
    stats = engine.get_statistics()
    if stats.get("generations_completed", 0) > 0:
        logger.info(f"Total generations: {stats['generations_completed']}")
        logger.info(f"Best fitness ever: {stats['best_fitness']:.4f}")
        logger.info(f"Final best fitness: {stats['final_best_fitness']:.4f}")
        logger.info(f"Final mean fitness: {stats['final_mean_fitness']:.4f}")

    conv_summary = conv_analyzer.summary()
    logger.info(f"Convergence summary: {conv_summary}")

    # 2. Diversity Analysis
    logger.info("\n" + "-" * 40)
    logger.info("2. DIVERSITY ANALYSIS")
    logger.info("-" * 40)

    div_analyzer = DiversityAnalyzer()
    div_metrics = div_analyzer.compute_all(all_genomes)
    logger.info(f"Genotypic diversity: {div_metrics['genotypic_diversity']:.4f}")
    logger.info(f"Phenotypic diversity: {div_metrics['phenotypic_diversity']:.4f}")
    logger.info(f"Evaluated ratio: {div_metrics['evaluated_ratio']:.2f}")

    # Novelty of best genome
    best = final_population.get_best()
    if best:
        novelty = div_analyzer.novelty_score(best, all_genomes, k=3)
        logger.info(f"Novelty of best genome: {novelty:.4f}")

    # 3. Pareto Analysis
    logger.info("\n" + "-" * 40)
    logger.info("3. PARETO FRONTIER ANALYSIS")
    logger.info("-" * 40)

    frontier = ParetoFrontier()
    pareto_genomes = frontier.compute(all_genomes)
    logger.info(f"Pareto-optimal: {len(pareto_genomes)}/{len(all_genomes)}")

    if pareto_genomes:
        pareto_stats = frontier.get_front_statistics(all_genomes)
        logger.info(f"Best fitness on frontier: {pareto_stats['best_fitness']:.4f}")
        logger.info(f"Best complexity on frontier: {pareto_stats['best_complexity']:.0f}")
        logger.info(f"Hypervolume: {pareto_stats['hypervolume']:.4f}")

    # 4. Parameter Importance
    logger.info("\n" + "-" * 40)
    logger.info("4. PARAMETER IMPORTANCE")
    logger.info("-" * 40)

    imp_analyzer = ImportanceAnalyzer()
    importances = imp_analyzer.analyze(all_genomes, method="correlation")

    if importances:
        logger.info("Top parameters influencing fitness:")
        for name, score in list(importances.items())[:5]:
            logger.info(f"  {name}: {score:.4f}")

    # 5. Architecture of best genome
    if best:
        logger.info("\n" + "-" * 40)
        logger.info("5. BEST ARCHITECTURE")
        logger.info("-" * 40)
        logger.info(f"Fitness: {best.fitness:.4f}")
        logger.info(f"Parameters: {best.compute_num_params():,}")
        logger.info(f"Depth: {best.compute_depth()} layers")
        logger.info(f"Skip connections: {len(best.skip_connections)}")
        logger.info("\nLayer sequence:")
        for i, layer in enumerate(best.layers):
            logger.info(f"  {i}: {layer.op_type} {layer.params}")

    # 6. Generate visualizations
    logger.info("\n" + "-" * 40)
    logger.info("6. VISUALIZATIONS")
    logger.info("-" * 40)

    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend

        from evo_nas.visualization.evolution import plot_evolution_progress
        from evo_nas.visualization.pareto_front import (
            plot_pareto_frontier,
            plot_parameter_importance,
        )
        from evo_nas.visualization.architectures import plot_architecture
        from evo_nas.visualization.search_space import plot_search_space

        os.makedirs("results", exist_ok=True)

        # Evolution progress
        gens = list(range(1, len(stats["best_fitness_history"]) + 1))
        plot_evolution_progress(
            {"max": stats["best_fitness_history"], "mean": stats["mean_fitness_history"]},
            gens,
            title="Evolution Progress (Rastrigin)",
            save_path="results/analysis_evolution.png",
        )
        logger.info("  Evolution progress -> results/analysis_evolution.png")

        # Pareto frontier
        plot_pareto_frontier(
            all_genomes,
            title="Pareto Frontier",
            save_path="results/analysis_pareto.png",
        )
        logger.info("  Pareto frontier -> results/analysis_pareto.png")

        # Architecture
        if best:
            plot_architecture(
                best,
                title=f"Best Architecture (Fitness: {best.fitness:.4f})",
                save_path="results/analysis_architecture.png",
            )
            logger.info("  Architecture diagram -> results/analysis_architecture.png")

        # Parameter importance
        if importances:
            plot_parameter_importance(
                importances,
                title="Parameter Importance",
                save_path="results/analysis_importance.png",
            )
            logger.info("  Parameter importance -> results/analysis_importance.png")

        # Search space
        plot_search_space(
            all_genomes,
            highlight_genomes=[best] if best else None,
            title="Search Space Projection",
            save_path="results/analysis_search_space.png",
        )
        logger.info("  Search space -> results/analysis_search_space.png")

    except Exception as e:
        logger.warning(f"Visualization generation failed: {e}")
        import traceback
        traceback.print_exc()

    logger.info("\nAnalysis complete! Check results/ for visualizations.")


if __name__ == "__main__":
    main()
