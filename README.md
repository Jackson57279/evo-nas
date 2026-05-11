# EvoNAS: Evolutionary Neural Architecture Search Engine

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**EvoNAS** is a comprehensive, production-quality framework for automatically discovering optimal neural network architectures using evolutionary algorithms. It implements state-of-the-art evolutionary NAS methods with a modular, extensible design.

## Table of Contents

- [Overview](#overview)
- [Algorithms](#algorithms)
- [Search Spaces](#search-spaces)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Examples](#examples)
- [Visualizations](#visualizations)
- [Extending EvoNAS](#extending-evonas)
- [Architecture](#architecture)
- [Research References](#research-references)

## Overview

Neural Architecture Search (NAS) automates the design of neural networks, replacing manual trial-and-error. Evolutionary NAS applies genetic algorithms to evolve network architectures over generations:

```
Initialize Population → Evaluate Fitness → Select Parents → Crossover & Mutate → Repeat
```

EvoNAS implements this pipeline with:
- **Three evolutionary algorithms**: Simple GA, NSGA-II, Regularized Evolution
- **Three search spaces**: MLP, CNN, Micro-Transformer
- **Composable operations**: Modular mutation and crossover strategies
- **Multi-objective optimization**: Balance accuracy vs. complexity
- **Comprehensive analysis**: Convergence tracking, diversity metrics, Pareto analysis, parameter importance
- **Publication-quality visualizations**: Architecture diagrams, evolution curves, Pareto front plots

## Algorithms

### Simple Genetic Algorithm (SimpleGA)

Standard evolutionary approach with tournament selection, crossover, and mutation:

1. Initialize random population
2. Evaluate all individuals
3. Select parents via tournament selection
4. Apply crossover (with probability) and mutation
5. Evaluate offspring
6. Replace population with elitism
7. Repeat from step 3

**Best for**: Single-objective optimization when the goal is maximizing accuracy.

### NSGA-II (Non-dominated Sorting Genetic Algorithm II)

Multi-objective optimization balancing fitness and architecture complexity:

- Uses non-dominated sorting to rank solutions by Pareto optimality
- Crowding distance maintains diversity within each front
- Simultaneously optimizes for high fitness and low complexity

**Best for**: When you care about both accuracy and model size/efficiency.

### Regularized Evolution

Based on Real et al. (AAAI 2019), introduces an aging mechanism:

1. Maintain a population of size P with age tracking
2. Sample S individuals uniformly
3. Select the best among the sample as parent
4. Mutate to create child
5. Evaluate child
6. Remove the **oldest** individual (not the worst!)
7. Add child to population

The aging mechanism serves as regularization, preventing premature convergence.

**Best for**: Image classifier search, when you want strong exploration.

## Search Spaces

### MLP Search Space
| Parameter | Range |
|-----------|-------|
| Hidden layers | 1-5 |
| Units per layer | 16-512 (powers of 2) |
| Activations | ReLU, Tanh, GELU, SiLU |
| Dropout | 0.0-0.5 |
| Skip connections | Optional |

### CNN Search Space
| Parameter | Range |
|-----------|-------|
| Conv layers | 2-8 |
| Filters | 16-256 (powers of 2) |
| Kernel sizes | 3, 5, 7 |
| Pooling | Max, Avg, None |
| Batch norm | Optional |
| Residual connections | Optional |

### Micro-Transformer Search Space
| Parameter | Range |
|-----------|-------|
| Attention heads | 2-8 |
| Model dimension | 64-256 |
| Transformer layers | 2-6 |
| MLP expansion ratio | 1.0-4.0 |
| Layer norm | After each attention |

## Installation

### Prerequisites
- Python 3.10+
- PyTorch 2.0+

### Install via pip
```bash
pip install evo-nas
```

### Install from source
```bash
git clone https://github.com/yourusername/evo-nas.git
cd evo-nas
uv sync  # or: pip install -e .
```

### Verify installation
```bash
evo-nas --version
evo-nas list-benchmarks
python -m pytest tests/ -v
```

## Quick Start

### Command-Line Interface

```bash
# Run a quick MLP search with SimpleGA
evo-nas search --space mlp --algorithm simple_ga --generations 5 --pop-size 20

# Run CNN search with Regularized Evolution
evo-nas search --space cnn --algorithm regularized_evolution --generations 10 --pop-size 30

# Analyze results
evo-nas analyze results/

# Generate visualizations
evo-nas visualize results/
```

### Python API

```python
from evo_nas.core.evolution import create_engine
from evo_nas.search.space import MLPSearchSpace
from evo_nas.benchmarks.synthetic import SyntheticBenchmarkEvaluator
from evo_nas.utils.config import NASConfig

# Setup
config = NASConfig(pop_size=20, generations=10, seed=42)
search_space = MLPSearchSpace()
evaluator = SyntheticBenchmarkEvaluator("sphere")

# Create and run
engine = create_engine("simple_ga", search_space, evaluator, config)
population = engine.run(generations=10)

# Get best architecture
best = population.get_best()
print(f"Best fitness: {best.fitness:.4f}")
print(f"Parameters: {best.compute_num_params():,}")

for i, layer in enumerate(best.layers):
    print(f"  Layer {i}: {layer.op_type} {layer.params}")
```

### Full MNIST Example

See `examples/nas_mnist.py` for a complete example that searches for an optimal MNIST architecture:

```bash
cd evo-nas
uv run python examples/nas_mnist.py
```

## Examples

The `examples/` directory contains three ready-to-run scripts:

| Example | Description |
|---------|-------------|
| `nas_mnist.py` | Full NAS workflow on MNIST (small population for speed) |
| `benchmark_comparison.py` | Compare SimpleGA, NSGA-II, Regularized Evolution on 4 benchmarks |
| `analyze_results.py` | Comprehensive analysis and visualization of NAS results |

## Visualizations

EvoNAS generates publication-quality plots:

| Visualization | Description |
|---------------|-------------|
| **Evolution Progress** | Fitness over generations (max, mean, min) |
| **Architecture Diagram** | Network topology visualization |
| **Pareto Frontier** | Fitness vs complexity trade-off |
| **Search Space** | 2D PCA projection of all architectures |
| **Diversity Heatmap** | Population diversity over time |
| **Parameter Importance** | Which architectural choices matter most |

## Extending EvoNAS

### Custom Search Space

```python
from evo_nas.search.space import SearchSpace
from evo_nas.core.genome import Genome, LayerConfig

class MySearchSpace(SearchSpace):
    def sample_random(self, rng=None):
        # Define your architecture sampling logic
        return Genome(layers=[
            LayerConfig("linear", {"out_features": 128, "activation": "relu"}),
        ])

    def mutate(self, genome, mutation_rate=0.3, rng=None):
        # Define mutation rules
        ...

    def crossover(self, g1, g2, method="single_point", rng=None):
        return g1.crossover(g2, method, rng)

    def validate(self, genome):
        return len(genome.layers) > 0
```

### Custom Evaluator

```python
from evo_nas.evaluate.base import BaseEvaluator, EvaluationResult

class MyEvaluator(BaseEvaluator):
    def evaluate(self, genome):
        # Build model, train, return fitness
        return EvaluationResult(fitness=0.95, metrics={"params": 1000})
```

### Custom Mutation Operation

```python
from evo_nas.search.operations import MutationOp

class MyMutation(MutationOp):
    def mutate(self, genome, search_space, rng=None):
        # Custom mutation logic
        ...
```

## Architecture

```
evo-nas/
├── src/evo_nas/
│   ├── core/          # Core data structures
│   │   ├── genome.py      # Genome/individual representation
│   │   ├── population.py  # Population management
│   │   └── evolution.py   # Evolutionary algorithms
│   ├── search/        # Search space & genetic operations
│   │   ├── space.py       # Architecture search spaces
│   │   ├── operations.py  # Mutation & crossover operations
│   │   └── selection.py   # Parent selection strategies
│   ├── evaluate/      # Fitness evaluation
│   │   ├── base.py        # Abstract evaluator
│   │   ├── trainer.py     # Training-based evaluator
│   │   └── predictor.py   # Surrogate performance predictor
│   ├── architectures/ # PyTorch model builders
│   │   ├── mlp.py         # MLP builder
│   │   ├── cnn.py         # CNN builder
│   │   └── transformer.py # Transformer builder
│   ├── analysis/      # Results analysis
│   │   ├── pareto.py      # Pareto frontier computation
│   │   ├── diversity.py   # Population diversity metrics
│   │   ├── convergence.py # Convergence analysis
│   │   └── importance.py  # Parameter importance analysis
│   ├── visualization/ # Plotting and visualization
│   │   ├── search_space.py
│   │   ├── evolution.py
│   │   ├── architectures.py
│   │   └── pareto_front.py
│   ├── benchmarks/    # Standard benchmarks
│   │   ├── synthetic.py   # Test functions (Sphere, Rastrigin, etc.)
│   │   └── mnist_benchmark.py
│   ├── utils/         # Utilities
│   │   └── config.py      # Configuration management
│   └── cli.py         # Command-line interface
├── tests/             # Comprehensive test suite
├── examples/          # Ready-to-run examples
└── pyproject.toml     # Project configuration
```

## Research References

1. **Regularized Evolution for Image Classifier Architecture Search**
   Real, E., Aggarwal, A., Huang, Y., & Le, Q. V. (AAAI 2019)
   *Introduces the aging-based regularization for evolutionary NAS.*

2. **NSGA-II: A Fast and Elitist Multiobjective Genetic Algorithm**
   Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (IEEE TEC 2002)
   *Multi-objective optimization with non-dominated sorting.*

3. **Neural Architecture Search: A Survey**
   Elsken, T., Metzen, J. H., & Hutter, F. (JMLR 2019)
   *Comprehensive survey of NAS methods.*

4. **Learning Transferable Architectures for Scalable Image Recognition**
   Zoph, B., Vasudevan, V., Shlens, J., & Le, Q. V. (CVPR 2018)
   *NASNet search space design patterns.*

5. **Efficient Neural Architecture Search via Parameter Sharing**
   Pham, H., Guan, M. Y., Zoph, B., Le, Q. V., & Dean, J. (ICML 2018)
   *Weight-sharing approaches for efficient NAS.*

---

## License

MIT License. See LICENSE file for details.
