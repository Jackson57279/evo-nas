"""Configuration management for EvoNAS."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Optional


@dataclass
class NASConfig:
    """Central configuration for a NAS run.

    Attributes:
        search_space: Type of search space ('mlp', 'cnn', 'transformer').
        algorithm: Evolution algorithm ('simple_ga', 'nsga_ii', 'regularized_evolution').
        pop_size: Number of individuals in the population.
        generations: Number of generations to run.
        mutation_rate: Probability of mutation per offspring.
        crossover_rate: Probability of crossover per mating.
        tournament_size: Size of tournament for tournament selection.
        elitism_count: Number of top individuals to keep each generation.
        sample_size: Subset size for RegularizedEvolution.
        train_epochs: Number of epochs for training evaluation.
        batch_size: Batch size for training evaluation.
        learning_rate: Learning rate for training evaluation.
        early_stopping_patience: Patience for early stopping.
        validation_split: Fraction of data for validation.
        seed: Random seed for reproducibility.
        results_dir: Directory to save results.
        checkpoint_freq: Save checkpoint every N generations (0 = no checkpoints).
        device: Device for PyTorch ('auto', 'cpu', 'cuda').
        verbose: Verbosity level (0 = silent, 1 = progress, 2 = detailed).
    """
    search_space: str = "mlp"
    algorithm: str = "simple_ga"
    pop_size: int = 50
    generations: int = 10
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    tournament_size: int = 3
    elitism_count: int = 2
    sample_size: int = 10
    train_epochs: int = 5
    batch_size: int = 64
    learning_rate: float = 0.001
    early_stopping_patience: int = 3
    validation_split: float = 0.2
    seed: Optional[int] = None
    results_dir: str = "results"
    checkpoint_freq: int = 0
    device: str = "auto"
    verbose: int = 1

    def __post_init__(self) -> None:
        if self.device == "auto":
            import torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)

    def save(self, path: str) -> None:
        """Save config to JSON file."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "NASConfig":
        """Load config from JSON or YAML file."""
        with open(path) as f:
            if path.endswith((".yaml", ".yml")):
                import yaml
                data = yaml.safe_load(f)
            else:
                data = json.load(f)
        return cls(**data)

    @classmethod
    def default(cls) -> "NASConfig":
        """Return default configuration."""
        return cls()


def load_config(path: str) -> NASConfig:
    """Load configuration from file."""
    return NASConfig.load(path)


def save_config(config: NASConfig, path: str) -> None:
    """Save configuration to file."""
    config.save(path)
