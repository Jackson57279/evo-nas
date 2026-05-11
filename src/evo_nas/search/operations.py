"""Mutation and crossover operations for evolutionary NAS.

Provides composable operations that can be combined to form
custom mutation and crossover strategies for genomes.
"""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome, LayerConfig

logger = logging.getLogger(__name__)


class MutationOp(ABC):
    """Abstract base class for mutation operations."""

    @abstractmethod
    def mutate(
        self,
        genome: Genome,
        search_space: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Apply mutation to a genome.

        Args:
            genome: The genome to mutate.
            search_space: Search space for parameter bounds.
            rng: Optional numpy random generator.

        Returns:
            A new mutated genome.
        """
        ...


class AddLayerMutation(MutationOp):
    """Mutation that adds a new layer to the genome."""

    def __init__(self, position: str = "random") -> None:
        """Initialize add layer mutation.

        Args:
            position: Where to add ('random', 'front', 'back').
        """
        self.position = position

    def mutate(
        self,
        genome: Genome,
        search_space: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Add a random layer to the genome."""
        if rng is None:
            rng = np.random.default_rng()

        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        # Sample a random layer from the search space's layer types
        new_layer = self._sample_layer(search_space, rng)
        if new_layer is None:
            return new

        if self.position == "front":
            new.layers.insert(0, new_layer)
        elif self.position == "back":
            new.layers.append(new_layer)
        else:  # random
            idx = int(rng.integers(0, len(new.layers) + 1))
            new.layers.insert(idx, new_layer)

        return new

    def _sample_layer(
        self, search_space: Any, rng: np.random.Generator
    ) -> Optional[LayerConfig]:
        """Sample a random layer configuration from the search space."""
        # Determine available layer types based on search space type
        space_name = type(search_space).__name__.lower()

        if "mlp" in space_name:
            out_features = int(2 ** rng.integers(4, 10))  # 16-512
            activation = str(rng.choice(["relu", "tanh", "gelu", "silu"]))
            return LayerConfig("linear", {
                "out_features": out_features,
                "activation": activation,
            })
        elif "cnn" in space_name:
            out_channels = int(2 ** rng.integers(4, 9))  # 16-256
            kernel_size = int(rng.choice([3, 5, 7]))
            return LayerConfig("conv2d", {
                "out_channels": out_channels,
                "kernel_size": kernel_size,
                "stride": 1,
                "padding": kernel_size // 2,
                "activation": "relu",
                "batch_norm": rng.random() < 0.5,
            })
        elif "transformer" in space_name:
            d_model = int(2 ** rng.integers(6, 9))  # 64-256
            n_head_options = [h for h in range(2, 9) if d_model % h == 0]
            n_head = int(rng.choice(n_head_options)) if n_head_options else 4
            return LayerConfig("attention", {
                "d_model": d_model,
                "n_head": n_head,
            })

        return None


class RemoveLayerMutation(MutationOp):
    """Mutation that removes a random layer from the genome."""

    def mutate(
        self,
        genome: Genome,
        search_space: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Remove a random layer from the genome."""
        if rng is None:
            rng = np.random.default_rng()

        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        if len(new.layers) <= 1:
            return new

        # Filter layers that can be safely removed (based on search space constraints)
        removable = list(range(len(new.layers)))

        if not removable:
            return new

        idx = int(rng.choice(removable))
        removed_layer = new.layers.pop(idx)

        # Also remove associated skip connections
        new.skip_connections = [
            (s, d) for s, d in new.skip_connections
            if s != idx and d != idx
        ]
        # Adjust indices for connections after the removed layer
        adjusted = []
        for s, d in new.skip_connections:
            s_adj = s - 1 if s > idx else s
            d_adj = d - 1 if d > idx else d
            if s_adj < d_adj:
                adjusted.append((s_adj, d_adj))
        new.skip_connections = adjusted

        _ = removed_layer  # removed layer reference retained for debugging
        return new


class ChangeParamMutation(MutationOp):
    """Mutation that modifies a random parameter of a random layer."""

    def __init__(self, perturbation_scale: float = 0.5) -> None:
        """Initialize parameter change mutation.

        Args:
            perturbation_scale: Scale of parameter perturbations.
        """
        self.perturbation_scale = perturbation_scale

    def mutate(
        self,
        genome: Genome,
        search_space: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Modify a random parameter in the genome."""
        if rng is None:
            rng = np.random.default_rng()

        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        if not new.layers:
            return new

        layer_idx = int(rng.integers(0, len(new.layers)))
        layer = new.layers[layer_idx]

        if not layer.params:
            return new

        param_key = str(rng.choice(list(layer.params.keys())))
        current_val = layer.params[param_key]

        if isinstance(current_val, (int, float)):
            if isinstance(current_val, int):
                # Toggle between nearby powers of 2 or adjust integer
                if current_val > 0:
                    factor = 2.0 if rng.random() < 0.5 else 0.5
                    new_val = int(max(1, current_val * factor))
                else:
                    new_val = current_val + int(rng.integers(-1, 2))
                layer.params[param_key] = new_val
            else:
                # Perturb float
                noise = rng.normal(0, self.perturbation_scale * abs(current_val) + 0.01)
                layer.params[param_key] = round(float(current_val + noise), 4)
        elif isinstance(current_val, bool):
            layer.params[param_key] = not current_val
        elif isinstance(current_val, str):
            # Toggle activation
            _ = current_val
            choices = {"relu", "tanh", "gelu", "silu", "linear"}
            if layer.params.get(param_key) in choices:
                rest = list(choices - {layer.params[param_key]})
                if rest:
                    layer.params[param_key] = str(rng.choice(rest))

        return new


class AddSkipConnection(MutationOp):
    """Mutation that adds or removes a skip connection."""

    def mutate(
        self,
        genome: Genome,
        search_space: Any,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Add or remove a skip connection."""
        if rng is None:
            rng = np.random.default_rng()

        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        if len(new.layers) < 3:
            return new

        if rng.random() < 0.5 or not new.skip_connections:
            # Add connection
            max_attempts = 10
            for _ in range(max_attempts):
                src = int(rng.integers(0, len(new.layers) - 1))
                dst = int(rng.integers(src + 1, len(new.layers)))
                if (src, dst) not in new.skip_connections:
                    new.skip_connections.append((src, dst))
                    break
        else:
            # Remove connection
            idx = int(rng.integers(0, len(new.skip_connections)))
            new.skip_connections.pop(idx)

        return new


class CrossoverOp(ABC):
    """Abstract base class for crossover operations."""

    @abstractmethod
    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Apply crossover between two genomes.

        Args:
            g1: First parent.
            g2: Second parent.
            rng: Optional numpy random generator.

        Returns:
            Two child genomes.
        """
        ...


class SinglePointCrossover(CrossoverOp):
    """Single-point crossover at a random position."""

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Perform single-point crossover."""
        if rng is None:
            rng = np.random.default_rng()

        return g1.crossover(g2, "single_point", rng)


class UniformCrossover(CrossoverOp):
    """Uniform crossover: each gene is randomly chosen from either parent."""

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Perform uniform crossover."""
        if rng is None:
            rng = np.random.default_rng()

        return g1.crossover(g2, "uniform", rng)


class LayerWiseCrossover(CrossoverOp):
    """Layer-wise crossover: swaps entire layers between parents."""

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Perform layer-wise crossover."""
        if rng is None:
            rng = np.random.default_rng()

        return g1.crossover(g2, "layer_wise", rng)
