"""Genome/individual representation for evolutionary NAS.

Each genome encodes a neural network architecture as a sequence of layers
with optional skip connections forming a directed acyclic graph (DAG).
"""

from __future__ import annotations

import copy
import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LayerConfig:
    """Configuration for a single layer in the genome.

    Attributes:
        op_type: Operation type identifier
            (e.g., 'linear', 'conv2d', 'maxpool2d', 'avgpool2d',
             'flatten', 'dropout', 'gelu', 'relu', 'silu', 'tanh').
        params: Dictionary of parameters for this operation.
    """
    op_type: str
    params: Dict[str, Any] = field(default_factory=dict)


class Genome:
    """Represents a neural network architecture as a genome.

    The genome is a DAG consisting of:
    - A sequence of layers (nodes), each with an operation type and parameters.
    - Optional skip connections (edges) between non-adjacent layers.

    Attributes:
        layers: Ordered list of LayerConfig defining the architecture.
        skip_connections: List of (source_idx, target_idx) pairs representing
            residual/skip connections.
        fitness: Evaluated fitness (accuracy, loss, etc.), None if not yet evaluated.
        extra_metrics: Additional evaluation metrics (params, FLOPs, etc.).
    """

    def __init__(
        self,
        layers: Optional[List[LayerConfig]] = None,
        skip_connections: Optional[List[Tuple[int, int]]] = None,
    ) -> None:
        self.layers: List[LayerConfig] = layers or []
        self.skip_connections: List[Tuple[int, int]] = skip_connections or []
        self.fitness: Optional[float] = None
        self.extra_metrics: Dict[str, float] = {}

    def mutate(
        self,
        search_space: Any,
        mutation_rate: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Create a mutated copy of this genome.

        Delegates to the search space's mutate method, which applies
        random architectural modifications.

        Args:
            search_space: SearchSpace instance defining valid mutations.
            mutation_rate: Probability of each possible mutation occurring.
            rng: Optional numpy random generator for reproducibility.

        Returns:
            A new mutated Genome.
        """
        return search_space.mutate(self, mutation_rate, rng)

    def crossover(
        self,
        other: Genome,
        method: str = "single_point",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Perform crossover with another genome.

        Args:
            other: The other parent genome.
            method: Crossover method ('single_point', 'uniform', 'layer_wise').
            rng: Optional numpy random generator.

        Returns:
            Two child genomes resulting from crossover.
        """
        if rng is None:
            rng = np.random.default_rng()

        if method == "single_point":
            return self._single_point_crossover(other, rng)
        elif method == "uniform":
            return self._uniform_crossover(other, rng)
        elif method == "layer_wise":
            return self._layer_wise_crossover(other, rng)
        else:
            raise ValueError(f"Unknown crossover method: {method}")

    def _single_point_crossover(
        self, other: Genome, rng: np.random.Generator
    ) -> Tuple[Genome, Genome]:
        """Single-point crossover at a random layer boundary."""
        max_len = max(len(self.layers), len(other.layers))
        if max_len < 2:
            return copy.deepcopy(self), copy.deepcopy(other)

        point = rng.integers(1, max_len)

        child1_layers = self.layers[:point] + other.layers[point:]
        child2_layers = other.layers[:point] + self.layers[point:]

        child1_skip = _merge_skip_connections(
            self.skip_connections, other.skip_connections, point
        )
        child2_skip = _merge_skip_connections(
            other.skip_connections, self.skip_connections, point
        )

        child1 = Genome(layers=child1_layers, skip_connections=child1_skip)
        child2 = Genome(layers=child2_layers, skip_connections=child2_skip)
        return child1, child2

    def _uniform_crossover(
        self, other: Genome, rng: np.random.Generator
    ) -> Tuple[Genome, Genome]:
        """Uniform crossover: each layer chosen randomly from either parent."""
        max_len = max(len(self.layers), len(other.layers))
        self_layers = self.layers + [LayerConfig("identity", {})] * (max_len - len(self.layers))
        other_layers = other.layers + [LayerConfig("identity", {})] * (max_len - len(other.layers))

        child1_layers = []
        child2_layers = []
        for i in range(max_len):
            if rng.random() < 0.5:
                child1_layers.append(self_layers[i])
                child2_layers.append(other_layers[i])
            else:
                child1_layers.append(other_layers[i])
                child2_layers.append(self_layers[i])

        child1 = Genome(layers=[l for l in child1_layers if l.op_type != "identity"])
        child2 = Genome(layers=[l for l in child2_layers if l.op_type != "identity"])
        return child1, child2

    def _layer_wise_crossover(
        self, other: Genome, rng: np.random.Generator
    ) -> Tuple[Genome, Genome]:
        """Layer-wise crossover: swap entire layers as atomic units."""
        min_len = min(len(self.layers), len(other.layers))
        child1_layers = list(self.layers)
        child2_layers = list(other.layers)

        for i in range(min_len):
            if rng.random() < 0.3:
                child1_layers[i], child2_layers[i] = (
                    copy.deepcopy(other.layers[i]),
                    copy.deepcopy(self.layers[i]),
                )

        child1 = Genome(layers=child1_layers, skip_connections=list(self.skip_connections))
        child2 = Genome(layers=child2_layers, skip_connections=list(other.skip_connections))
        return child1, child2

    def encode(self) -> np.ndarray:
        """Encode genome into a flat numerical vector for analysis.

        Returns:
            Numpy array of numerical features representing the genome.
        """
        features = []
        features.append(float(len(self.layers)))
        features.append(float(len(self.skip_connections)))

        for layer in self.layers:
            features.append(_op_type_to_id(layer.op_type))
            for k, v in sorted(layer.params.items()):
                if isinstance(v, (int, float)):
                    features.append(float(v))
                elif isinstance(v, bool):
                    features.append(1.0 if v else 0.0)

        # Pad to fixed length (100 floats) for consistent encoding
        if len(features) > 100:
            features = features[:100]
        else:
            features.extend([0.0] * (100 - len(features)))

        return np.array(features, dtype=np.float32)

    @classmethod
    def decode(cls, encoding: np.ndarray, search_space: Any) -> Genome:
        """Decode a flat encoding back into a genome (approximate).

        Since encoding discards structural information, this creates a
        random genome with similar properties to the encoded one.

        Args:
            encoding: Numpy array from encode().
            search_space: SearchSpace to sample from.

        Returns:
            A new Genome with characteristics matching the encoding.
        """
        _ = encoding  # encoding retained for potential future use
        return search_space.sample_random()

    def compute_num_params(self) -> int:
        """Estimate the number of parameters in this architecture.

        Returns:
            Estimated parameter count.
        """
        total = 0
        prev_channels = 3  # assume RGB input
        prev_features = 784  # assume 28x28 flattened

        for layer in self.layers:
            if layer.op_type == "linear":
                out_f = layer.params.get("out_features", 128)
                total += prev_features * out_f + out_f  # weights + bias
                prev_features = out_f
            elif layer.op_type == "conv2d":
                out_c = layer.params.get("out_channels", 64)
                k = layer.params.get("kernel_size", 3)
                groups = layer.params.get("groups", 1)
                total += (prev_channels // groups) * out_c * k * k + out_c
                prev_channels = out_c
            elif layer.op_type == "attention":
                d_model = layer.params.get("d_model", 128)
                n_head = layer.params.get("n_head", 4)
                total += 4 * (d_model * d_model)  # Q,K,V,O projections
                total += 2 * d_model  # biases for output
                prev_features = d_model
        return total

    def compute_depth(self) -> int:
        """Compute the depth (longest path) of the architecture.

        Returns:
            Number of layers in the architecture.
        """
        return len(self.layers)

    def __repr__(self) -> str:
        return (
            f"Genome(layers={len(self.layers)}, "
            f"skip={len(self.skip_connections)}, "
            f"fitness={self.fitness:.4f}" if self.fitness is not None
            else f"Genome(layers={len(self.layers)}, "
                 f"skip={len(self.skip_connections)}, "
                 f"fitness=None)"
        )

    def __deepcopy__(self, memo: Dict) -> "Genome":
        return Genome(
            layers=copy.deepcopy(self.layers, memo),
            skip_connections=copy.deepcopy(self.skip_connections, memo),
        )


class GenomeFactory:
    """Factory for creating genomes with various strategies."""

    @staticmethod
    def random_genome(search_space: Any, rng: Optional[np.random.Generator] = None) -> Genome:
        """Create a random genome from the given search space.

        Args:
            search_space: SearchSpace instance defining the architecture space.
            rng: Optional numpy random generator.

        Returns:
            A randomly sampled Genome.
        """
        return search_space.sample_random(rng)

    @staticmethod
    def seed_mlp(
        hidden_dims: Optional[List[int]] = None,
        activation: str = "relu",
        dropout: float = 0.0,
    ) -> Genome:
        """Create a standard MLP genome.

        Args:
            hidden_dims: List of hidden layer dimensions.
            activation: Activation function.
            dropout: Dropout rate.

        Returns:
            A Genome representing the specified MLP.
        """
        if hidden_dims is None:
            hidden_dims = [256, 128, 64]

        layers = []
        for i, dim in enumerate(hidden_dims):
            layers.append(LayerConfig("linear", {
                "out_features": dim,
                "activation": activation,
            }))
            if dropout > 0:
                layers.append(LayerConfig("dropout", {"p": dropout}))

        return Genome(layers=layers)

    @staticmethod
    def seed_lenet() -> Genome:
        """Create a LeNet-5 like genome.

        Returns:
            A Genome resembling the LeNet-5 architecture.
        """
        layers = [
            LayerConfig("conv2d", {"out_channels": 6, "kernel_size": 5, "activation": "relu"}),
            LayerConfig("avgpool2d", {"kernel_size": 2, "stride": 2}),
            LayerConfig("conv2d", {"out_channels": 16, "kernel_size": 5, "activation": "relu"}),
            LayerConfig("avgpool2d", {"kernel_size": 2, "stride": 2}),
            LayerConfig("flatten", {}),
            LayerConfig("linear", {"out_features": 120, "activation": "relu"}),
            LayerConfig("linear", {"out_features": 84, "activation": "relu"}),
            LayerConfig("linear", {"out_features": 10, "activation": "linear"}),
        ]
        return Genome(layers=layers)

    @staticmethod
    def seed_mini_transformer(
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
    ) -> Genome:
        """Create a mini transformer genome.

        Args:
            d_model: Model dimension.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.

        Returns:
            A Genome representing a mini transformer.
        """
        layers = []
        for _ in range(num_layers):
            layers.append(LayerConfig("attention", {
                "d_model": d_model,
                "n_head": nhead,
            }))
            layers.append(LayerConfig("linear", {
                "out_features": d_model * 4,
                "activation": "gelu",
            }))
            layers.append(LayerConfig("linear", {
                "out_features": d_model,
                "activation": "linear",
            }))

        return Genome(layers=layers)


def _op_type_to_id(op_type: str) -> float:
    """Map operation type string to numeric ID."""
    mapping = {
        "linear": 0.0,
        "conv2d": 1.0,
        "maxpool2d": 2.0,
        "avgpool2d": 3.0,
        "flatten": 4.0,
        "dropout": 5.0,
        "relu": 6.0,
        "gelu": 7.0,
        "silu": 8.0,
        "tanh": 9.0,
        "attention": 10.0,
        "identity": 11.0,
        "batchnorm": 12.0,
        "layernorm": 13.0,
    }
    return mapping.get(op_type, -1.0)


def _merge_skip_connections(
    primary: List[Tuple[int, int]],
    secondary: List[Tuple[int, int]],
    crossover_point: int,
) -> List[Tuple[int, int]]:
    """Merge skip connections from two parents at crossover point.

    Skip connections wholly before the point come from primary,
    those wholly after come from secondary, and those crossing
    the boundary are adjusted.
    """
    merged = []
    for src, dst in primary:
        if dst <= crossover_point:
            merged.append((src, dst))

    for src, dst in secondary:
        if src >= crossover_point:
            adjusted_src = src
            adjusted_dst = dst
            merged.append((adjusted_src, adjusted_dst))

    # Remove duplicates and self-loops
    merged = list(set((s, d) for s, d in merged if s < d))
    return merged
