"""Architecture search space definitions.

Each SearchSpace defines the universe of valid architectures,
providing methods to sample, mutate, and crossover genomes within
the space constraints.
"""

from __future__ import annotations

import copy
import logging
from abc import ABC, abstractmethod
from typing import Any, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome, LayerConfig

logger = logging.getLogger(__name__)


class SearchSpace(ABC):
    """Abstract base class for architecture search spaces.

    Defines the interface for sampling, mutating, and validating
    genomes within a specific architectural search space.
    """

    @abstractmethod
    def sample_random(self, rng: Optional[np.random.Generator] = None) -> Genome:
        """Sample a random architecture from the search space.

        Args:
            rng: Optional numpy random generator.

        Returns:
            A randomly sampled genome.
        """
        ...

    @abstractmethod
    def mutate(
        self,
        genome: Genome,
        mutation_rate: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Apply random mutation to a genome within search space constraints.

        Args:
            genome: The genome to mutate.
            mutation_rate: Probability of each mutation operation.
            rng: Optional numpy random generator.

        Returns:
            A new mutated genome.
        """
        ...

    @abstractmethod
    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        method: str = "single_point",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Perform crossover between two genomes.

        Args:
            g1: First parent.
            g2: Second parent.
            method: Crossover method identifier.
            rng: Optional numpy random generator.

        Returns:
            Two child genomes.
        """
        ...

    @abstractmethod
    def validate(self, genome: Genome) -> bool:
        """Check if a genome is valid within this search space.

        Args:
            genome: The genome to validate.

        Returns:
            True if the genome is a valid architecture.
        """
        ...

    def _get_rng(self, rng: Optional[np.random.Generator] = None) -> np.random.Generator:
        return rng if rng is not None else np.random.default_rng()


class MLPSearchSpace(SearchSpace):
    """Search space for Multi-Layer Perceptron architectures.

    Configuration:
        min_layers: Minimum number of hidden layers (default: 1).
        max_layers: Maximum number of hidden layers (default: 5).
        min_units: Minimum units per layer (default: 16).
        max_units: Maximum units per layer (default: 512).
        activations: List of allowed activation functions.
        dropout_range: (min, max) for dropout probability.
    """

    def __init__(
        self,
        min_layers: int = 1,
        max_layers: int = 5,
        min_units: int = 16,
        max_units: int = 512,
        activations: Optional[List[str]] = None,
        dropout_range: Tuple[float, float] = (0.0, 0.5),
    ) -> None:
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.min_units = min_units
        self.max_units = max_units
        self.activations = activations or ["relu", "tanh", "gelu", "silu"]
        self.dropout_range = dropout_range
        self._valid_op_types = {"linear", "dropout"}

    def sample_random(self, rng: Optional[np.random.Generator] = None) -> Genome:
        """Sample a random MLP architecture."""
        rng = self._get_rng(rng)
        n_layers = rng.integers(self.min_layers, self.max_layers + 1)

        layers = []
        for _ in range(n_layers):
            out_features = int(2 ** rng.integers(
                int(np.log2(self.min_units)),
                int(np.log2(self.max_units)) + 1
            ))
            activation = rng.choice(self.activations)
            layers.append(LayerConfig("linear", {
                "out_features": out_features,
                "activation": activation,
            }))

            if rng.random() < 0.3:
                dropout_p = rng.uniform(*self.dropout_range)
                layers.append(LayerConfig("dropout", {"p": round(dropout_p, 2)}))

        return Genome(layers=layers)

    def mutate(
        self,
        genome: Genome,
        mutation_rate: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Mutate an MLP genome."""
        rng = self._get_rng(rng)
        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        # Mutation operations
        for i in range(len(new.layers)):
            if rng.random() > mutation_rate:
                continue

            layer = new.layers[i]
            if layer.op_type == "linear":
                # Change out_features
                if rng.random() < 0.4:
                    current = layer.params.get("out_features", 128)
                    factor = 2.0 if rng.random() < 0.5 else 0.5
                    new_val = int(max(self.min_units, min(self.max_units, current * factor)))
                    layer.params["out_features"] = new_val

                # Change activation
                if rng.random() < 0.3:
                    current = layer.params.get("activation", "relu")
                    choices = [a for a in self.activations if a != current]
                    if choices:
                        layer.params["activation"] = str(rng.choice(choices))

            elif layer.op_type == "dropout":
                if rng.random() < 0.5:
                    current = layer.params.get("p", 0.0)
                    new_p = rng.uniform(*self.dropout_range)
                    layer.params["p"] = round(float(current + (new_p - current) * 0.5), 2)

        # Add a new layer
        if rng.random() < mutation_rate * 0.5 and len(new.layers) < self.max_layers * 2:
            idx = rng.integers(0, len(new.layers) + 1)
            out_features = int(2 ** rng.integers(
                int(np.log2(self.min_units)),
                int(np.log2(self.max_units)) + 1
            ))
            activation = str(rng.choice(self.activations))
            new.layers.insert(idx, LayerConfig("linear", {
                "out_features": out_features,
                "activation": activation,
            }))

        # Remove a layer
        if rng.random() < mutation_rate * 0.3 and len(new.layers) > self.min_layers:
            linear_indices = [i for i, l in enumerate(new.layers) if l.op_type == "linear"]
            if linear_indices:
                idx = int(rng.choice(linear_indices))
                new.layers.pop(idx)
                # Also remove adjacent dropout if exists
                if idx < len(new.layers) and new.layers[idx].op_type == "dropout":
                    new.layers.pop(idx)
                elif idx > 0 and new.layers[idx - 1].op_type == "dropout":
                    new.layers.pop(idx - 1)

        # Add/remove skip connections
        if rng.random() < mutation_rate and len(new.layers) >= 3:
            if rng.random() < 0.5 and len(new.skip_connections) < 3:
                src = int(rng.integers(0, len(new.layers) - 1))
                dst = int(rng.integers(src + 1, len(new.layers)))
                if (src, dst) not in new.skip_connections:
                    new.skip_connections.append((src, dst))
            elif new.skip_connections:
                idx = int(rng.integers(0, len(new.skip_connections)))
                new.skip_connections.pop(idx)

        return new

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        method: str = "single_point",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Crossover two MLP genomes."""
        rng = self._get_rng(rng)
        return g1.crossover(g2, method, rng)

    def validate(self, genome: Genome) -> bool:
        """Validate MLP genome against search space constraints."""
        if not genome.layers:
            return False

        n_linear = sum(1 for l in genome.layers if l.op_type == "linear")
        if n_linear < self.min_layers or n_linear > self.max_layers:
            return False

        for layer in genome.layers:
            if layer.op_type not in self._valid_op_types:
                return False
            if layer.op_type == "linear":
                out_f = layer.params.get("out_features", 0)
                if out_f < self.min_units or out_f > self.max_units:
                    return False
                act = layer.params.get("activation", "")
                if act not in self.activations:
                    return False

        for src, dst in genome.skip_connections:
            if src >= dst or dst >= len(genome.layers):
                return False

        return True


class CNNSearchSpace(SearchSpace):
    """Search space for Convolutional Neural Network architectures.

    Configuration:
        min_conv_layers: Minimum conv layers (default: 2).
        max_conv_layers: Maximum conv layers (default: 8).
        min_filters: Minimum filters per conv layer (default: 16).
        max_filters: Maximum filters per conv layer (default: 256).
        kernel_sizes: Allowed kernel sizes (default: [3, 5, 7]).
        pool_options: Pooling types (default: ['max', 'avg', 'none']).
        allow_residual: Whether to allow residual connections.
    """

    def __init__(
        self,
        min_conv_layers: int = 2,
        max_conv_layers: int = 8,
        min_filters: int = 16,
        max_filters: int = 256,
        kernel_sizes: Optional[List[int]] = None,
        pool_options: Optional[List[str]] = None,
        allow_residual: bool = True,
    ) -> None:
        self.min_conv_layers = min_conv_layers
        self.max_conv_layers = max_conv_layers
        self.min_filters = min_filters
        self.max_filters = max_filters
        self.kernel_sizes = kernel_sizes or [3, 5, 7]
        self.pool_options = pool_options or ["max", "avg", "none"]
        self.allow_residual = allow_residual
        self._valid_op_types = {"conv2d", "maxpool2d", "avgpool2d", "flatten",
                                "linear", "dropout", "batchnorm", "relu"}

    def sample_random(self, rng: Optional[np.random.Generator] = None) -> Genome:
        """Sample a random CNN architecture."""
        rng = self._get_rng(rng)
        n_conv = rng.integers(self.min_conv_layers, self.max_conv_layers + 1)

        layers = []
        for i in range(n_conv):
            out_channels = int(2 ** rng.integers(
                int(np.log2(self.min_filters)),
                int(np.log2(self.max_filters)) + 1
            ))
            kernel_size = int(rng.choice(self.kernel_sizes))
            activation = "relu"
            use_bn = rng.random() < 0.5

            layers.append(LayerConfig("conv2d", {
                "out_channels": out_channels,
                "kernel_size": kernel_size,
                "stride": 1,
                "padding": kernel_size // 2,
                "activation": activation,
                "batch_norm": use_bn,
            }))

            # Pooling after some conv layers
            pool_type = rng.choice(self.pool_options)
            if pool_type == "max":
                layers.append(LayerConfig("maxpool2d", {"kernel_size": 2, "stride": 2}))
            elif pool_type == "avg":
                layers.append(LayerConfig("avgpool2d", {"kernel_size": 2, "stride": 2}))

        # Final layers
        layers.append(LayerConfig("flatten", {}))
        layers.append(LayerConfig("linear", {"out_features": 128, "activation": "relu"}))
        layers.append(LayerConfig("dropout", {"p": 0.3}))

        skip_connections = []
        if self.allow_residual and len(layers) >= 4 and rng.random() < 0.3:
            src = int(rng.integers(1, len(layers) - 2))
            dst = int(rng.integers(src + 1, len(layers) - 1))
            if layers[src].op_type == "conv2d" and layers[dst].op_type == "conv2d":
                skip_connections.append((src, dst))

        return Genome(layers=layers, skip_connections=skip_connections)

    def mutate(
        self,
        genome: Genome,
        mutation_rate: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Mutate a CNN genome."""
        rng = self._get_rng(rng)
        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        conv_indices = [i for i, l in enumerate(new.layers) if l.op_type == "conv2d"]

        for i in range(len(new.layers)):
            if rng.random() > mutation_rate:
                continue
            layer = new.layers[i]

            if layer.op_type == "conv2d":
                if rng.random() < 0.4:
                    current = layer.params.get("out_channels", 64)
                    factor = 2.0 if rng.random() < 0.5 else 0.5
                    new_val = int(max(self.min_filters, min(self.max_filters, current * factor)))
                    layer.params["out_channels"] = new_val

                if rng.random() < 0.3:
                    current_k = layer.params.get("kernel_size", 3)
                    choices = [k for k in self.kernel_sizes if k != current_k]
                    if choices:
                        new_k = int(rng.choice(choices))
                        layer.params["kernel_size"] = new_k
                        layer.params["padding"] = new_k // 2

                if rng.random() < 0.3:
                    layer.params["batch_norm"] = not layer.params.get("batch_norm", False)

            elif layer.op_type in ("maxpool2d", "avgpool2d"):
                if rng.random() < 0.5:
                    pool_opts = [p for p in self.pool_options if p != "none"]
                    current_type = "maxpool2d" if layer.op_type == "maxpool2d" else "avgpool2d"
                    new_type = "maxpool2d" if current_type == "avgpool2d" else "avgpool2d"
                    layer.op_type = new_type

        # Add a new conv layer
        if (rng.random() < mutation_rate * 0.4
                and len(conv_indices) < self.max_conv_layers):
            idx = int(rng.integers(0, len(new.layers)))
            out_channels = int(2 ** rng.integers(
                int(np.log2(self.min_filters)),
                int(np.log2(self.max_filters)) + 1
            ))
            kernel_size = int(rng.choice(self.kernel_sizes))
            new.layers.insert(idx, LayerConfig("conv2d", {
                "out_channels": out_channels,
                "kernel_size": kernel_size,
                "stride": 1,
                "padding": kernel_size // 2,
                "activation": "relu",
                "batch_norm": rng.random() < 0.5,
            }))

        # Remove a conv layer
        conv_indices = [i for i, l in enumerate(new.layers) if l.op_type == "conv2d"]
        if (rng.random() < mutation_rate * 0.3
                and len(conv_indices) > self.min_conv_layers):
            idx = int(rng.choice(conv_indices))
            new.layers.pop(idx)
            # Also remove adjacent pooling
            if idx < len(new.layers) and new.layers[idx].op_type in ("maxpool2d", "avgpool2d"):
                new.layers.pop(idx)

        # Skip connections
        if self.allow_residual and rng.random() < mutation_rate * 0.5:
            conv_indices = [i for i, l in enumerate(new.layers) if l.op_type == "conv2d"]
            if len(conv_indices) >= 2:
                if rng.random() < 0.5:
                    src = int(rng.choice(conv_indices[:-1]))
                    dst = int(rng.choice([c for c in conv_indices if c > src]))
                    if (src, dst) not in new.skip_connections:
                        new.skip_connections.append((src, dst))
                elif new.skip_connections:
                    idx = int(rng.integers(0, len(new.skip_connections)))
                    new.skip_connections.pop(idx)

        return new

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        method: str = "single_point",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Crossover two CNN genomes."""
        rng = self._get_rng(rng)
        return g1.crossover(g2, method, rng)

    def validate(self, genome: Genome) -> bool:
        """Validate CNN genome against search space constraints."""
        conv_count = sum(1 for l in genome.layers if l.op_type == "conv2d")
        if conv_count < self.min_conv_layers or conv_count > self.max_conv_layers:
            return False

        for layer in genome.layers:
            if layer.op_type not in self._valid_op_types:
                return False
            if layer.op_type == "conv2d":
                oc = layer.params.get("out_channels", 0)
                if oc < self.min_filters or oc > self.max_filters:
                    return False
                ks = layer.params.get("kernel_size", 0)
                if ks not in self.kernel_sizes:
                    return False

        for src, dst in genome.skip_connections:
            if src >= dst or dst >= len(genome.layers):
                return False
            if genome.layers[src].op_type != "conv2d" or genome.layers[dst].op_type != "conv2d":
                return False

        return True


class MicroTransformerSearchSpace(SearchSpace):
    """Search space for micro transformer architectures.

    Configuration:
        min_heads: Minimum attention heads (default: 2).
        max_heads: Maximum attention heads (default: 8).
        min_dims: Minimum model dimension (default: 64).
        max_dims: Maximum model dimension (default: 256).
        min_layers: Minimum transformer layers (default: 2).
        max_layers: Maximum transformer layers (default: 6).
        mlp_ratio_range: (min, max) for FFN expansion ratio.
    """

    def __init__(
        self,
        min_heads: int = 2,
        max_heads: int = 8,
        min_dims: int = 64,
        max_dims: int = 256,
        min_layers: int = 2,
        max_layers: int = 6,
        mlp_ratio_range: Tuple[float, float] = (1.0, 4.0),
    ) -> None:
        self.min_heads = min_heads
        self.max_heads = max_heads
        self.min_dims = min_dims
        self.max_dims = max_dims
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.mlp_ratio_range = mlp_ratio_range
        self._valid_op_types = {"attention", "linear", "layernorm", "dropout"}

    def sample_random(self, rng: Optional[np.random.Generator] = None) -> Genome:
        """Sample a random micro transformer architecture."""
        rng = self._get_rng(rng)

        d_model = int(2 ** rng.integers(
            int(np.log2(self.min_dims)),
            int(np.log2(self.max_dims)) + 1
        ))
        n_heads_options = [h for h in range(self.min_heads, self.max_heads + 1)
                          if d_model % h == 0]
        if not n_heads_options:
            n_heads_options = [self.min_heads]
        n_heads = int(rng.choice(n_heads_options))

        n_layers = rng.integers(self.min_layers, self.max_layers + 1)
        mlp_ratio = rng.uniform(*self.mlp_ratio_range)

        layers = []
        for _ in range(n_layers):
            layers.append(LayerConfig("attention", {
                "d_model": d_model,
                "n_head": n_heads,
            }))
            layers.append(LayerConfig("layernorm", {"normalized_shape": d_model}))
            layers.append(LayerConfig("linear", {
                "out_features": int(d_model * mlp_ratio),
                "activation": "gelu",
            }))
            layers.append(LayerConfig("linear", {
                "out_features": d_model,
                "activation": "linear",
            }))

        return Genome(layers=layers)

    def mutate(
        self,
        genome: Genome,
        mutation_rate: float = 0.3,
        rng: Optional[np.random.Generator] = None,
    ) -> Genome:
        """Mutate a transformer genome."""
        rng = self._get_rng(rng)
        new = copy.deepcopy(genome)
        new.fitness = None
        new.extra_metrics = {}

        # Find attention layers to determine d_model
        attn_layers = [(i, l) for i, l in enumerate(new.layers) if l.op_type == "attention"]

        for i in range(len(new.layers)):
            if rng.random() > mutation_rate:
                continue
            layer = new.layers[i]

            if layer.op_type == "attention":
                if rng.random() < 0.3:
                    current_d = layer.params.get("d_model", 128)
                    factor = 2.0 if rng.random() < 0.5 else 0.5
                    new_d = int(max(self.min_dims, min(self.max_dims, current_d * factor)))
                    layer.params["d_model"] = new_d

                    # Adjust heads to divide d_model
                    valid_heads = [h for h in range(self.min_heads, self.max_heads + 1)
                                  if new_d % h == 0]
                    if valid_heads:
                        layer.params["n_head"] = int(rng.choice(valid_heads))

                if rng.random() < 0.3:
                    current_h = layer.params.get("n_head", 4)
                    valid_heads = [
                        h for h in range(self.min_heads, self.max_heads + 1)
                        if layer.params.get("d_model", 128) % h == 0
                    ]
                    if valid_heads:
                        choices = [h for h in valid_heads if h != current_h]
                        if choices:
                            layer.params["n_head"] = int(rng.choice(choices))

            elif layer.op_type == "linear":
                if rng.random() < 0.3:
                    current = layer.params.get("out_features", 256)
                    factor = 2.0 if rng.random() < 0.5 else 0.5
                    new_val = int(max(16, min(1024, current * factor)))
                    layer.params["out_features"] = new_val

        # Add/remove entire transformer block
        if rng.random() < mutation_rate * 0.3 and attn_layers:
            if rng.random() < 0.5 and len(attn_layers) < self.max_layers:
                # Find where to insert new block (near existing attention layers)
                ref_idx = int(rng.choice([i for i, _ in attn_layers]))
                d_model = attn_layers[0][1].params.get("d_model", 128)
                n_head = attn_layers[0][1].params.get("n_head", 4)
                mlp_ratio = rng.uniform(*self.mlp_ratio_range)
                block = [
                    LayerConfig("attention", {"d_model": d_model, "n_head": n_head}),
                    LayerConfig("layernorm", {"normalized_shape": d_model}),
                    LayerConfig("linear", {"out_features": int(d_model * mlp_ratio),
                                          "activation": "gelu"}),
                    LayerConfig("linear", {"out_features": d_model, "activation": "linear"}),
                ]
                for j, bl in enumerate(block):
                    new.layers.insert(ref_idx + j + 1, bl)
            elif len(attn_layers) > self.min_layers:
                # Remove a random attention block (4 layers)
                idx = int(rng.integers(0, len(attn_layers)))
                layer_idx = attn_layers[idx][0]
                # Remove up to 4 layers starting from attention
                for _ in range(min(4, len(new.layers) - layer_idx)):
                    new.layers.pop(layer_idx)

        return new

    def crossover(
        self,
        g1: Genome,
        g2: Genome,
        method: str = "single_point",
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[Genome, Genome]:
        """Crossover two transformer genomes."""
        rng = self._get_rng(rng)
        return g1.crossover(g2, method, rng)

    def validate(self, genome: Genome) -> bool:
        """Validate transformer genome against search space constraints."""
        attn_count = sum(1 for l in genome.layers if l.op_type == "attention")
        if attn_count < self.min_layers or attn_count > self.max_layers:
            return False

        for layer in genome.layers:
            if layer.op_type not in self._valid_op_types:
                return False
            if layer.op_type == "attention":
                d = layer.params.get("d_model", 0)
                h = layer.params.get("n_head", 0)
                if d < self.min_dims or d > self.max_dims:
                    return False
                if h < self.min_heads or h > self.max_heads:
                    return False
                if d % h != 0:
                    return False

        for src, dst in genome.skip_connections:
            if src >= dst or dst >= len(genome.layers):
                return False

        return True
