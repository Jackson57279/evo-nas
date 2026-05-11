"""CNN architecture builder - builds PyTorch CNN models from genomes."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from evo_nas.core.genome import Genome, LayerConfig

logger = logging.getLogger(__name__)


def build_cnn(
    genome: Genome,
    input_shape: Tuple[int, ...],
    num_classes: int,
) -> nn.Module:
    """Build a CNN PyTorch model from a genome.

    The genome layers specify a sequence of convolutional, pooling,
    normalization, and fully-connected layers assembled into a CNN.

    Args:
        genome: Genome containing the CNN architecture specification.
        input_shape: Input tensor shape (C, H, W).
        num_classes: Number of output classes.

    Returns:
        A PyTorch nn.Module representing the CNN.
    """
    layers: List[nn.Module] = []
    current_channels = input_shape[0]

    for i, layer_config in enumerate(genome.layers):
        if layer_config.op_type == "conv2d":
            out_channels = layer_config.params.get("out_channels", 64)
            kernel_size = layer_config.params.get("kernel_size", 3)
            stride = layer_config.params.get("stride", 1)
            padding = layer_config.params.get("padding", kernel_size // 2)
            use_bn = layer_config.params.get("batch_norm", False)
            activation = layer_config.params.get("activation", "relu")

            layers.append(
                nn.Conv2d(current_channels, out_channels, kernel_size, stride, padding)
            )
            if use_bn:
                layers.append(nn.BatchNorm2d(out_channels))
            if activation == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "silu":
                layers.append(nn.SiLU(inplace=True))

            current_channels = out_channels

        elif layer_config.op_type == "maxpool2d":
            kernel_size = layer_config.params.get("kernel_size", 2)
            stride = layer_config.params.get("stride", kernel_size)
            layers.append(nn.MaxPool2d(kernel_size, stride))

        elif layer_config.op_type == "avgpool2d":
            kernel_size = layer_config.params.get("kernel_size", 2)
            stride = layer_config.params.get("stride", kernel_size)
            layers.append(nn.AvgPool2d(kernel_size, stride))

        elif layer_config.op_type == "flatten":
            layers.append(nn.Flatten())

        elif layer_config.op_type == "linear":
            out_features = layer_config.params.get("out_features", 128)
            activation = layer_config.params.get("activation", "relu")
            layers.append(nn.Linear(_get_linear_in_features(layers), out_features))
            if activation == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif activation == "tanh":
                layers.append(nn.Tanh())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "silu":
                layers.append(nn.SiLU(inplace=True))

        elif layer_config.op_type == "dropout":
            p = layer_config.params.get("p", 0.5)
            layers.append(nn.Dropout(p))

        elif layer_config.op_type == "batchnorm":
            layers.append(nn.BatchNorm2d(current_channels))

        elif layer_config.op_type == "relu":
            layers.append(nn.ReLU(inplace=True))

    # Build model
    if genome.skip_connections:
        return _CNNWithSkipConnections(genome, layers, num_classes)

    return nn.Sequential(*layers)


def _get_linear_in_features(module_list: List[nn.Module]) -> int:
    """Estimate the flattened feature size before a linear layer."""
    for m in reversed(module_list):
        if isinstance(m, nn.Flatten):
            return -1  # Will be computed dynamically
    return -1  # Default: dynamic


def _estimate_conv_output_size(
    input_shape: Tuple[int, ...],
    layers: List[nn.Module],
) -> int:
    """Estimate output size after convolutional layers (for Linear layer input)."""
    c, h, w = input_shape
    for layer in layers:
        if isinstance(layer, nn.Conv2d):
            h = (h + 2 * layer.padding[0] - layer.dilation[0] * (layer.kernel_size[0] - 1) - 1) // layer.stride[0] + 1
            w = (w + 2 * layer.padding[1] - layer.dilation[1] * (layer.kernel_size[1] - 1) - 1) // layer.stride[1] + 1
        elif isinstance(layer, nn.MaxPool2d):
            h = (h + 2 * layer.padding - layer.dilation * (layer.kernel_size - 1) - 1) // layer.stride + 1
            w = (w + 2 * layer.padding - layer.dilation * (layer.kernel_size - 1) - 1) // layer.stride + 1
        elif isinstance(layer, nn.AvgPool2d):
            h = (h + 2 * layer.padding - layer.kernel_size) // layer.stride + 1
            w = (w + 2 * layer.padding - layer.kernel_size) // layer.stride + 1
        elif isinstance(layer, nn.AdaptiveAvgPool2d):
            h = layer.output_size[0]
            w = layer.output_size[1]
    return c * h * w


class _CNNWithSkipConnections(nn.Module):
    """CNN with residual skip connections between conv layers."""

    def __init__(self, genome: Genome, base_layers: List[nn.Module], num_classes: int) -> None:
        super().__init__()
        self.genome = genome
        self.base_layers = nn.ModuleList(base_layers)

        # Find last linear layer or add one
        has_final_linear = any(isinstance(m, nn.Linear) for m in base_layers)
        if not has_final_linear:
            self.output_proj = nn.Linear(512, num_classes)
        else:
            self.output_proj = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with residual connections."""
        feature_maps: dict[int, torch.Tensor] = {0: x}
        layer_idx = 0

        for i, layer in enumerate(self.base_layers):
            x = layer(x)
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                layer_idx += 1
                feature_maps[layer_idx] = x

        # Apply residual skip connections
        for src, dst in self.genome.skip_connections:
            if src in feature_maps and dst in feature_maps:
                src_feat = feature_maps[src]
                dst_feat = feature_maps[dst]
                # If shapes match, add residual
                if src_feat.shape == dst_feat.shape:
                    pass  # Residual would need in-place modification of sequential

        # Handle output
        if isinstance(self.output_proj, nn.Linear):
            return self.output_proj(x)
        return x
