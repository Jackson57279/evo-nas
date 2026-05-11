"""Architecture diagram visualization - renders genome as a network diagram."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from evo_nas.core.genome import Genome

logger = logging.getLogger(__name__)

# Color scheme for different operation types
_OP_COLORS: Dict[str, str] = {
    "linear": "#4ECDC4",
    "conv2d": "#FF6B6B",
    "maxpool2d": "#45B7D1",
    "avgpool2d": "#96CEB4",
    "flatten": "#FFEAA7",
    "dropout": "#DDA0DD",
    "attention": "#FF8C00",
    "layernorm": "#98D8C8",
    "batchnorm": "#98D8C8",
    "relu": "#F7DC6F",
    "gelu": "#BB8FCE",
    "silu": "#85C1E9",
    "tanh": "#F0B27A",
    "identity": "#BDC3C7",
}

_OP_SYMBOLS: Dict[str, str] = {
    "linear": "Dense",
    "conv2d": "Conv",
    "maxpool2d": "MaxPool",
    "avgpool2d": "AvgPool",
    "flatten": "Flatten",
    "dropout": "Drop",
    "attention": "Attn",
    "layernorm": "LN",
    "batchnorm": "BN",
    "relu": "ReLU",
    "gelu": "GELU",
    "silu": "SiLU",
    "tanh": "Tanh",
    "identity": "ID",
}


def plot_architecture(
    genome: Genome,
    title: str = "Architecture Diagram",
    save_path: Optional[str] = None,
    show: bool = False,
    figsize: Tuple[int, int] = (12, 6),
) -> Any:
    """Render a genome as a network diagram.

    Creates a directed graph showing the sequence of layers,
    their operation types, parameters, and skip connections.

    Args:
        genome: The genome to visualize.
        title: Plot title.
        save_path: Optional path to save the figure.
        show: Whether to display the plot.
        figsize: Figure dimensions (width, height).

    Returns:
        matplotlib figure and axis handles.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if not genome.layers:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "Empty genome (no layers)", ha="center", va="center",
                transform=ax.transAxes, fontsize=14)
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        return fig, ax

    n_layers = len(genome.layers)
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Layout: layers arranged vertically with labels
    y_positions = np.linspace(0.85, 0.15, n_layers)
    x_center = 0.5
    box_width = 0.35
    box_height = 0.06

    # Draw input
    ax.text(x_center, 0.93, "Input", ha="center", va="center", fontsize=10,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

    # Draw each layer
    layer_centers = []
    for i, (layer, y) in enumerate(zip(genome.layers, y_positions)):
        layer_centers.append((x_center, y))

        # Determine color and label
        op_type = layer.op_type
        color = _OP_COLORS.get(op_type, "#95A5A6")
        symbol = _OP_SYMBOLS.get(op_type, op_type[:4])

        # Build parameter string
        param_str = _format_params(layer.params)

        # Draw box
        rect = mpatches.FancyBboxPatch(
            (x_center - box_width / 2, y - box_height / 2),
            box_width, box_height,
            boxstyle="round,pad=0.05",
            facecolor=color, edgecolor="black", linewidth=1.5,
            alpha=0.8,
        )
        ax.add_patch(rect)

        # Label
        label = f"{symbol}\\n{param_str}" if param_str else symbol
        ax.text(x_center, y, label, ha="center", va="center", fontsize=8,
                fontweight="bold", color="black")

        # Draw arrow from previous layer
        if i > 0:
            prev_x, prev_y = layer_centers[i - 1]
            ax.annotate(
                "", xy=(x_center, y + box_height / 2),
                xytext=(prev_x, prev_y - box_height / 2),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.5),
            )

    # Draw skip connections
    if genome.skip_connections:
        for src, dst in genome.skip_connections:
            if src < len(layer_centers) and dst < len(layer_centers):
                src_x, src_y = layer_centers[src]
                dst_x, dst_y = layer_centers[dst]
                # Curve to the right side
                offset = 0.15
                ax.annotate(
                    "", xy=(dst_x + offset, dst_y),
                    xytext=(src_x + offset, src_y),
                    arrowprops=dict(
                        arrowstyle="->", color="red", lw=1.5,
                        connectionstyle="arc3,rad=0.3",
                        linestyle="dashed",
                    ),
                )

    # Draw output
    ax.text(x_center, 0.07, "Output", ha="center", va="center", fontsize=10,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray"))

    # Legend
    used_ops = set(l.op_type for l in genome.layers)
    legend_patches = []
    for op in sorted(used_ops):
        color = _OP_COLORS.get(op, "#95A5A6")
        symbol = _OP_SYMBOLS.get(op, op[:4])
        legend_patches.append(mpatches.Patch(color=color, label=symbol))

    if genome.skip_connections:
        legend_patches.append(
            mpatches.Patch(color="red", alpha=0.5, label="Skip Connection")
        )

    if legend_patches:
        ax.legend(handles=legend_patches, loc="upper right", fontsize=8,
                  framealpha=0.9)

    # Stats
    n_params = genome.compute_num_params()
    info_text = (
        f"Layers: {n_layers} | "
        f"Params: {_format_number(n_params)} | "
        f"Skips: {len(genome.skip_connections)}"
    )
    if genome.fitness is not None:
        info_text += f" | Fitness: {genome.fitness:.4f}"
    ax.text(0.5, 0.01, info_text, ha="center", va="bottom", fontsize=9,
            fontstyle="italic", color="gray")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Saved architecture diagram to {save_path}")

    if show:
        plt.show()
    else:
        plt.close()

    return fig, ax


def _format_params(params: Dict[str, Any]) -> str:
    """Format layer parameters into a compact string."""
    parts = []
    for k, v in params.items():
        if k == "activation":
            continue  # Skip activation (shown in symbol)
        if isinstance(v, float) and v == int(v):
            v_str = str(int(v))
        elif isinstance(v, float):
            v_str = f"{v:.2f}"
        else:
            v_str = str(v)
        parts.append(f"{k}={v_str}")
    return " ".join(parts[:3])  # Limit to 3 params


def _format_number(n: int) -> str:
    """Format large numbers with K/M suffix."""
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    elif n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)
