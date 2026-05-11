"""Mini Transformer architecture builder."""

from __future__ import annotations

import logging
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from evo_nas.core.genome import Genome, LayerConfig

logger = logging.getLogger(__name__)


def build_transformer(
    genome: Genome,
    vocab_size: int = 100,
    max_seq_len: int = 128,
    input_dim: int = 64,
    num_classes: int = 10,
) -> nn.Module:
    """Build a mini Transformer model from a genome.

    The genome specifies the transformer architecture through attention
    and linear layers. The model includes embedding, positional encoding,
    transformer blocks, and output head.

    Args:
        genome: Genome containing the transformer architecture.
        vocab_size: Vocabulary size (for embedding).
        max_seq_len: Maximum sequence length.
        input_dim: Input feature dimension (if not embedding-based).
        num_classes: Number of output classes.

    Returns:
        A PyTorch nn.Module representing the transformer.
    """
    # Extract model dimension from genome's attention layers
    d_model = None
    n_head = 4
    for layer in genome.layers:
        if layer.op_type == "attention":
            d_model = layer.params.get("d_model", 128)
            n_head = layer.params.get("n_head", 4)
            break

    if d_model is None:
        d_model = input_dim

    return _MiniTransformer(
        genome=genome,
        d_model=d_model,
        n_head=n_head,
        vocab_size=vocab_size,
        max_seq_len=max_seq_len,
        num_classes=num_classes,
    )


class _PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].size(1)])
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class _MultiHeadAttention(nn.Module):
    """Simple multi-head attention module."""

    def __init__(self, d_model: int, n_head: int) -> None:
        super().__init__()
        assert d_model % n_head == 0, f"d_model ({d_model}) must be divisible by n_head ({n_head})"
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.d_model = d_model

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        q = self.w_q(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(batch_size, seq_len, self.n_head, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return self.w_o(out)


class _TransformerBlock(nn.Module):
    """Single transformer block with attention and feed-forward."""

    def __init__(self, d_model: int, n_head: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attention = _MultiHeadAttention(d_model, n_head)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x


class _MiniTransformer(nn.Module):
    """Mini transformer model built from a genome."""

    def __init__(
        self,
        genome: Genome,
        d_model: int,
        n_head: int,
        vocab_size: int,
        max_seq_len: int,
        num_classes: int,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = _PositionalEncoding(d_model, max_seq_len)

        # Build transformer blocks from genome
        self.blocks = nn.ModuleList()
        current_d_model = d_model

        for layer_config in genome.layers:
            if layer_config.op_type == "attention":
                attn_d_model = layer_config.params.get("d_model", d_model)
                attn_n_head = layer_config.params.get("n_head", n_head)
                if attn_d_model != current_d_model:
                    # Projection layer to match dimensions
                    self.blocks.append(nn.Linear(current_d_model, attn_d_model))
                    current_d_model = attn_d_model
                self.blocks.append(
                    _MultiHeadAttention(current_d_model, attn_n_head)
                )

            elif layer_config.op_type == "layernorm":
                norm_shape = layer_config.params.get("normalized_shape", current_d_model)
                self.blocks.append(nn.LayerNorm(norm_shape))

            elif layer_config.op_type == "linear":
                out_features = layer_config.params.get("out_features", current_d_model * 4)
                activation = layer_config.params.get("activation", "gelu")
                self.blocks.append(nn.Linear(current_d_model, out_features))
                if activation == "gelu":
                    self.blocks.append(nn.GELU())
                elif activation == "relu":
                    self.blocks.append(nn.ReLU())
                current_d_model = out_features

            elif layer_config.op_type == "dropout":
                p = layer_config.params.get("p", 0.1)
                self.blocks.append(nn.Dropout(p))

        # Output head
        self.output_head = nn.Sequential(
            nn.LayerNorm(current_d_model),
            nn.Linear(current_d_model, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len) or (batch, features).

        Returns:
            Output tensor of shape (batch, num_classes).
        """
        if x.dim() == 2:
            # Token indices: embed
            x = self.embedding(x) * math.sqrt(self.d_model)
            x = self.pos_encoding(x)
        elif x.dim() == 3:
            # Already embedded: add position encoding
            x = self.pos_encoding(x)
        else:
            # Flattened features: project
            x = x.unsqueeze(1) if x.dim() == 2 else x

        for block in self.blocks:
            x = block(x)

        # Global pooling
        x = x.mean(dim=1)
        return self.output_head(x)
