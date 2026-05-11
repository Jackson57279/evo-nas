from evo_nas.architectures.mlp import build_mlp
from evo_nas.architectures.cnn import build_cnn
from evo_nas.architectures.transformer import build_transformer

__all__ = [
    "build_mlp",
    "build_cnn",
    "build_transformer",
]
