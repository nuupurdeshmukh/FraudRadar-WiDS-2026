"""Week 2 Stub 1: Continuous-time TGN model interfaces for Config D (Vanilla TGN).

Keep heavy PyTorch Geometric imports lazy or optional inside implementations so
CPU contract tests can import this module cleanly.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class TGNConfig:
    """Hyperparameters for Config D (Vanilla Supervised TGN)."""

    memory_dim: int = 100
    time_dim: int = 100
    embedding_dim: int = 100
    num_neighbors: int = 10
    num_heads: int = 2
    dropout: float = 0.1
    batch_size: int = 200
    max_epochs: int = 25
    patience: int = 5
    lr: float = 1e-4
    seed: int = 42


def compute_base_rate_bias(pos_rate: float, eps: float = 1e-7) -> float:
    """Compute calibrated logit bias b0 = log(pi / (1 - pi)) for imbalanced BCE."""
    pi = min(max(float(pos_rate), eps), 1.0 - eps)
    return math.log(pi / (1.0 - pi))


def build_tgn_components(
    num_nodes: int,
    raw_msg_dim: int,
    config: TGNConfig | None = None,
    device: str = "cpu",
    pos_rate: float | None = None,
) -> dict[str, Any]:
    """Construct PyG TGNMemory, LastNeighborLoader, GraphAttentionEmbedding, and AnomalyHead.

    Expected return keys:
        - ``memory``: ``torch_geometric.nn.models.TGNMemory``
        - ``neighbor_loader``: ``torch_geometric.nn.models.tgn.LastNeighborLoader``
        - ``gnn``: ``TransformerConv`` embedding module using relative time encoding
        - ``head``: MLP anomaly classifier outputting raw logits ``(batch_size,)``
        - ``config``: resolved ``TGNConfig``

    If ``pos_rate`` is provided, initialize the final linear layer bias with
    ``compute_base_rate_bias(pos_rate)``.
    """
    raise NotImplementedError(
        "Implement build_tgn_components using PyG TGNMemory, LastNeighborLoader, "
        "TransformerConv, and an AnomalyHead MLP."
    )
