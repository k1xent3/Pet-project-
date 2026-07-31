from __future__ import annotations

import torch
import torch.nn as nn


class SimpleGCNLayer(nn.Module):
    """Простейший GCN-слой: mean-агрегация соседей + линейная трансформация."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # edge_index shape: [2, E], неориентированные рёбра должны быть продублированы
        src, dst = edge_index
        deg = torch.bincount(dst, minlength=x.size(0)).clamp(min=1).float()
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src])
        agg = agg / deg.unsqueeze(-1)
        out = self.linear(agg)
        return torch.relu(out)


class SimpleGCN(nn.Module):
    """Две GCN-слоя для получения эмбеддингов узлов."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.gcn1 = SimpleGCNLayer(in_dim, hidden_dim)
        self.gcn2 = SimpleGCNLayer(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.gcn1(x, edge_index)
        h = self.gcn2(h, edge_index)
        return h
