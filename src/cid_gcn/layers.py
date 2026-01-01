import torch
import torch.nn as nn


class GatedGCNLayer(nn.Module):
    """GCN layer with gating to mitigate over-smoothing."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim, bias=False)
        self.gate_weight_curr = nn.Linear(out_dim, out_dim, bias=True)
        self.gate_weight_prev = nn.Linear(in_dim, out_dim, bias=False)
        self.activation = nn.LeakyReLU()

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = self.weight(h)
        h_next = torch.mm(adj, support)
        h_next = self.activation(h_next)

        gate = torch.sigmoid(self.gate_weight_curr(h_next) + self.gate_weight_prev(h))
        return gate * h_next + (1.0 - gate) * h


class PlainGCNLayer(nn.Module):
    """Standard GCN layer without gating."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim, bias=False)
        self.activation = nn.LeakyReLU()

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        support = self.weight(h)
        h_next = torch.mm(adj, support)
        return self.activation(h_next)
