from typing import List, Tuple
import torch
import torch.nn as nn

from .configs import ModelConfig
from .layers import GatedGCNLayer, PlainGCNLayer


class _BaseCIDGCN(nn.Module):
    """Shared parts across CID-GCN variants."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.embed_dim)
        self.bilstm = nn.LSTM(
            input_size=config.embed_dim,
            hidden_size=config.hidden_dim // 2,
            bidirectional=True,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.classifier = nn.Bilinear(config.hidden_dim, config.hidden_dim, config.num_classes)

    def _encode_nodes(self, input_ids: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        embeds = self.embedding(input_ids)
        lstm_out, _ = self.bilstm(embeds)
        node_features = lstm_out.squeeze(0)
        if node_features.size(0) != adj.size(0):
            target_len = adj.size(0)
            current_len = node_features.size(0)
            if current_len < target_len:
                pad = torch.zeros(target_len - current_len, node_features.size(1), device=node_features.device)
                node_features = torch.cat([node_features, pad], dim=0)
            else:
                node_features = node_features[:target_len]
        return node_features

    def _classify_pairs(self, node_features: torch.Tensor, entity_pairs: List[Tuple[int, int]]) -> torch.Tensor:
        logits_list = []
        for chem_idx, dis_idx in entity_pairs:
            h_chem = node_features[chem_idx].unsqueeze(0)
            h_dis = node_features[dis_idx].unsqueeze(0)
            logits = self.classifier(h_chem, h_dis)
            logits_list.append(logits)
        if not logits_list:
            return torch.tensor([], device=self.config.device)
        return torch.cat(logits_list, dim=0)


class CIDGCN(_BaseCIDGCN):
    """Gated GCN stack (proposed)."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.gcn_layers = nn.ModuleList(
            [GatedGCNLayer(config.hidden_dim, config.hidden_dim) for _ in range(config.num_gcn_layers)]
        )

    def forward(self, input_ids: torch.Tensor, adj: torch.Tensor, entity_pairs: List[Tuple[int, int]]):
        h = self._encode_nodes(input_ids, adj)
        for layer in self.gcn_layers:
            h = layer(h, adj)
            h = self.dropout(h)
        return self._classify_pairs(h, entity_pairs)


class CIDGCNPlain(_BaseCIDGCN):
    """Plain GCN stack without gating (baseline)."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.gcn_layers = nn.ModuleList(
            [PlainGCNLayer(config.hidden_dim, config.hidden_dim) for _ in range(config.num_gcn_layers)]
        )

    def forward(self, input_ids: torch.Tensor, adj: torch.Tensor, entity_pairs: List[Tuple[int, int]]):
        h = self._encode_nodes(input_ids, adj)
        for layer in self.gcn_layers:
            h = layer(h, adj)
            h = self.dropout(h)
        return self._classify_pairs(h, entity_pairs)


class CIDGCNResidual(_BaseCIDGCN):
    """GCN stack with residual connections."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.gcn_layers = nn.ModuleList(
            [PlainGCNLayer(config.hidden_dim, config.hidden_dim) for _ in range(config.num_gcn_layers)]
        )

    def forward(self, input_ids: torch.Tensor, adj: torch.Tensor, entity_pairs: List[Tuple[int, int]]):
        h = self._encode_nodes(input_ids, adj)
        for layer in self.gcn_layers:
            h_next = layer(h, adj)
            h = self.dropout(h_next + h)  # residual
        return self._classify_pairs(h, entity_pairs)


class CIDGCNDense(_BaseCIDGCN):
    """GCN stack with dense concatenation and projection."""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.layers = nn.ModuleList(
            [PlainGCNLayer(config.hidden_dim, config.hidden_dim) for _ in range(config.num_gcn_layers)]
        )
        self.proj = nn.Linear(config.hidden_dim * (config.num_gcn_layers), config.hidden_dim)
        self.activation = nn.LeakyReLU()

    def forward(self, input_ids: torch.Tensor, adj: torch.Tensor, entity_pairs: List[Tuple[int, int]]):
        h = self._encode_nodes(input_ids, adj)
        outputs = []
        for layer in self.layers:
            h = layer(h, adj)
            outputs.append(h)
        h_cat = torch.cat(outputs, dim=1)
        h = self.activation(self.proj(h_cat))
        h = self.dropout(h)
        return self._classify_pairs(h, entity_pairs)
