from typing import Dict, Any
import torch


class HeterogeneousGraphBuilder:
    """
    Constructs a document-level heterogeneous graph adjacency.
    Nodes: Mentions, Entities, Sentences.
    Edges: Mention-Mention (same sentence), Sentence-Sentence (fully connected),
           Mention-Sentence, Mention-Entity, Entity-Sentence.
    """

    def __init__(self, doc_data: Dict[str, Any]):
        self.doc = doc_data
        self.mentions = doc_data["mentions"]
        self.entities = doc_data["entities"]
        self.sentences = doc_data["sentences"]

        self.num_m = len(self.mentions)
        self.num_e = len(self.entities)
        self.num_s = len(self.sentences)
        self.total_nodes = self.num_m + self.num_e + self.num_s

        self.m_start = 0
        self.e_start = self.num_m
        self.s_start = self.num_m + self.num_e

    def build_adjacency_matrix(self) -> torch.Tensor:
        adj = torch.zeros((self.total_nodes, self.total_nodes))

        # Mention-to-Mention (same sentence)
        for i in range(self.num_m):
            for j in range(i + 1, self.num_m):
                if self.mentions[i]["sent_id"] == self.mentions[j]["sent_id"]:
                    adj[i, j] = adj[j, i] = 1

        # Sentence-to-Sentence (fully connected among sentence nodes)
        for i in range(self.num_s):
            for j in range(i + 1, self.num_s):
                idx_i = self.s_start + i
                idx_j = self.s_start + j
                adj[idx_i, idx_j] = adj[idx_j, idx_i] = 1

        # Mention-to-Sentence
        for i, m in enumerate(self.mentions):
            s_idx = self.s_start + m["sent_id"]
            adj[i, s_idx] = adj[s_idx, i] = 1

        # Mention-to-Entity
        for i, m in enumerate(self.mentions):
            e_idx = self.e_start + m["entity_idx"]
            adj[i, e_idx] = adj[e_idx, i] = 1

        # Entity-to-Sentence
        for m in self.mentions:
            e_idx = self.e_start + m["entity_idx"]
            s_idx = self.s_start + m["sent_id"]
            adj[e_idx, s_idx] = adj[s_idx, e_idx] = 1

        # Self-loops
        adj = adj + torch.eye(self.total_nodes)

        # Row-normalize
        rowsum = adj.sum(1, keepdim=True)
        rowsum[rowsum == 0] = 1
        adj = adj / rowsum

        return adj
