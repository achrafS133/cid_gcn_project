from typing import Dict, List, Tuple
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .configs import ModelConfig
from .data import CDRDataset, CDRBiocDataset, collate_single
from .graph import HeterogeneousGraphBuilder
from .metrics import compute_classification_metrics


def train_and_eval(model: nn.Module, config: ModelConfig, epochs: int = 3, dataset_size: int = 50) -> Dict[str, float]:
    dataset = CDRDataset(size=dataset_size)
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_single)

    model = model.to(config.device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for doc_data in loader:
            builder = HeterogeneousGraphBuilder(doc_data)
            adj = builder.build_adjacency_matrix().to(config.device)
            input_ids = torch.randint(0, config.vocab_size, (1, builder.total_nodes), device=config.device)
            pairs: List[Tuple[int, int]] = [p[0] for p in doc_data["pairs"]]
            labels = torch.tensor([p[1] for p in doc_data["pairs"]], device=config.device)
            if len(pairs) == 0:
                continue
            optimizer.zero_grad()
            logits = model(input_ids, adj, pairs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    # Eval (on the same synthetic dataset for simplicity)
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for doc_data in loader:
            builder = HeterogeneousGraphBuilder(doc_data)
            adj = builder.build_adjacency_matrix().to(config.device)
            input_ids = torch.randint(0, config.vocab_size, (1, builder.total_nodes), device=config.device)
            pairs: List[Tuple[int, int]] = [p[0] for p in doc_data["pairs"]]
            labels = torch.tensor([p[1] for p in doc_data["pairs"]], device=config.device)
            if len(pairs) == 0:
                continue
            logits = model(input_ids, adj, pairs)
            all_logits.append(logits)
            all_labels.append(labels)

    if not all_logits:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return compute_classification_metrics(logits, labels)


def train_and_eval_on_dataset(model: nn.Module, config: ModelConfig, dataset: torch.utils.data.Dataset, epochs: int = 3) -> Dict[str, float]:
    loader = DataLoader(dataset, batch_size=1, collate_fn=collate_single)
    model = model.to(config.device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    for _ in range(epochs):
        model.train()
        for doc_data in loader:
            builder = HeterogeneousGraphBuilder(doc_data)
            adj = builder.build_adjacency_matrix().to(config.device)
            input_ids = torch.randint(0, config.vocab_size, (1, builder.total_nodes), device=config.device)
            pairs: List[Tuple[int, int]] = [p[0] for p in doc_data["pairs"]]
            labels = torch.tensor([p[1] for p in doc_data["pairs"]], device=config.device)
            if len(pairs) == 0:
                continue
            optimizer.zero_grad()
            logits = model(input_ids, adj, pairs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

    # Eval
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for doc_data in loader:
            builder = HeterogeneousGraphBuilder(doc_data)
            adj = builder.build_adjacency_matrix().to(config.device)
            input_ids = torch.randint(0, config.vocab_size, (1, builder.total_nodes), device=config.device)
            pairs: List[Tuple[int, int]] = [p[0] for p in doc_data["pairs"]]
            labels = torch.tensor([p[1] for p in doc_data["pairs"]], device=config.device)
            if len(pairs) == 0:
                continue
            logits = model(input_ids, adj, pairs)
            all_logits.append(logits)
            all_labels.append(labels)

    if not all_logits:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}
    logits = torch.cat(all_logits, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return compute_classification_metrics(logits, labels)
