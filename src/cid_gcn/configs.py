from dataclasses import dataclass
import torch


@dataclass
class ModelConfig:
    """Configuration class for model hyperparameters."""
    vocab_size: int = 10000
    embed_dim: int = 300
    hidden_dim: int = 300
    num_gcn_layers: int = 4
    dropout: float = 0.5
    num_classes: int = 2
    learning_rate: float = 0.001
    batch_size: int = 1
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
