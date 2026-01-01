from typing import List, Tuple, Dict, Any
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

from .cdr_parser import load_cdr_split


class CDRDataset(Dataset):
    """
    Synthetic dataset generator for quick experiments.
    Each document yields a heterogeneous graph definition and labeled entity pairs.
    """

    def __init__(self, size: int = 50, seed: int = 42):
        rng = np.random.RandomState(seed)
        self.data: List[Dict[str, Any]] = []
        for _ in range(size):
            num_mentions = rng.randint(5, 15)
            num_entities = rng.randint(2, 5)
            num_sents = rng.randint(3, 8)

            doc: Dict[str, Any] = {
                "mentions": [
                    {
                        "sent_id": int(rng.randint(0, num_sents)),
                        "entity_idx": int(rng.randint(0, num_entities)),
                    }
                    for _ in range(num_mentions)
                ],
                "entities": list(range(num_entities)),
                "sentences": list(range(num_sents)),
                "pairs": [],
            }

            # Generate random pairs and labels at entity level
            for _ in range(5):
                c = int(rng.randint(0, num_entities))
                d = int(rng.randint(0, num_entities))
                label = int(rng.randint(0, 2))
                c_node = num_mentions + c
                d_node = num_mentions + d
                doc["pairs"].append(((c_node, d_node), label))

            self.data.append(doc)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]


def collate_single(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Use batch_size=1 for variable-size graphs; just return the single doc."""
    return batch[0]


class CDRBiocDataset(Dataset):
    """Dataset backed by the real CDR BioC XML files."""

    def __init__(self, root_dir: str | Path, split: str = "Training"):
        root = Path(root_dir)
        self.data: List[Dict[str, Any]] = load_cdr_split(root, split)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.data[idx]
