import json
from typing import Dict
from pathlib import Path
import sys

# Ensure src in path
proj_root = Path(__file__).resolve().parent.parent
src_dir = proj_root / "src"
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from cid_gcn.configs import ModelConfig
from cid_gcn.models import CIDGCN, CIDGCNPlain, CIDGCNResidual, CIDGCNDense
from cid_gcn.data import CDRBiocDataset
from cid_gcn.trainer import train_and_eval_on_dataset


def run_all(root_dir: str, split: str = "Training", max_docs: int | None = 30) -> Dict[str, Dict[str, float]]:
    cfg = ModelConfig()
    dataset = CDRBiocDataset(root_dir=root_dir, split=split)
    if max_docs is not None:
        # Subsample for speed
        dataset.data = dataset.data[:max_docs]

    results = {}
    models = {
        "CIDGCN_Gated": CIDGCN(cfg),
        "CIDGCN_Plain": CIDGCNPlain(cfg),
        "CIDGCN_Residual": CIDGCNResidual(cfg),
        "CIDGCNDense": CIDGCNDense(cfg),
    }

    for name, model in models.items():
        metrics = train_and_eval_on_dataset(model, cfg, dataset, epochs=2)
        results[name] = metrics
    return results


if __name__ == "__main__":
    # Default dataset root is workspace root containing 'CDR_Data'
    root = str(proj_root)
    res = run_all(root_dir=root, split="Training", max_docs=30)
    print(json.dumps(res, indent=2))
