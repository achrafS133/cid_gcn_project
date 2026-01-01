import json
from typing import Dict
from pathlib import Path
import sys

# Ensure src is on sys.path for imports
proj_root = Path(__file__).resolve().parent.parent
src_dir = proj_root / "src"
if str(src_dir) not in sys.path:
    sys.path.append(str(src_dir))

from cid_gcn.configs import ModelConfig
from cid_gcn.models import CIDGCN, CIDGCNPlain, CIDGCNResidual, CIDGCNDense
from cid_gcn.trainer import train_and_eval


def run_all() -> Dict[str, Dict[str, float]]:
    cfg = ModelConfig()
    results = {}
    models = {
        "CIDGCN_Gated": CIDGCN(cfg),
        "CIDGCN_Plain": CIDGCNPlain(cfg),
        "CIDGCN_Residual": CIDGCNResidual(cfg),
        "CIDGCN_Dense": CIDGCNDense(cfg),
    }

    for name, model in models.items():
        metrics = train_and_eval(model, cfg, epochs=3, dataset_size=50)
        results[name] = metrics
    return results


if __name__ == "__main__":
    res = run_all()
    print(json.dumps(res, indent=2))
