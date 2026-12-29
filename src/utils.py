import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int) -> None:
    """set random seeds for python, np, and pytorch"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str | Path) -> dict[str, Any]:
    """load experiment config from a yaml or json file"""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml

        return yaml.safe_load(text) or {}
    if path.suffix.lower() == ".json":
        return json.loads(text)
    raise ValueError(f"Unsupported config format: {path.suffix}")


def _target_tensors(model: nn.Module, prunable_only: bool) -> list[torch.Tensor]:
    if prunable_only:
        return [
            m.weight
            for m in model.modules()
            if isinstance(m, (nn.Conv2d, nn.Linear))
        ]
    return list(model.parameters())


def count_nonzero_weights(model: nn.Module, prunable_only: bool = True) -> int:
    """count non-zero weights"""
    return sum(int((t != 0).sum().item()) for t in _target_tensors(model, prunable_only))


def count_total_weights(model: nn.Module, prunable_only: bool = True) -> int:
    """count total weights matching count_nonzero_weights"""
    return sum(t.numel() for t in _target_tensors(model, prunable_only))