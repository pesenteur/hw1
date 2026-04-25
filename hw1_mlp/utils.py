from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_checkpoint(
    path: Path,
    model_state: Dict[str, np.ndarray],
    metadata: Dict[str, Any],
) -> None:
    ensure_dir(path.parent)
    arrays = {name: value for name, value in model_state.items()}
    arrays["__metadata__"] = np.array(json.dumps(metadata))
    np.savez(path, **arrays)


def load_checkpoint(path: Path) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    checkpoint = np.load(path, allow_pickle=False)
    model_state: Dict[str, np.ndarray] = {}
    metadata: Dict[str, Any] = {}
    for key in checkpoint.files:
        if key == "__metadata__":
            metadata = json.loads(str(checkpoint[key]))
        else:
            model_state[key] = checkpoint[key]
    return model_state, metadata

