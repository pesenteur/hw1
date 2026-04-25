from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np
from PIL import Image


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class DatasetSplit:
    features: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return int(self.labels.shape[0])


def build_class_index(root: Path) -> Dict[str, int]:
    class_names = sorted([path.name for path in root.iterdir() if path.is_dir()])
    if not class_names:
        raise ValueError(f"No class folders found under {root}")
    return {class_name: idx for idx, class_name in enumerate(class_names)}


def collect_samples(root: Path) -> List[Tuple[Path, int]]:
    class_to_idx = build_class_index(root)
    samples: List[Tuple[Path, int]] = []
    for class_name, class_idx in class_to_idx.items():
        class_dir = root / class_name
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() in IMG_EXTENSIONS:
                samples.append((image_path, class_idx))
    if not samples:
        raise ValueError(f"No image files found under {root}")
    return samples


def load_image(image_path: Path, image_size: Tuple[int, int]) -> np.ndarray:
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize(image_size, resample=Image.BILINEAR)
        array = np.asarray(resized, dtype=np.float32) / 255.0
    return array.reshape(-1)


def load_dataset(
    root: Path,
    image_size: Tuple[int, int] = (64, 64),
    limit_per_class: int | None = None,
    use_cache: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    cache_key = f"eurosat_{image_size[0]}x{image_size[1]}_{limit_per_class or 'full'}.npz"
    cache_dir = root.parent / ".cache"
    cache_path = cache_dir / cache_key
    if use_cache and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        class_names = json.loads(str(cached["class_names"]))
        class_to_idx = {name: idx for idx, name in enumerate(class_names)}
        return cached["x"], cached["y"], class_to_idx

    class_to_idx = build_class_index(root)
    features: List[np.ndarray] = []
    labels: List[int] = []

    for class_name, class_idx in class_to_idx.items():
        class_dir = root / class_name
        image_paths = [
            path
            for path in sorted(class_dir.iterdir())
            if path.suffix.lower() in IMG_EXTENSIONS
        ]
        if limit_per_class is not None:
            image_paths = image_paths[:limit_per_class]
        for image_path in image_paths:
            features.append(load_image(image_path, image_size))
            labels.append(class_idx)

    x = np.stack(features, axis=0).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path,
            x=x,
            y=y,
            class_names=np.array(json.dumps(list(class_to_idx.keys()))),
        )
    return x, y, class_to_idx


def train_val_test_split(
    x: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[DatasetSplit, DatasetSplit, DatasetSplit]:
    if x.shape[0] != y.shape[0]:
        raise ValueError("Feature and label counts must match")
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    rng = np.random.default_rng(seed)
    train_parts: List[np.ndarray] = []
    val_parts: List[np.ndarray] = []
    test_parts: List[np.ndarray] = []

    for class_idx in np.unique(y):
        class_indices = np.where(y == class_idx)[0]
        rng.shuffle(class_indices)

        train_end = int(len(class_indices) * train_ratio)
        val_end = int(len(class_indices) * (train_ratio + val_ratio))

        train_parts.append(class_indices[:train_end])
        val_parts.append(class_indices[train_end:val_end])
        test_parts.append(class_indices[val_end:])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    test_idx = np.concatenate(test_parts)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return (
        DatasetSplit(x[train_idx], y[train_idx]),
        DatasetSplit(x[val_idx], y[val_idx]),
        DatasetSplit(x[test_idx], y[test_idx]),
    )


def compute_normalization_stats(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0, keepdims=True)
    std = features.std(axis=0, keepdims=True)
    std = np.clip(std, 1e-6, None)
    return mean.astype(np.float32), std.astype(np.float32)


def normalize_split(split: DatasetSplit, mean: np.ndarray, std: np.ndarray) -> DatasetSplit:
    return DatasetSplit((split.features - mean) / std, split.labels.copy())


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    encoded = np.zeros((labels.shape[0], num_classes), dtype=np.float32)
    encoded[np.arange(labels.shape[0]), labels] = 1.0
    return encoded


def batch_iterator(
    split: DatasetSplit,
    batch_size: int,
    shuffle: bool = True,
    seed: int | None = None,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    indices = np.arange(len(split))
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_indices = indices[start : start + batch_size]
        yield split.features[batch_indices], split.labels[batch_indices]


def summarize_split(name: str, split: DatasetSplit, class_names: Sequence[str]) -> str:
    counts = np.bincount(split.labels, minlength=len(class_names))
    parts = [f"{class_name}:{count}" for class_name, count in zip(class_names, counts)]
    return f"{name} size={len(split)} | " + ", ".join(parts)
