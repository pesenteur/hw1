from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

from hw1_mlp.data import (
    batch_iterator,
    compute_normalization_stats,
    load_dataset,
    normalize_split,
    summarize_split,
    train_val_test_split,
)
from hw1_mlp.loss import CrossEntropyLoss
from hw1_mlp.metrics import accuracy_score
from hw1_mlp.model import MLPClassifier
from hw1_mlp.optimizer import SGD
from hw1_mlp.utils import ensure_dir, save_checkpoint


@dataclass
class TrainConfig:
    data_dir: str = "EuroSAT_RGB"
    output_dir: str = "artifacts"
    image_size: int = 64
    hidden_dim1: int = 256
    hidden_dim2: int = 128
    activation: str = "relu"
    batch_size: int = 64
    epochs: int = 20
    lr: float = 0.01
    lr_decay: float = 0.95
    weight_decay: float = 1e-4
    momentum: float = 0.0
    dropout: float = 0.0
    augmentation: bool = False
    seed: int = 42
    limit_per_class: int | None = None


def augment_batch(batch_x: np.ndarray, image_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    augmented = batch_x.copy().reshape(-1, image_size, image_size, 3)

    flip_mask = rng.random(augmented.shape[0]) < 0.5
    augmented[flip_mask] = augmented[flip_mask, :, ::-1, :]

    noise = rng.normal(0.0, 0.03, size=augmented.shape).astype(np.float32)
    augmented = augmented + noise

    return augmented.reshape(batch_x.shape)


def evaluate(model: MLPClassifier, split) -> tuple[float, float]:
    criterion = CrossEntropyLoss()
    model.eval()
    logits = model.forward(split.features)
    loss = criterion.forward(logits, split.labels)
    predictions = logits.argmax(axis=1)
    accuracy = accuracy_score(split.labels, predictions)
    return loss, accuracy


def state_dict(model: MLPClassifier) -> Dict[str, np.ndarray]:
    return {name: parameter.data.copy() for name, parameter in model.parameters().items()}


def load_state_dict(model: MLPClassifier, weights: Dict[str, np.ndarray]) -> None:
    for name, parameter in model.parameters().items():
        if name not in weights:
            raise KeyError(f"Missing weight: {name}")
        parameter.data[...] = weights[name]


def train(config: TrainConfig) -> Dict[str, List[float]]:
    root = Path(config.data_dir)
    output_dir = Path(config.output_dir)
    ensure_dir(output_dir)

    x, y, class_to_idx = load_dataset(
        root=root,
        image_size=(config.image_size, config.image_size),
        limit_per_class=config.limit_per_class,
    )
    train_split, val_split, test_split = train_val_test_split(x, y, seed=config.seed)
    mean, std = compute_normalization_stats(train_split.features)
    train_split = normalize_split(train_split, mean, std)
    val_split = normalize_split(val_split, mean, std)
    test_split = normalize_split(test_split, mean, std)

    class_names = list(class_to_idx.keys())
    print(summarize_split("train", train_split, class_names))
    print(summarize_split("val", val_split, class_names))
    print(summarize_split("test", test_split, class_names))

    model = MLPClassifier(
        input_dim=train_split.features.shape[1],
        hidden_dim1=config.hidden_dim1,
        hidden_dim2=config.hidden_dim2,
        num_classes=len(class_names),
        activation=config.activation,
        dropout=config.dropout,
        seed=config.seed,
    )
    optimizer = SGD(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
        momentum=config.momentum,
    )
    criterion = CrossEntropyLoss()

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }
    best_val_acc = -1.0
    best_path = output_dir / "best_model.npz"

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_losses = []
        for batch_idx, (batch_x, batch_y) in enumerate(batch_iterator(
            train_split,
            batch_size=config.batch_size,
            shuffle=True,
            seed=config.seed + epoch,
        )):
            if config.augmentation:
                batch_x = augment_batch(batch_x, config.image_size, config.seed + epoch * 1000 + batch_idx)
            model.zero_grad()
            logits = model.forward(batch_x)
            loss = criterion.forward(logits, batch_y)
            grad = criterion.backward()
            model.backward(grad)
            optimizer.step()
            epoch_losses.append(loss)

        train_loss = float(np.mean(epoch_losses))
        val_loss, val_accuracy = evaluate(model, val_split)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(optimizer.lr)

        print(
            f"epoch={epoch:03d} "
            f"train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f} "
            f"lr={optimizer.lr:.6f}"
        )

        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            metadata = {
                "config": asdict(config),
                "class_to_idx": class_to_idx,
                "mean": mean.tolist(),
                "std": std.tolist(),
                "best_val_accuracy": best_val_acc,
            }
            save_checkpoint(best_path, state_dict(model), metadata)

        optimizer.set_lr(optimizer.lr * config.lr_decay)

    history_path = output_dir / "history.json"
    with history_path.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    split_path = output_dir / "split_summary.json"
    with split_path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "train_size": len(train_split),
                "val_size": len(val_split),
                "test_size": len(test_split),
                "class_to_idx": class_to_idx,
            },
            file,
            indent=2,
        )

    return history


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a NumPy MLP on EuroSAT.")
    parser.add_argument("--data-dir", default="EuroSAT_RGB")
    parser.add_argument("--output-dir", default="artifacts")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--hidden-dim1", type=int, default=256)
    parser.add_argument("--hidden-dim2", type=int, default=128)
    parser.add_argument("--activation", choices=["relu", "sigmoid", "tanh"], default="relu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr-decay", type=float, default=0.95)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--augmentation", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args()
    return TrainConfig(**vars(args))


if __name__ == "__main__":
    train(parse_args())
