from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hw1_mlp.data import (
    compute_normalization_stats,
    load_dataset,
    normalize_split,
    train_val_test_split,
)
from hw1_mlp.metrics import accuracy_score, classification_report_lines, confusion_matrix
from hw1_mlp.model import MLPClassifier
from hw1_mlp.train import load_state_dict
from hw1_mlp.utils import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved NumPy MLP checkpoint.")
    parser.add_argument("--data-dir", default="EuroSAT_RGB")
    parser.add_argument("--checkpoint", default="artifacts/best_model.npz")
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args()

    x, y, class_to_idx = load_dataset(
        root=Path(args.data_dir),
        image_size=(args.image_size, args.image_size),
        limit_per_class=args.limit_per_class,
    )
    train_split, _, test_split = train_val_test_split(x, y, seed=args.seed)
    mean, std = compute_normalization_stats(train_split.features)
    test_split = normalize_split(test_split, mean, std)

    weights, metadata = load_checkpoint(Path(args.checkpoint))
    config = metadata["config"]
    model = MLPClassifier(
        input_dim=test_split.features.shape[1],
        hidden_dim1=config["hidden_dim1"],
        hidden_dim2=config["hidden_dim2"],
        num_classes=len(class_to_idx),
        activation=config["activation"],
        dropout=config.get("dropout", 0.0),
        seed=config["seed"],
    )
    load_state_dict(model, weights)
    model.eval()

    logits = model.forward(test_split.features)
    predictions = logits.argmax(axis=1)
    accuracy = accuracy_score(test_split.labels, predictions)
    matrix = confusion_matrix(test_split.labels, predictions, len(class_to_idx))

    print(f"test_accuracy={accuracy:.4f}")
    print("confusion_matrix=")
    print(matrix)
    for line in classification_report_lines(matrix, list(class_to_idx.keys())):
        print(line)


if __name__ == "__main__":
    main()
